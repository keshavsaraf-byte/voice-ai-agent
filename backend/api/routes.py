from concurrent.futures import ThreadPoolExecutor
import base64
import json
from pathlib import Path
import queue
import threading
import time
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
import httpx
from pydantic import BaseModel

from backend.agent.executor import reset_session, run_agent, stream_agent_events
from backend.contacts_store import (
    delete_contact,
    import_contacts,
    list_contacts,
    upsert_contact,
)
from backend.llm.model import resolve_llm_config
from backend.tools.pwa_actions import init_pwa_action_queue, reset_pwa_action_queue
from backend.config import (
    AUDIO_DIR,
    DOCUMENTS_DIR,
    MAX_UPLOAD_MB,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TTS_ENABLED,
    WHISPER_MODEL,
)
from backend.rag.ingestion import compute_file_hash, load_and_split
from backend.rag.retrieval import answer_from_documents
from backend.rag.store import delete_document, ingest_document, list_documents
from backend.speech.stt import transcribe_detailed
from backend.speech.tts import (
    clean_text_for_speech,
    cleanup_old_audio,
    speak_to_file,
    speak_to_wav_bytes,
    tts_worker_count,
)

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    speak: bool = False


class SessionRequest(BaseModel):
    session_id: str = "default"
    request_id: str = ""  # only used by /session/cancel: the request to stop (empty = all of them)


class ContactRequest(BaseModel):
    name: str
    phone_number: str
    label: str = "Mobile"


class ContactImportRequest(BaseModel):
    contacts: list[ContactRequest]


def _ndjson(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


# Streams still running per session ({stop event: request id}). A disconnected client cannot
# interrupt the blocking queue read in the response generator, so "Stop" is delivered explicitly
# (POST /api/session/cancel) and a new request supersedes any unfinished one for the same session.
# Cancels name the request they target, so one that is delayed in transit cannot kill a newer
# request; a cancel that arrives before its stream has started (e.g. during transcription) is
# remembered and honoured when the stream registers.
_ACTIVE_STREAMS: dict[str, dict[threading.Event, str]] = {}
_CANCELLED_REQUESTS: dict[str, None] = {}  # insertion-ordered, trimmed to the most recent ids
_MAX_CANCELLED_REMEMBERED = 256
_ACTIVE_STREAMS_LOCK = threading.Lock()


def _register_stream(session_id: str, request_id: str, stop: threading.Event) -> None:
    with _ACTIVE_STREAMS_LOCK:
        if request_id and request_id in _CANCELLED_REQUESTS:
            stop.set()
        _ACTIVE_STREAMS.setdefault(session_id, {})[stop] = request_id


def _unregister_stream(session_id: str, stop: threading.Event) -> None:
    with _ACTIVE_STREAMS_LOCK:
        streams = _ACTIVE_STREAMS.get(session_id)
        if streams is not None:
            streams.pop(stop, None)
            if not streams:
                del _ACTIVE_STREAMS[session_id]


def cancel_session_streams(session_id: str, request_id: str = "") -> int:
    """Stop the named request of a session, or every running stream of it when no id is given."""
    with _ACTIVE_STREAMS_LOCK:
        streams = _ACTIVE_STREAMS.get(session_id, {})
        if request_id:
            _CANCELLED_REQUESTS[request_id] = None
            while len(_CANCELLED_REQUESTS) > _MAX_CANCELLED_REMEMBERED:
                del _CANCELLED_REQUESTS[next(iter(_CANCELLED_REQUESTS))]
            targets = [event for event, rid in streams.items() if rid == request_id]
        else:
            targets = list(streams)
    for event in targets:
        event.set()
    return len(targets)


def _check_ollama_status() -> dict:
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=1.5)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        model_ready = any(
            m == OLLAMA_MODEL or m.startswith(f"{OLLAMA_MODEL}:") or OLLAMA_MODEL.split(":")[0] in m
            for m in models
        )
        return {"provider": "ollama", "mode": "local", "reachable": True, "model": OLLAMA_MODEL, "model_ready": model_ready}
    except Exception as exc:
        return {"provider": "ollama", "mode": "local", "reachable": False, "model": OLLAMA_MODEL, "model_ready": False, "error": str(exc)}


def _check_llm_status() -> dict:
    try:
        spec = resolve_llm_config()
    except Exception as exc:
        return {"provider": "unknown", "mode": "unknown", "reachable": False, "model_ready": False, "error": str(exc)}

    if spec["provider"] == "ollama":
        return _check_ollama_status()

    return {
        "provider": spec["provider"],
        "mode": spec["mode"],
        "model": spec["model"],
        "reachable": True,
        "model_ready": True,
    }


def _stream_agent_and_tts(
    prompt: str,
    session_id: str,
    speak: bool,
    t_start: float,
    stt_ms: int = 0,
    transcript_event: dict | None = None,
    request_id: str = "",
):
    """Yield NDJSON events for transcript, tools, text tokens, incremental WAV audio, and summary.

    The agent runs in a producer thread and TTS in a worker; both push into one queue that this
    generator drains, so audio is flushed the instant it is synthesized instead of waiting for
    the next LLM token to arrive.
    """
    if transcript_event is not None:
        yield _ndjson(transcript_event)

    t_agent_start = time.perf_counter()
    out_q: queue.Queue = queue.Queue()
    stop = threading.Event()
    cancel_session_streams(session_id)  # a new query supersedes any unfinished one for this session
    _register_stream(session_id, request_id, stop)
    # Sentences are synthesized in parallel and may finish out of order; each carries its position
    # so the generator below can release them to the client in speaking order.
    tts_pool = ThreadPoolExecutor(max_workers=tts_worker_count())
    tts_futures: list = []

    def _run_tts_sentence(position: int, sentence_text: str):
        if stop.is_set():
            return
        wav_bytes = None
        try:
            wav_bytes = speak_to_wav_bytes(sentence_text)
        except Exception as exc:  # TTS failure should not kill the text answer
            out_q.put(("tts_error", str(exc)))
        # Always report the position (even with no audio) so later sentences are not held back.
        out_q.put(("audio", (position, sentence_text, wav_bytes)))

    def _produce():
        agent_iter = None
        try:
            agent_iter = iter(stream_agent_events(prompt, session_id=session_id))
            while not stop.is_set():
                act_token, act_queue = init_pwa_action_queue()
                try:
                    ev = next(agent_iter)
                except StopIteration:
                    break
                finally:
                    reset_pwa_action_queue(act_token)

                for act in act_queue:
                    out_q.put(("action", act))

                if ev["type"] == "sentence":
                    if speak and TTS_ENABLED:
                        tts_futures.append(
                            tts_pool.submit(_run_tts_sentence, len(tts_futures), ev["text"])
                        )
                elif ev["type"] == "done":
                    t_agent_ms = int((time.perf_counter() - t_agent_start) * 1000)
                    for future in tts_futures:  # let queued audio finish before "done"
                        future.result()
                    out_q.put(("done", (ev, t_agent_ms)))
                    continue
                out_q.put(("event", ev))
        except Exception as exc:
            out_q.put(("error", str(exc)))
        finally:
            if agent_iter is not None and stop.is_set():
                agent_iter.close()  # abandon the in-flight LLM stream instead of letting it run on
            out_q.put(("end", None))

    producer = threading.Thread(target=_produce, daemon=True)
    producer.start()

    chunk_counter = 0
    first_audio_ms: int | None = None
    next_position = 0  # next sentence the client is due to hear
    finished_audio: dict[int, tuple[str, bytes | None]] = {}  # synthesized early, waiting its turn
    try:
        while True:
            kind, payload = out_q.get()
            if kind == "end":
                break
            if kind == "event":
                if payload["type"] == "tool":
                    yield _ndjson({"event": "tool", "name": payload["name"]})
                elif payload["type"] == "token":
                    yield _ndjson({"event": "token", "text": payload["text"]})
            elif kind == "action":
                yield _ndjson({"event": "action", **payload})
            elif kind == "audio":
                position, text, wav_bytes = payload
                finished_audio[position] = (text, wav_bytes)
                while next_position in finished_audio:
                    text, wav_bytes = finished_audio.pop(next_position)
                    next_position += 1
                    if not wav_bytes:
                        continue  # nothing to say for this sentence (empty or failed)
                    if first_audio_ms is None:
                        first_audio_ms = int((time.perf_counter() - t_start) * 1000)
                    yield _ndjson(
                        {
                            "event": "audio_chunk",
                            "index": chunk_counter,
                            "text": text,
                            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        }
                    )
                    chunk_counter += 1
            elif kind == "done":
                ev, t_agent_ms = payload
                yield _ndjson(
                    {
                        "event": "done",
                        "response": ev["response"],
                        "spoken_text": clean_text_for_speech(ev["response"]),
                        "tools_used": ev["tools_used"],
                        "session_id": session_id,
                        "timings_ms": {
                            "stt": stt_ms,
                            "agent": t_agent_ms,
                            "first_audio": first_audio_ms,
                            "total": int((time.perf_counter() - t_start) * 1000),
                        },
                    }
                )
            elif kind in {"error", "tts_error"}:
                yield _ndjson({"event": "error", "detail": payload})
    finally:
        stop.set()  # client disconnected or finished: stop queued TTS work
        _unregister_stream(session_id, stop)
        tts_pool.shutdown(wait=False, cancel_futures=True)


@router.get("/health")
def health():
    llm_status = _check_llm_status()
    return {
        "status": "ok",
        "llm": llm_status,
        "ollama": llm_status if llm_status.get("provider") == "ollama" else {"provider": "ollama", "reachable": False},
        "tts_enabled": TTS_ENABLED,
        "whisper_model": WHISPER_MODEL,
        "documents_indexed": len(list_documents()),
    }


@router.post("/session/reset")
def reset_chat_session(payload: SessionRequest):
    reset_session(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id}


@router.post("/session/cancel")
def cancel_chat_session(payload: SessionRequest):
    """Stop any response (text and speech) still being generated for this session."""
    return {
        "status": "cancelled",
        "session_id": payload.session_id,
        "cancelled": cancel_session_streams(payload.session_id, payload.request_id),
    }


@router.post("/chat")
def chat(payload: ChatRequest):
    message = payload.message.strip()
    if not message:
        raise HTTPException(400, "Message cannot be empty.")
    t_start = time.perf_counter()
    act_token, act_queue = init_pwa_action_queue()
    try:
        agent_out = run_agent(message, session_id=payload.session_id)
    finally:
        reset_pwa_action_queue(act_token)
    response_text = agent_out["response"]

    audio_url = None
    if payload.speak and response_text and TTS_ENABLED:
        cleanup_old_audio(AUDIO_DIR)
        out_name = f"chat_{uuid4().hex[:10]}.wav"
        out_path = AUDIO_DIR / out_name
        if speak_to_file(response_text, str(out_path)):
            audio_url = f"/api/audio/{out_name}"

    return {
        "response": response_text,
        "tools_used": agent_out["tools_used"],
        "actions": act_queue,
        "session_id": payload.session_id,
        "audio_url": audio_url,
        "timings_ms": {"total": int((time.perf_counter() - t_start) * 1000)},
    }


@router.post("/chat/stream")
def chat_stream(payload: ChatRequest, request: Request):
    message = payload.message.strip()
    if not message:
        raise HTTPException(400, "Message cannot be empty.")
    t_start = time.perf_counter()
    return StreamingResponse(
        _stream_agent_and_tts(
            prompt=message,
            session_id=payload.session_id,
            speak=payload.speak,
            t_start=t_start,
            request_id=request.headers.get("x-request-id", ""),
        ),
        media_type="application/x-ndjson",
    )


@router.get("/rag/documents")
def rag_documents():
    return {"documents": list_documents()}


@router.delete("/rag/documents/{doc_id}")
def rag_delete_document(doc_id: str):
    if not delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"status": "deleted", "doc_id": doc_id}


@router.post("/rag/ask")
def rag_ask(payload: ChatRequest):
    question = payload.message.strip()
    if not question:
        raise HTTPException(400, "Question cannot be empty.")
    return answer_from_documents(question)


@router.post("/rag/ingest")
def ingest(file: UploadFile = File(...)):
    original_name = Path(file.filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, "Only PDF, TXT and MD files are supported.")

    content = file.file.read()
    if not content:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB.")

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    target = DOCUMENTS_DIR / f"{uuid4().hex}_{original_name}"
    target.write_bytes(content)
    try:
        file_hash = compute_file_hash(str(target))
        chunks = load_and_split(str(target), source_name=original_name)
        if not chunks:
            raise HTTPException(400, "No readable text found in document.")
        result = ingest_document(chunks, filename=original_name, file_hash=file_hash)
        if result["duplicate"]:
            target.unlink(missing_ok=True)
        return {
            "doc_id": result["doc_id"],
            "filename": result["filename"],
            "chunks_indexed": result["chunks_indexed"],
            "duplicate": result["duplicate"],
        }
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(500, str(exc))


@router.post("/voice")
def voice(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
):
    cleanup_old_audio(AUDIO_DIR)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = AUDIO_DIR / f"{uuid4().hex}_{Path(file.filename or 'audio.webm').name}"
    audio_path.write_bytes(file.file.read())
    t_start = time.perf_counter()
    try:
        t_stt = time.perf_counter()
        stt_info = transcribe_detailed(str(audio_path))
        stt_ms = int((time.perf_counter() - t_stt) * 1000)
        transcript = stt_info["text"]
        if not transcript:
            raise HTTPException(422, "No speech detected in the recording. Please try again.")

        t_agent = time.perf_counter()
        act_token, act_queue = init_pwa_action_queue()
        try:
            agent_out = run_agent(transcript, session_id=session_id)
        finally:
            reset_pwa_action_queue(act_token)
        agent_ms = int((time.perf_counter() - t_agent) * 1000)
        response_text = agent_out["response"]

        t_tts = time.perf_counter()
        output_path = AUDIO_DIR / f"{audio_path.stem}.wav"
        spoken_path = speak_to_file(response_text, str(output_path)) if response_text else None
        tts_ms = int((time.perf_counter() - t_tts) * 1000)

        return {
            "transcript": transcript,
            "language": stt_info["language"],
            "response": response_text,
            "spoken_text": clean_text_for_speech(response_text),
            "tools_used": agent_out["tools_used"],
            "actions": act_queue,
            "session_id": session_id,
            "audio_url": f"/api/audio/{output_path.name}" if spoken_path and output_path.exists() else None,
            "timings_ms": {
                "stt": stt_ms,
                "agent": agent_ms,
                "tts": tts_ms,
                "total": int((time.perf_counter() - t_start) * 1000),
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, str(exc))
    finally:
        audio_path.unlink(missing_ok=True)


@router.post("/voice/stream")
def voice_stream(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    speak: bool = Form(True),
):
    request_id = request.headers.get("x-request-id", "")
    cleanup_old_audio(AUDIO_DIR)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = AUDIO_DIR / f"{uuid4().hex}_{Path(file.filename or 'audio.webm').name}"
    audio_path.write_bytes(file.file.read())

    def _generate():
        t_start = time.perf_counter()
        try:
            t_stt = time.perf_counter()
            stt_info = transcribe_detailed(str(audio_path))
            stt_ms = int((time.perf_counter() - t_stt) * 1000)
            transcript = stt_info["text"]
        except Exception as exc:
            yield _ndjson({"event": "error", "detail": f"Transcription failed: {exc}"})
            return
        finally:
            audio_path.unlink(missing_ok=True)

        if not transcript:
            yield _ndjson(
                {
                    "event": "error",
                    "detail": "No speech detected in the recording. Please try speaking closer to the mic.",
                }
            )
            return

        yield from _stream_agent_and_tts(
            prompt=transcript,
            session_id=session_id,
            speak=speak,
            t_start=t_start,
            stt_ms=stt_ms,
            transcript_event={
                "event": "transcript",
                "text": transcript,
                "language": stt_info["language"],
            },
            request_id=request_id,
        )

    return StreamingResponse(_generate(), media_type="application/x-ndjson")


@router.get("/audio/{filename}")
def get_audio(filename: str):
    path = AUDIO_DIR / Path(filename).name
    if not path.exists():
        raise HTTPException(404, "Audio file not found.")
    return FileResponse(path, media_type="audio/wav")


@router.get("/contacts")
def get_contacts():
    return {"contacts": list_contacts()}


@router.post("/contacts")
def add_or_update_contact(payload: ContactRequest):
    try:
        contact = upsert_contact(
            name=payload.name,
            phone_number=payload.phone_number,
            label=payload.label,
        )
        return {"contact": contact}
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.post("/contacts/import")
def bulk_import_contacts(payload: ContactImportRequest):
    count = import_contacts([c.model_dump() for c in payload.contacts])
    return {"imported": count, "contacts": list_contacts()}


@router.delete("/contacts/{contact_id}")
def remove_contact(contact_id: str):
    if not delete_contact(contact_id):
        raise HTTPException(404, "Contact not found.")
    return {"status": "deleted", "contact_id": contact_id}
