from concurrent.futures import ThreadPoolExecutor
import base64
import json
from pathlib import Path
import time
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
import httpx
from pydantic import BaseModel

from backend.agent.executor import reset_session, run_agent, stream_agent_events
from backend.llm.model import resolve_llm_config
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
)

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    speak: bool = False


class SessionRequest(BaseModel):
    session_id: str = "default"


def _ndjson(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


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
):
    """Yield NDJSON events for transcript, tools, text tokens, incremental WAV audio, and summary."""
    if transcript_event is not None:
        yield _ndjson(transcript_event)

    t_agent_start = time.perf_counter()
    first_audio_ms: int | None = None
    tts_futures: list[tuple[int, str, object]] = []
    sent_idx = 0

    def _drain_ready_tts(wait_all: bool = False):
        nonlocal sent_idx, first_audio_ms
        out = []
        while sent_idx < len(tts_futures):
            idx, text, future = tts_futures[sent_idx]
            if not wait_all and not future.done():
                break
            wav_bytes = future.result()
            if wav_bytes:
                if first_audio_ms is None:
                    first_audio_ms = int((time.perf_counter() - t_start) * 1000)
                out.append(
                    _ndjson(
                        {
                            "event": "audio_chunk",
                            "index": idx,
                            "text": text,
                            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        }
                    )
                )
            sent_idx += 1
        return out

    with ThreadPoolExecutor(max_workers=1) as tts_pool:
        try:
            for ev in stream_agent_events(prompt, session_id=session_id):
                ev_type = ev["type"]
                if ev_type == "tool":
                    yield _ndjson({"event": "tool", "name": ev["name"]})
                elif ev_type == "token":
                    yield _ndjson({"event": "token", "text": ev["text"]})
                    for msg in _drain_ready_tts(wait_all=False):
                        yield msg
                elif ev_type == "sentence":
                    if speak and TTS_ENABLED:
                        idx = len(tts_futures)
                        sentence = ev["text"]
                        future = tts_pool.submit(speak_to_wav_bytes, sentence)
                        tts_futures.append((idx, sentence, future))
                    for msg in _drain_ready_tts(wait_all=False):
                        yield msg
                elif ev_type == "done":
                    t_agent_ms = int((time.perf_counter() - t_agent_start) * 1000)
                    for msg in _drain_ready_tts(wait_all=True):
                        yield msg
                    total_ms = int((time.perf_counter() - t_start) * 1000)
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
                                "total": total_ms,
                            },
                        }
                    )
        except Exception as exc:
            yield _ndjson({"event": "error", "detail": str(exc)})


@router.get("/health")
def health():
    llm_status = _check_llm_status()
    return {
        "status": "ok",
        "llm": llm_status,
        "ollama": llm_status if llm_status.get("provider") == "ollama" else _check_ollama_status(),
        "tts_enabled": TTS_ENABLED,
        "whisper_model": WHISPER_MODEL,
        "documents_indexed": len(list_documents()),
    }


@router.post("/session/reset")
def reset_chat_session(payload: SessionRequest):
    reset_session(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id}


@router.post("/chat")
def chat(payload: ChatRequest):
    message = payload.message.strip()
    if not message:
        raise HTTPException(400, "Message cannot be empty.")
    t_start = time.perf_counter()
    agent_out = run_agent(message, session_id=payload.session_id)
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
        "session_id": payload.session_id,
        "audio_url": audio_url,
        "timings_ms": {"total": int((time.perf_counter() - t_start) * 1000)},
    }


@router.post("/chat/stream")
def chat_stream(payload: ChatRequest):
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
        agent_out = run_agent(transcript, session_id=session_id)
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
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    speak: bool = Form(True),
):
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
        )

    return StreamingResponse(_generate(), media_type="application/x-ndjson")


@router.get("/audio/{filename}")
def get_audio(filename: str):
    path = AUDIO_DIR / Path(filename).name
    if not path.exists():
        raise HTTPException(404, "Audio file not found.")
    return FileResponse(path, media_type="audio/wav")
