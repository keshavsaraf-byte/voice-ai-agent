import json
from fastapi.testclient import TestClient
from backend.main import app


client = TestClient(app)


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes._check_llm_status",
        lambda: {"provider": "groq", "mode": "cloud", "reachable": True, "model": "llama-3.3-70b-versatile", "model_ready": True},
    )
    monkeypatch.setattr(
        "backend.api.routes._check_ollama_status",
        lambda: {"provider": "ollama", "mode": "local", "reachable": False, "model": "llama3.2:3b", "model_ready": False},
    )
    monkeypatch.setattr("backend.api.routes.list_documents", lambda: [])
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["llm"]["provider"] == "groq"
    assert data["llm"]["model_ready"] is True


def test_chat_endpoint(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes.run_agent",
        lambda msg, session_id="default": {"response": f"Echo: {msg}", "tools_used": ["calculator"]},
    )
    resp = client.post("/api/chat", json={"message": "2+2", "session_id": "s1", "speak": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["response"] == "Echo: 2+2"
    assert data["tools_used"] == ["calculator"]
    assert data["session_id"] == "s1"


def test_voice_empty_transcript_rejected(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes.transcribe_detailed",
        lambda _p: {"text": "", "language": "en", "language_probability": 0.0},
    )
    resp = client.post(
        "/api/voice",
        files={"file": ("test.webm", b"fakeaudio", "audio/webm")},
        data={"session_id": "s1"},
    )
    assert resp.status_code == 422


def test_voice_success_returns_transcript_text_and_audio(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes.transcribe_detailed",
        lambda _p: {"text": "What is 6 times 7?", "language": "en", "language_probability": 0.99},
    )
    monkeypatch.setattr(
        "backend.api.routes.run_agent",
        lambda msg, session_id="default": {"response": "6 times 7 is 42.", "tools_used": ["calculator"]},
    )

    def _fake_tts(text, out_path):
        from pathlib import Path
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFFfakewav")
        return str(p)

    monkeypatch.setattr("backend.api.routes.speak_to_file", _fake_tts)

    resp = client.post(
        "/api/voice",
        files={"file": ("test.webm", b"fakeaudio", "audio/webm")},
        data={"session_id": "s1"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["transcript"] == "What is 6 times 7?"
    assert data["response"] == "6 times 7 is 42."
    assert data["tools_used"] == ["calculator"]
    assert data["audio_url"].startswith("/api/audio/")

    audio_resp = client.get(data["audio_url"])
    assert audio_resp.status_code == 200
    assert audio_resp.content == b"RIFFfakewav"


def test_voice_stream_emits_transcript_tokens_audio_and_done(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes.transcribe_detailed",
        lambda _p: {"text": "Hello", "language": "en", "language_probability": 0.98},
    )

    def _fake_stream(prompt, session_id="default"):
        yield {"type": "token", "text": "Hi there! "}
        yield {"type": "sentence", "text": "Hi there!"}
        yield {"type": "done", "response": "Hi there!", "tools_used": []}

    monkeypatch.setattr("backend.api.routes.stream_agent_events", _fake_stream)
    monkeypatch.setattr("backend.api.routes.speak_to_wav_bytes", lambda _t: b"WAVBYTES")

    resp = client.post(
        "/api/voice/stream",
        files={"file": ("test.webm", b"fakeaudio", "audio/webm")},
        data={"session_id": "s2", "speak": "true"},
    )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.strip().splitlines() if line.strip()]
    event_types = [e["event"] for e in events]
    assert "transcript" in event_types
    assert "token" in event_types
    assert "audio_chunk" in event_types
    assert event_types[-1] == "done"
    done_ev = events[-1]
    assert done_ev["response"] == "Hi there!"


def test_stream_flushes_audio_while_agent_is_still_busy(monkeypatch):
    """Audio for sentence 1 must be sent before the (slow) agent finishes sentence 2."""
    import time

    monkeypatch.setattr(
        "backend.api.routes.transcribe_detailed",
        lambda _p: {"text": "Hello", "language": "en", "language_probability": 0.98},
    )
    stamps = {}

    def _slow_stream(prompt, session_id="default"):
        yield {"type": "sentence", "text": "First sentence here."}
        time.sleep(0.6)  # LLM still generating
        yield {"type": "sentence", "text": "Second sentence here."}
        yield {"type": "done", "response": "First sentence here. Second sentence here.", "tools_used": []}

    monkeypatch.setattr("backend.api.routes.stream_agent_events", _slow_stream)
    monkeypatch.setattr("backend.api.routes.speak_to_wav_bytes", lambda t: b"WAV:" + t.encode())

    t0 = time.perf_counter()
    with client.stream(
        "POST",
        "/api/voice/stream",
        files={"file": ("t.webm", b"fakeaudio", "audio/webm")},
        data={"session_id": "s3", "speak": "true"},
    ) as resp:
        events = []
        for line in resp.iter_lines():
            if not line.strip():
                continue
            ev = json.loads(line)
            events.append(ev)
            if ev["event"] == "audio_chunk" and "first_audio" not in stamps:
                stamps["first_audio"] = time.perf_counter() - t0
    assert [e["index"] for e in events if e["event"] == "audio_chunk"] == [0, 1]
    assert events[-1]["event"] == "done"
    assert stamps["first_audio"] < 0.5


def test_parallel_tts_audio_is_delivered_in_speaking_order(monkeypatch):
    """Sentence 1 finishes synthesizing last, but must still reach the client first."""
    import time
    from backend.api import routes

    delays = {"First sentence here.": 0.4, "Second sentence here.": 0.05, "Third sentence here.": 0.05}

    def _agent(prompt, session_id="default"):
        for text in delays:
            yield {"type": "sentence", "text": text}
        yield {"type": "done", "response": " ".join(delays), "tools_used": []}

    def _slow_first(text):
        time.sleep(delays[text])
        return b"WAV:" + text.encode()

    monkeypatch.setattr(routes, "stream_agent_events", _agent)
    monkeypatch.setattr(routes, "speak_to_wav_bytes", _slow_first)
    monkeypatch.setattr(routes, "tts_worker_count", lambda: 3)

    events = [json.loads(line) for line in routes._stream_agent_and_tts(
        "hi", "order-s1", True, time.perf_counter()
    )]
    chunks = [e for e in events if e["event"] == "audio_chunk"]
    assert [c["text"] for c in chunks] == list(delays)
    assert [c["index"] for c in chunks] == [0, 1, 2]
    assert events[-1]["event"] == "done"


def test_failed_sentence_does_not_block_later_audio(monkeypatch):
    import time
    from backend.api import routes

    def _agent(prompt, session_id="default"):
        yield {"type": "sentence", "text": "Broken sentence here."}
        yield {"type": "sentence", "text": "Good sentence here."}
        yield {"type": "done", "response": "x", "tools_used": []}

    def _tts(text):
        if text.startswith("Broken"):
            raise RuntimeError("synthesis failed")
        return b"WAV"

    monkeypatch.setattr(routes, "stream_agent_events", _agent)
    monkeypatch.setattr(routes, "speak_to_wav_bytes", _tts)
    monkeypatch.setattr(routes, "tts_worker_count", lambda: 2)

    events = [json.loads(line) for line in routes._stream_agent_and_tts(
        "hi", "order-s2", True, time.perf_counter()
    )]
    kinds = [e["event"] for e in events]
    assert "error" in kinds  # the failure is reported...
    assert [e["text"] for e in events if e["event"] == "audio_chunk"] == ["Good sentence here."]
    assert kinds[-1] == "done"  # ...and the reply still completes


def _endless_agent(closed):
    def _stream(prompt, session_id="default"):
        import time

        try:
            for i in range(1000):
                time.sleep(0.02)
                yield {"type": "token", "text": f"w{i} "}
        finally:
            closed.set()  # the agent stream was abandoned, not left running

    return _stream


def test_cancel_stops_the_named_request(monkeypatch):
    import threading
    import time
    from backend.api import routes

    closed = threading.Event()
    monkeypatch.setattr(routes, "stream_agent_events", _endless_agent(closed))
    gen = routes._stream_agent_and_tts("hi", "cancel-s1", False, time.perf_counter(), request_id="cancel-r1")
    assert json.loads(next(gen))["event"] == "token"

    assert routes.cancel_session_streams("cancel-s1", "other-request") == 0  # wrong id: untouched
    assert routes.cancel_session_streams("cancel-s1", "cancel-r1") == 1

    rest = [json.loads(line) for line in gen]
    assert all(e["event"] != "done" for e in rest)
    assert closed.wait(2)
    assert "cancel-s1" not in routes._ACTIVE_STREAMS


def test_cancel_arriving_before_the_stream_starts_is_honoured(monkeypatch):
    import time
    from backend.api import routes

    def _fast(prompt, session_id="default"):
        yield {"type": "token", "text": "hello "}
        yield {"type": "done", "response": "hello", "tools_used": []}

    monkeypatch.setattr(routes, "stream_agent_events", _fast)
    assert routes.cancel_session_streams("cancel-s2", "cancel-r2") == 0  # nothing running yet
    gen = routes._stream_agent_and_tts("hi", "cancel-s2", False, time.perf_counter(), request_id="cancel-r2")
    assert list(gen) == []  # the late-starting stream was already cancelled


def test_new_request_supersedes_unfinished_one_in_same_session(monkeypatch):
    import threading
    import time
    from backend.api import routes

    closed = threading.Event()
    slow = _endless_agent(closed)

    def _agent(prompt, session_id="default"):
        if prompt == "slow":
            yield from slow(prompt, session_id)
        else:
            yield {"type": "token", "text": "ok "}
            yield {"type": "done", "response": "ok", "tools_used": []}

    monkeypatch.setattr(routes, "stream_agent_events", _agent)
    first = routes._stream_agent_and_tts("slow", "cancel-s3", False, time.perf_counter(), request_id="a")
    assert json.loads(next(first))["event"] == "token"

    second = [json.loads(line) for line in routes._stream_agent_and_tts(
        "fast", "cancel-s3", False, time.perf_counter(), request_id="b"
    )]
    assert second[-1]["event"] == "done"

    assert all(json.loads(line)["event"] != "done" for line in first)
    assert closed.wait(2)


def test_cancel_endpoint_reports_what_it_stopped():
    resp = client.post("/api/session/cancel", json={"session_id": "cancel-s4", "request_id": "nope"})
    assert resp.status_code == 200
    assert resp.json() == {"status": "cancelled", "session_id": "cancel-s4", "cancelled": 0}
