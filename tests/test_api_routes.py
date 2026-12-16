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


def test_voice_stream_reports_silence(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes.transcribe_detailed",
        lambda _n, _a: {"text": "", "language": "en"},
    )
    resp = client.post("/api/voice/stream", files={"file": ("t.wav", b"fakeaudio", "audio/wav")})
    events = [json.loads(line) for line in resp.text.strip().splitlines()]
    assert events == [{"event": "error", "detail": events[0]["detail"]}]
    assert "No speech detected" in events[0]["detail"]


def test_voice_stream_emits_transcript_tokens_speech_and_done(monkeypatch):
    monkeypatch.setattr(
        "backend.api.routes.transcribe_detailed",
        lambda _n, _a: {"text": "Hello", "language": "en"},
    )

    def _fake_stream(prompt, session_id="default"):
        yield {"type": "token", "text": "**Hi** there! "}
        yield {"type": "sentence", "text": "**Hi** there!"}
        yield {"type": "done", "response": "**Hi** there!", "tools_used": []}

    monkeypatch.setattr("backend.api.routes.stream_agent_events", _fake_stream)

    resp = client.post(
        "/api/voice/stream",
        files={"file": ("test.wav", b"fakeaudio", "audio/wav")},
        data={"session_id": "s2", "speak": "true"},
    )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.strip().splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["transcript", "token", "speech", "done"]
    assert events[2]["text"] == "Hi there!"  # markdown is removed before speaking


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
