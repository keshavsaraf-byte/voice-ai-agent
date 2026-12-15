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
