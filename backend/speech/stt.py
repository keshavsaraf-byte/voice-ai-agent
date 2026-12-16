"""Speech-to-text through Groq's hosted Whisper."""
from pathlib import Path

import httpx

from backend import config

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_STT_MODEL = "whisper-large-v3-turbo"


def transcribe_detailed(filename: str, audio: bytes) -> dict:
    """Transcribe recorded audio and return the text plus the detected language."""
    if not audio:
        return {"text": "", "language": config.WHISPER_LANGUAGE}
    if not config.GROQ_API_KEY:
        raise RuntimeError("Voice input needs GROQ_API_KEY to be set.")
    data = {"model": GROQ_STT_MODEL, "response_format": "verbose_json", "temperature": "0"}
    if config.WHISPER_LANGUAGE:
        data["language"] = config.WHISPER_LANGUAGE
    resp = httpx.post(
        GROQ_STT_URL,
        headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
        data=data,
        files={"file": (Path(filename).name, audio, "application/octet-stream")},
        timeout=30.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    return {
        "text": (payload.get("text") or "").strip(),
        "language": payload.get("language") or config.WHISPER_LANGUAGE,
    }
