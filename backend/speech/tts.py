from functools import lru_cache
import io
from pathlib import Path
import re
import threading
import time

import numpy as np
from pocket_tts import TTSModel
from scipy.io.wavfile import write

from backend.config import AUDIO_TTL_SECONDS, POCKET_TTS_VOICE, TTS_ENABLED

_TTS_LOCK = threading.Lock()

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_HEADER_RE = re.compile(r"^#{1,6}\s*", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_MULTI_WS_RE = re.compile(r"\s+")


def clean_text_for_speech(text: str) -> str:
    """Normalize Markdown and URLs into natural, speakable plain text."""
    if not text:
        return ""
    cleaned = _CODE_BLOCK_RE.sub(" (see code snippet in text) ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADER_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("*", "")
    cleaned = _MULTI_WS_RE.sub(" ", cleaned).strip()
    return cleaned


@lru_cache(maxsize=1)
def get_tts_model():
    """Load Pocket TTS once and reuse it for subsequent responses."""
    return TTSModel.load_model()


@lru_cache(maxsize=8)
def get_voice_state(voice: str):
    """Load a built-in Pocket TTS voice or a local/Hugging Face audio prompt."""
    return get_tts_model().get_state_for_audio_prompt(voice)


def _synthesize_samples(text: str) -> tuple[int, np.ndarray] | None:
    spoken = clean_text_for_speech(text)
    if not TTS_ENABLED or not spoken:
        return None

    with _TTS_LOCK:
        model = get_tts_model()
        voice_state = get_voice_state(POCKET_TTS_VOICE)
        audio = model.generate_audio(voice_state, spoken)

    samples = audio.detach().cpu().numpy()
    if samples.dtype != np.float32:
        samples = samples.astype(np.float32)
    return model.sample_rate, samples


def speak_to_wav_bytes(text: str) -> bytes | None:
    """Synthesize speech into an in-memory WAV byte buffer."""
    result = _synthesize_samples(text)
    if result is None:
        return None
    sample_rate, samples = result
    buf = io.BytesIO()
    write(buf, sample_rate, samples)
    return buf.getvalue()


def speak_to_file(text: str, output_path: str) -> str | None:
    """Synthesize speech and write a WAV file to disk."""
    wav_bytes = speak_to_wav_bytes(text)
    if wav_bytes is None:
        return None
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(wav_bytes)
    return str(output)


def cleanup_old_audio(audio_dir: Path, max_age_seconds: int = AUDIO_TTL_SECONDS) -> int:
    """Remove generated audio files older than max_age_seconds."""
    if max_age_seconds <= 0 or not audio_dir.exists():
        return 0
    cutoff = time.time() - max_age_seconds
    removed = 0
    for item in audio_dir.iterdir():
        if item.is_file() and item.suffix.lower() in {".wav", ".webm", ".ogg", ".mp3", ".m4a"}:
            try:
                if item.stat().st_mtime < cutoff:
                    item.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                pass
    return removed
