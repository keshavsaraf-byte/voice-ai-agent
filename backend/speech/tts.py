from functools import lru_cache
import io
import os
from pathlib import Path
import re
import threading
import time

import httpx
from kokoro_onnx import Kokoro
import numpy as np
import onnxruntime as ort
from scipy.io.wavfile import write

from backend.config import AUDIO_TTL_SECONDS, KOKORO_MODEL_DIR, KOKORO_VOICE, TTS_ENABLED

_TTS_LOCK = threading.Lock()

_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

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


def _ensure_model_files() -> tuple[Path, Path]:
    KOKORO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = KOKORO_MODEL_DIR / "kokoro-v1.0.int8.onnx"
    voices_path = KOKORO_MODEL_DIR / "voices-v1.0.bin"

    for path, url in ((model_path, _MODEL_URL), (voices_path, _VOICES_URL)):
        if path.exists() and path.stat().st_size > 0:
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=262144):
                    handle.write(chunk)
        tmp.replace(path)

    return model_path, voices_path


def _tts_threads() -> int:
    """Use the machine's cores (capped) instead of a hard-coded 4."""
    return max(1, min(os.cpu_count() or 4, 8))


@lru_cache(maxsize=1)
def get_tts_model() -> Kokoro:
    """Load Kokoro-82M ONNX once (single session) and warm it up."""
    model_path, voices_path = _ensure_model_files()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _tts_threads()
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    # Build Kokoro around our tuned session. The old code constructed Kokoro (which loads the
    # 90MB model) and then loaded the model a second time just to change thread settings.
    if hasattr(Kokoro, "from_session"):
        kokoro = Kokoro.from_session(session, str(voices_path))
    else:  # older kokoro-onnx releases
        kokoro = Kokoro(str(model_path), str(voices_path))
        kokoro.sess = session
    return kokoro


def warmup_tts() -> None:
    """Run one tiny synthesis so ONNX/espeak lazy init doesn't hit the first real reply."""
    if not TTS_ENABLED:
        return
    with _TTS_LOCK:
        get_tts_model().create("Hello there.", voice=get_voice_state(KOKORO_VOICE), speed=1.0, lang="en-us")


@lru_cache(maxsize=8)
def get_voice_state(voice: str) -> str:
    """Return the configured Kokoro-82M voice identifier."""
    return (voice or KOKORO_VOICE).strip() or "af_sarah"


def _synthesize_samples(text: str) -> tuple[int, np.ndarray] | None:
    spoken = clean_text_for_speech(text)
    if not TTS_ENABLED or not spoken:
        return None

    with _TTS_LOCK:
        model = get_tts_model()
        voice = get_voice_state(KOKORO_VOICE)
        samples, sample_rate = model.create(spoken, voice=voice, speed=1.0, lang="en-us")

    arr = np.asarray(samples, dtype=np.float32)
    return int(sample_rate), arr


def _encode_pcm16_wav(sample_rate: int, samples: np.ndarray) -> bytes:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    write(buf, sample_rate, pcm16)
    return buf.getvalue()


def speak_to_wav_bytes(text: str) -> bytes | None:
    """Synthesize speech into a compact 16-bit PCM in-memory WAV byte buffer."""
    result = _synthesize_samples(text)
    if result is None:
        return None
    sample_rate, samples = result
    return _encode_pcm16_wav(sample_rate, samples)


def stream_speak_to_wav_bytes(text: str):
    """Yield compact 16-bit PCM WAV buffer for a sentence using Kokoro-82M."""
    wav_bytes = speak_to_wav_bytes(text)
    if wav_bytes is not None:
        yield wav_bytes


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
