from functools import lru_cache
import io
import os
from pathlib import Path
import queue
import re
import threading
import time

import httpx
from kokoro_onnx import Kokoro
import numpy as np
import onnxruntime as ort
from scipy.io.wavfile import write

from backend.config import (
    AUDIO_TTL_SECONDS,
    KOKORO_MODEL,
    KOKORO_MODEL_DIR,
    KOKORO_THREADS,
    KOKORO_VOICE,
    KOKORO_WORKERS,
    TTS_ENABLED,
)

# espeak (used to turn text into phonemes) is not thread-safe; the ONNX inference that follows is.
_PHONEMIZE_LOCK = threading.Lock()
# Each worker owns one Kokoro session, so several sentences can be synthesized at the same time.
_POOL_LOCK = threading.Lock()
_MODEL_POOL: "queue.Queue[Kokoro]" = queue.Queue()
_models_created = 0

_RELEASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
_FP32_NAME = "kokoro-v1.0.onnx"
_INT8_NAME = "kokoro-v1.0.int8.onnx"
_VOICES_NAME = "voices-v1.0.bin"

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


def _have(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _model_name() -> str:
    """Which model file to run. The int8 file is small but its ConvInteger kernels are very slow
    on most CPUs, so the full-precision file wins whenever it is present."""
    if KOKORO_MODEL == "int8":
        return _INT8_NAME
    if KOKORO_MODEL == "fp32" or _have(KOKORO_MODEL_DIR / _FP32_NAME):
        return _FP32_NAME
    return _INT8_NAME


def _ensure_model_files() -> tuple[Path, Path]:
    KOKORO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = KOKORO_MODEL_DIR / _model_name()
    voices_path = KOKORO_MODEL_DIR / _VOICES_NAME

    for path in (model_path, voices_path):
        url = _RELEASE_URL + path.name
        if _have(path):
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=262144):
                    handle.write(chunk)
        tmp.replace(path)

    return model_path, voices_path


def tts_worker_count() -> int:
    """How many sentences are synthesized at the same time."""
    if KOKORO_WORKERS > 0:
        return KOKORO_WORKERS
    # The fast full-precision model keeps up with one worker; int8 is slower than real time, so a
    # second worker lets the next sentence be prepared while the previous one is being synthesized.
    return 1 if _model_name() == _FP32_NAME else 2


def _tts_threads() -> int:
    """ONNX threads per worker. More threads rarely help one sentence and can land on the slow
    efficiency cores of hybrid CPUs, so stay modest."""
    if KOKORO_THREADS > 0:
        return KOKORO_THREADS
    return max(1, min((os.cpu_count() or 4) // 2, 4))


def _build_model() -> Kokoro:
    """Create one Kokoro-82M ONNX session (one per worker)."""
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


def _acquire_model() -> Kokoro:
    """Take a free session, create one while under the worker limit, or wait for one to free up."""
    global _models_created
    try:
        return _MODEL_POOL.get_nowait()
    except queue.Empty:
        pass
    with _POOL_LOCK:
        if _models_created < tts_worker_count():
            model = _build_model()
            _models_created += 1
            return model
    return _MODEL_POOL.get()


def _release_model(model: Kokoro) -> None:
    _MODEL_POOL.put(model)


def _run_model(model: Kokoro, spoken: str) -> tuple[np.ndarray, int]:
    with _PHONEMIZE_LOCK:
        phonemes = model.tokenizer.phonemize(spoken, "en-us")
    return model.create(
        phonemes, voice=get_voice_state(KOKORO_VOICE), speed=1.0, lang="en-us", is_phonemes=True
    )


def warmup_tts() -> None:
    """Create every worker session and run one tiny synthesis on each, so ONNX/espeak lazy init
    doesn't hit the first real reply."""
    if not TTS_ENABLED:
        return
    models = [_acquire_model() for _ in range(tts_worker_count())]
    try:
        for model in models:
            _run_model(model, "Hello there.")
    finally:
        for model in models:
            _release_model(model)


@lru_cache(maxsize=8)
def get_voice_state(voice: str) -> str:
    """Return the configured Kokoro-82M voice identifier."""
    return (voice or KOKORO_VOICE).strip() or "af_sarah"


def _synthesize_samples(text: str) -> tuple[int, np.ndarray] | None:
    spoken = clean_text_for_speech(text)
    if not TTS_ENABLED or not spoken:
        return None

    model = _acquire_model()
    try:
        samples, sample_rate = _run_model(model, spoken)
    finally:
        _release_model(model)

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
