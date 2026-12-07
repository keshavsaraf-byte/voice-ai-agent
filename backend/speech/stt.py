from functools import lru_cache
import math
from pathlib import Path
import av
import faster_whisper.audio as _fw_audio
from faster_whisper import WhisperModel
import numpy as np
from scipy.io.wavfile import read as wav_read
from scipy.signal import resample_poly
from backend.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_LANGUAGE, WHISPER_MODEL


def _patch_pyav_metadata_errors() -> None:
    """Strip unsupported `metadata_errors` kwarg on newer PyAV (e.g. av>=17/19)."""
    orig_open = av.open
    if getattr(orig_open, "_is_metadata_compat", False):
        return

    def _compat_open(*args, **kwargs):
        try:
            return orig_open(*args, **kwargs)
        except TypeError as exc:
            if "metadata_errors" in str(exc) and "metadata_errors" in kwargs:
                kwargs.pop("metadata_errors", None)
                return orig_open(*args, **kwargs)
            raise

    _compat_open._is_metadata_compat = True
    av.open = _compat_open
    if hasattr(_fw_audio, "av"):
        _fw_audio.av.open = _compat_open


_patch_pyav_metadata_errors()


def _load_wav_float32_16k(path: Path) -> np.ndarray | None:
    """Decode a PCM/float WAV file directly into 16kHz mono float32 without PyAV."""
    if path.suffix.lower() != ".wav":
        return None
    try:
        sample_rate, data = wav_read(str(path))
    except Exception:
        return None

    if data.size == 0:
        return np.zeros(0, dtype=np.float32)

    if data.ndim > 1:
        data = data.mean(axis=1)

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max) or 1.0
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)

    if sample_rate and int(sample_rate) != 16000 and len(audio) > 0:
        gcd = math.gcd(int(sample_rate), 16000)
        up = 16000 // gcd
        down = int(sample_rate) // gcd
        audio = resample_poly(audio, up, down).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


@lru_cache(maxsize=1)
def get_whisper():
    """Load Faster-Whisper once and reuse it across requests."""
    return WhisperModel(
        WHISPER_MODEL,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )


def transcribe_detailed(audio_path: str) -> dict:
    """Transcribe an audio file and return text plus detected language metadata."""
    path = Path(audio_path)
    if not path.exists() or path.stat().st_size == 0:
        return {"text": "", "language": WHISPER_LANGUAGE, "language_probability": 0.0}

    kwargs = {"vad_filter": True, "beam_size": 2}
    if WHISPER_LANGUAGE:
        kwargs["language"] = WHISPER_LANGUAGE

    wav_audio = _load_wav_float32_16k(path)
    if wav_audio is not None:
        if wav_audio.size == 0:
            return {"text": "", "language": WHISPER_LANGUAGE, "language_probability": 0.0}
        audio_input = wav_audio
    else:
        audio_input = str(path)

    segments, info = get_whisper().transcribe(audio_input, **kwargs)
    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
    return {
        "text": text,
        "language": getattr(info, "language", WHISPER_LANGUAGE),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
    }


def transcribe(audio_path: str) -> str:
    """Transcribe an audio file into plain text."""
    return transcribe_detailed(audio_path)["text"]
