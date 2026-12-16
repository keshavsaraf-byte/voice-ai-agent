from pathlib import Path
import os
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# LLM provider: auto | groq | openai | gemini | ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_DIR = str(ROOT_DIR / os.getenv("VECTOR_STORE_DIR", "data/vector_store"))
CHUNK_SIZE = _env_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 120)
RETRIEVAL_K = _env_int("RETRIEVAL_K", 4)
RAG_SCORE_THRESHOLD = _env_float("RAG_SCORE_THRESHOLD", 0.30)

AGENT_MAX_STEPS = _env_int("AGENT_MAX_STEPS", 20)
SESSION_HISTORY_LIMIT = _env_int("SESSION_HISTORY_LIMIT", 12)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "").strip() or None
STT_PROVIDER = os.getenv("STT_PROVIDER", "auto").strip().lower()

TTS_ENABLED = _env_bool("TTS_ENABLED", True)
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "af_sarah")
KOKORO_MODEL_DIR = ROOT_DIR / "data" / "models" / "kokoro"
# auto = use the full-precision model if it has been downloaded, else the int8 one (much slower on CPU)
KOKORO_MODEL = os.getenv("KOKORO_MODEL", "auto").strip().lower()  # auto | fp32 | int8
KOKORO_THREADS = _env_int("KOKORO_THREADS", 0)  # ONNX threads per synthesis worker; 0 = auto
KOKORO_WORKERS = _env_int("KOKORO_WORKERS", 0)  # sentences synthesized in parallel; 0 = auto
PRELOAD_MODELS = _env_bool("PRELOAD_MODELS", False)

MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 20)
AUDIO_TTL_SECONDS = _env_int("AUDIO_TTL_SECONDS", 600)

AUDIO_DIR = ROOT_DIR / "data" / "audio"
DOCUMENTS_DIR = ROOT_DIR / "data" / "documents"
