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

CHUNK_SIZE = _env_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 120)
RETRIEVAL_K = _env_int("RETRIEVAL_K", 4)

AGENT_MAX_STEPS = _env_int("AGENT_MAX_STEPS", 20)
SESSION_HISTORY_LIMIT = _env_int("SESSION_HISTORY_LIMIT", 12)

WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "").strip() or None

# Speech is produced by the visitor's browser; this turns it on or off.
TTS_ENABLED = _env_bool("TTS_ENABLED", True)
# Set this before sharing the URL; empty means no password.
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
# Used by the date/time tool, because cloud servers run on UTC.
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Kolkata").strip()

# Vercel rejects request bodies above about 4.5 MB.
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 4)
AUDIO_TTL_SECONDS = _env_int("AUDIO_TTL_SECONDS", 600)

# Vercel only allows writing to /tmp, and what is written there does not last.
DATA_DIR = Path("/tmp/voice-agent") if os.getenv("VERCEL") else ROOT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
DOCUMENT_STORE_FILE = DATA_DIR / "document_index.json"
