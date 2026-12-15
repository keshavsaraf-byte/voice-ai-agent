from contextlib import asynccontextmanager
import logging
from pathlib import Path
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.agent.executor import get_agent
from backend.api.routes import router
from backend.config import AUDIO_DIR, KOKORO_VOICE, PRELOAD_MODELS, TTS_ENABLED
from backend.rag.store import load_store
from backend.speech.stt import get_whisper
from backend.speech.tts import cleanup_old_audio, get_voice_state, warmup_tts

logger = logging.getLogger(__name__)


def _warmup_models() -> None:
    try:
        get_agent()
        get_whisper()
        if TTS_ENABLED:
            get_voice_state(KOKORO_VOICE)
            warmup_tts()
    except Exception:
        logger.exception("Model warm-up failed; the first request will load models lazily")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cleanup_old_audio(AUDIO_DIR)
    load_store()
    if PRELOAD_MODELS:
        _warmup_models()
    else:
        threading.Thread(target=_warmup_models, daemon=True).start()
    yield


app = FastAPI(title="Voice AI Agent with LangChain", version="2.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix="/api")

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
