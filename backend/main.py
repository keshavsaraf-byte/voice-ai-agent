from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router
from backend.config import AUDIO_DIR, PRELOAD_MODELS, TTS_ENABLED
from backend.rag.store import load_store
from backend.speech.stt import get_whisper
from backend.speech.tts import cleanup_old_audio, get_tts_model, get_voice_state
from backend.config import POCKET_TTS_VOICE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cleanup_old_audio(AUDIO_DIR)
    load_store()
    if PRELOAD_MODELS:
        get_whisper()
        if TTS_ENABLED:
            get_tts_model()
            get_voice_state(POCKET_TTS_VOICE)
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
