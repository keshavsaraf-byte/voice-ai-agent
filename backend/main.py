from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.api.routes import router
from backend.auth import PasswordMiddleware
from backend.config import APP_PASSWORD

app = FastAPI(title="Voice AI Agent (lite)", version="2.1.0")
if APP_PASSWORD:
    app.add_middleware(PasswordMiddleware, password=APP_PASSWORD)
app.include_router(router, prefix="/api")

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
