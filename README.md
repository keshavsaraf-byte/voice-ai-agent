# Voice AI Agent — LangChain + PWA Edition

A local-first voice-and-text AI assistant built with Python, LangChain 1.x (`create_agent` + LangGraph memory), Ollama / cloud LLMs, hybrid RAG (FAISS + BM25), Faster-Whisper / Groq STT, Kokoro-82M ONNX TTS, and an installable **Progressive Web App (PWA)** frontend.

## Architecture

- `backend/agent/executor.py`: LangChain 1.x `create_agent` graph with `InMemorySaver` multi-turn session memory and token/sentence streaming.
- `backend/agent/tools.py`: LangChain `@tool` functions (`calculator`, `search_documents`, `search_web`, `search_wikipedia`, `get_current_time`, `find_contact`, `make_phone_call`, `send_whatsapp_message`, `open_app`, `close_app`).
- `backend/contacts_store.py`: Local contact registry (`data/contacts.json`) for resolving contact names to phone numbers.
- `backend/tools/pwa_actions.py`: PWA action emitters (`tel:`, `https://wa.me/...`, app deep links, and tab close tracking).
- `backend/llm/model.py`: Cached LangChain chat model (`Groq`, `OpenAI`, `Gemini`, or local `ChatOllama`).
- `backend/rag/ingestion.py`: PDF/TXT/MD loading, SHA-256 hashing, and recursive text chunking.
- `backend/rag/store.py`: Cached FAISS vector store, Hugging Face embeddings, and `manifest.json` document registry (list/delete/deduplicate).
- `backend/rag/retrieval.py`: Hybrid dense (FAISS) + lexical (BM25) retrieval with relevance score filtering.
- `backend/speech/stt.py`: Faster-Whisper transcription with VAD filtering and optional language pin.
- `backend/speech/tts.py`: Kokoro-82M ONNX in-memory WAV synthesis (`kokoro-onnx`), markdown-to-speech cleaning, and old audio cleanup.
- `backend/api/routes.py`: FastAPI REST and NDJSON streaming endpoints (`/api/voice/stream`, `/api/chat/stream`, `/api/rag/*`).
- `frontend/`: Installable PWA voice-first web UI (`index.html`, `style.css`, `app.js`, `manifest.webmanifest`, `sw.js`, `icons/icon-192.png`, `icons/icon-512.png`) with live mic orb, auto-stop silence detection (VAD), Voice-Only view, real-time streaming text + sentence-level audio playback, and Knowledge Base drawer.

## Requirements

- Python 3.11+ (tested on Python 3.13/3.14).
- Either a **Groq / OpenAI / Gemini API key** in `.env` (with `LLM_PROVIDER=auto`, pasting `GROQ_API_KEY` automatically switches to Groq `llama-3.3-70b-versatile`) OR [Ollama](https://ollama.com/) running locally (`llama3.2:3b`).

## Windows setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
ollama pull llama3.2:3b
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` in Chrome/Edge and click **Install app** (or the browser's install icon) to install it as a standalone desktop or mobile PWA.

## Installing as a Mobile PWA (Android / iOS)

Browsers require a **secure context** (`https://` or `http://localhost`) for Service Workers, PWA installation, and microphone (`getUserMedia`) access:

- **Option A — HTTPS Tunnel (recommended over Wi-Fi)**:
  Run Uvicorn locally (`uvicorn backend.main:app --host 0.0.0.0 --port 8000`) and expose it over HTTPS using Tailscale Serve, Cloudflare Tunnel (`cloudflared tunnel --url http://localhost:8000`), or a cloud deployment. Open the `https://` URL on your phone in Chrome (Android) or Safari (iOS) and tap **Install app** / **Add to Home Screen**.
- **Option B — USB testing on Android (`adb reverse`)**:
  Connect your phone with USB debugging enabled and run:
  ```powershell
  adb reverse tcp:8000 tcp:8000
  ```
  Then open `http://localhost:8000` in Chrome on your phone and tap **Install app**.

## API endpoints

- `GET /api/health` — Backend, Ollama, Whisper, TTS, and document count status
- `POST /api/chat` / `POST /api/chat/stream` — Multi-turn agent chat (optional `speak: true`)
- `POST /api/voice` / `POST /api/voice/stream` — Voice transcription -> agent -> spoken WAV + text
- `POST /api/session/reset` — Clear conversation history for a `session_id`
- `POST /api/rag/ingest` — Upload & index PDF, TXT, or MD
- `GET /api/rag/documents` / `DELETE /api/rag/documents/{doc_id}` — List or remove indexed documents
- `POST /api/rag/ask` — Direct document Q&A with source citations
- `GET /api/contacts` / `POST /api/contacts` / `POST /api/contacts/import` / `DELETE /api/contacts/{contact_id}` — Manage PWA contacts

## Tests

```powershell
pytest -q
```

## Deploying as a Public HTTPS PWA (Hugging Face Spaces)

This repository includes a `Dockerfile` and `.dockerignore` configured for **Hugging Face Spaces (Docker)** on port `7860`:

1. Create a new **Space** on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Docker** (`CPU basic` — 16 GB RAM, free).
2. Upload or push this repository (`backend/`, `frontend/`, `data/`, `requirements.txt`, `Dockerfile`, `.dockerignore`) to your Space (never upload `.env`).
3. In the Space's **Settings → Variables and secrets**, add:
   - `GROQ_API_KEY` (or `OPENAI_API_KEY` / `GEMINI_API_KEY`)
4. Once built, open your direct Space URL:
   `https://<your-username>-<your-space-name>.hf.space`
   Anyone can open that HTTPS link in Chrome (Android or desktop) and tap **Install app / Add to Home Screen**.
