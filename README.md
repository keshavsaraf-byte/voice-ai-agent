# Voice AI Agent — LangChain edition

A local-first voice-and-text AI assistant built with Python, LangChain 1.x (`create_agent` + LangGraph memory), Ollama, hybrid RAG (FAISS + BM25), Faster-Whisper STT, Kyutai Pocket TTS, and a streaming voice-first web UI.

## Architecture

- `backend/agent/executor.py`: LangChain 1.x `create_agent` graph with `InMemorySaver` multi-turn session memory and token/sentence streaming.
- `backend/agent/tools.py`: LangChain `@tool` functions (`calculator`, `search_documents`, `search_web`, `search_wikipedia`, `get_current_time`).
- `backend/llm/model.py`: Cached LangChain `ChatOllama` model.
- `backend/rag/ingestion.py`: PDF/TXT/MD loading, SHA-256 hashing, and recursive text chunking.
- `backend/rag/store.py`: Cached FAISS vector store, Hugging Face embeddings, and `manifest.json` document registry (list/delete/deduplicate).
- `backend/rag/retrieval.py`: Hybrid dense (FAISS) + lexical (BM25) retrieval with relevance score filtering.
- `backend/speech/stt.py`: Faster-Whisper transcription with VAD filtering and optional language pin.
- `backend/speech/tts.py`: Pocket TTS in-memory WAV synthesis, markdown-to-speech cleaning, and old audio cleanup.
- `backend/api/routes.py`: FastAPI REST and NDJSON streaming endpoints (`/api/voice/stream`, `/api/chat/stream`, `/api/rag/*`).
- `frontend/`: Voice-first web UI with live mic orb, auto-stop silence detection (VAD), Voice-Only view, real-time streaming text + sentence-level audio playback, and Knowledge Base drawer.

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

Open http://127.0.0.1:8000

## API endpoints

- `GET /api/health` — Backend, Ollama, Whisper, TTS, and document count status
- `POST /api/chat` / `POST /api/chat/stream` — Multi-turn agent chat (optional `speak: true`)
- `POST /api/voice` / `POST /api/voice/stream` — Voice transcription -> agent -> spoken WAV + text
- `POST /api/session/reset` — Clear conversation history for a `session_id`
- `POST /api/rag/ingest` — Upload & index PDF, TXT, or MD
- `GET /api/rag/documents` / `DELETE /api/rag/documents/{doc_id}` — List or remove indexed documents
- `POST /api/rag/ask` — Direct document Q&A with source citations

## Tests

```powershell
pytest -q
```
