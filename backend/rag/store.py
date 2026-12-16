"""Document chunks kept in one JSON file (no embedding model)."""
from datetime import datetime, timezone
import json
import threading
from uuid import uuid4

from langchain_core.documents import Document

from backend.config import DOCUMENT_STORE_FILE

_LOCK = threading.RLock()


def _read() -> list[dict]:
    try:
        return json.loads(DOCUMENT_STORE_FILE.read_text(encoding="utf-8"))["documents"]
    except (OSError, ValueError, KeyError):
        return []


def _write(documents: list[dict]) -> None:
    DOCUMENT_STORE_FILE.parent.mkdir(parents=True, exist_ok=True)
    DOCUMENT_STORE_FILE.write_text(json.dumps({"documents": documents}), encoding="utf-8")


def list_documents() -> list[dict]:
    """Return metadata for all stored documents."""
    with _LOCK:
        return [
            {
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "chunks": len(d["chunks"]),
                "uploaded_at": d.get("uploaded_at"),
            }
            for d in _read()
        ]


def ingest_document(chunks, filename: str, file_hash: str) -> dict:
    """Store a document's chunks, skipping a file that was already uploaded."""
    with _LOCK:
        documents = _read()
        existing = next((d for d in documents if d.get("sha256") == file_hash), None)
        if existing:
            return {"doc_id": existing["doc_id"], "filename": existing["filename"],
                    "chunks_indexed": len(existing["chunks"]), "duplicate": True}
        doc_id = uuid4().hex[:12]
        documents.append(
            {
                "doc_id": doc_id,
                "filename": filename,
                "sha256": file_hash,
                "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "chunks": [
                    {"text": c.page_content, "metadata": {**c.metadata, "doc_id": doc_id}} for c in chunks
                ],
            }
        )
        _write(documents)
        return {"doc_id": doc_id, "filename": filename, "chunks_indexed": len(chunks), "duplicate": False}


def delete_document(doc_id: str) -> bool:
    with _LOCK:
        documents = _read()
        remaining = [d for d in documents if d["doc_id"] != doc_id]
        if len(remaining) == len(documents):
            return False
        _write(remaining)
        return True


def iter_stored_documents() -> list[Document]:
    with _LOCK:
        return [
            Document(page_content=c["text"], metadata=c["metadata"])
            for d in _read()
            for c in d["chunks"]
        ]
