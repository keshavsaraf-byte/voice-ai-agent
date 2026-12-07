from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import threading
from uuid import uuid4
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from backend.config import EMBEDDING_MODEL, VECTOR_STORE_DIR

_LOCK = threading.RLock()
_STORE_CACHE: FAISS | None = None
_STORE_DIR_CACHE: str | None = None


@lru_cache(maxsize=1)
def get_embeddings():
    """Load and cache the sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _store_path() -> Path:
    return Path(VECTOR_STORE_DIR)


def _manifest_path() -> Path:
    return _store_path() / "manifest.json"


def _read_manifest() -> dict:
    path = _manifest_path()
    if not path.exists():
        return {"documents": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("documents"), list):
            return data
    except Exception:
        pass
    return {"documents": []}


def _write_manifest(data: dict) -> None:
    store_dir = _store_path()
    store_dir.mkdir(parents=True, exist_ok=True)
    _manifest_path().write_text(json.dumps(data, indent=2), encoding="utf-8")


def invalidate_store_cache() -> None:
    """Clear the in-memory FAISS cache."""
    global _STORE_CACHE, _STORE_DIR_CACHE
    with _LOCK:
        _STORE_CACHE = None
        _STORE_DIR_CACHE = None


def load_store() -> FAISS | None:
    """Load the FAISS index from memory cache or disk if present."""
    global _STORE_CACHE, _STORE_DIR_CACHE
    current_dir = VECTOR_STORE_DIR
    with _LOCK:
        if _STORE_CACHE is not None and _STORE_DIR_CACHE == current_dir:
            return _STORE_CACHE
        path = Path(current_dir)
        if not (path / "index.faiss").exists():
            return None
        _STORE_CACHE = FAISS.load_local(
            str(path), get_embeddings(), allow_dangerous_deserialization=True
        )
        _STORE_DIR_CACHE = current_dir
        return _STORE_CACHE


def list_documents() -> list[dict]:
    """Return metadata for all indexed documents."""
    with _LOCK:
        docs = _read_manifest()["documents"]
        return [
            {
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "chunks": d["chunk_count"],
                "uploaded_at": d.get("uploaded_at"),
            }
            for d in docs
        ]


def has_document_hash(file_hash: str) -> dict | None:
    """Return existing document entry if a file with the same SHA-256 is already indexed."""
    with _LOCK:
        for doc in _read_manifest()["documents"]:
            if doc.get("sha256") == file_hash:
                return doc
        return None


def add_documents(chunks) -> int:
    """Add chunks directly to FAISS and return the number of indexed chunks."""
    result = ingest_document(chunks, filename=None, file_hash=None)
    return result["chunks_indexed"]


def ingest_document(chunks, filename: str | None, file_hash: str | None) -> dict:
    """Index chunks into FAISS and record the document in manifest.json."""
    global _STORE_CACHE, _STORE_DIR_CACHE
    if not chunks:
        return {"doc_id": None, "filename": filename, "chunks_indexed": 0, "duplicate": False}

    with _LOCK:
        if file_hash:
            existing = has_document_hash(file_hash)
            if existing:
                return {
                    "doc_id": existing["doc_id"],
                    "filename": existing["filename"],
                    "chunks_indexed": existing["chunk_count"],
                    "duplicate": True,
                }

        doc_id = uuid4().hex[:12]
        chunk_ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
        for chunk in chunks:
            chunk.metadata["doc_id"] = doc_id

        path = _store_path()
        path.mkdir(parents=True, exist_ok=True)
        store = load_store()
        if store is not None:
            store.add_documents(chunks, ids=chunk_ids)
        else:
            store = FAISS.from_documents(chunks, get_embeddings(), ids=chunk_ids)

        store.save_local(str(path))
        _STORE_CACHE = store
        _STORE_DIR_CACHE = VECTOR_STORE_DIR

        if filename:
            manifest = _read_manifest()
            manifest["documents"].append(
                {
                    "doc_id": doc_id,
                    "filename": filename,
                    "sha256": file_hash,
                    "chunk_count": len(chunks),
                    "chunk_ids": chunk_ids,
                    "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            )
            _write_manifest(manifest)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "chunks_indexed": len(chunks),
            "duplicate": False,
        }


def delete_document(doc_id: str) -> bool:
    """Delete a document's chunks from FAISS and manifest.json."""
    global _STORE_CACHE, _STORE_DIR_CACHE
    with _LOCK:
        manifest = _read_manifest()
        target = next((d for d in manifest["documents"] if d["doc_id"] == doc_id), None)
        if not target:
            return False

        remaining = [d for d in manifest["documents"] if d["doc_id"] != doc_id]
        store = load_store()
        if store is not None and target.get("chunk_ids"):
            if not remaining:
                for fname in ("index.faiss", "index.pkl"):
                    (_store_path() / fname).unlink(missing_ok=True)
                _STORE_CACHE = None
                _STORE_DIR_CACHE = None
            else:
                store.delete(target["chunk_ids"])
                store.save_local(str(_store_path()))
                _STORE_CACHE = store
                _STORE_DIR_CACHE = VECTOR_STORE_DIR

        manifest["documents"] = remaining
        _write_manifest(manifest)
        return True


def iter_stored_documents():
    """Return all Document objects currently in the FAISS docstore."""
    store = load_store()
    if store is None or not hasattr(store, "docstore"):
        return []
    doc_dict = getattr(store.docstore, "_dict", None)
    if not isinstance(doc_dict, dict):
        return []
    return list(doc_dict.values())
