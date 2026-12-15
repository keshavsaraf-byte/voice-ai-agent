from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings


def test_rag_modules_import():
    from backend.rag.ingestion import compute_file_hash, load_and_split
    from backend.rag.store import add_documents, delete_document, ingest_document, list_documents, load_store
    from backend.rag.retrieval import retrieve_documents, retrieve_documents_with_scores

    assert callable(compute_file_hash)
    assert callable(load_and_split)
    assert callable(add_documents)
    assert callable(ingest_document)
    assert callable(list_documents)
    assert callable(delete_document)
    assert callable(load_store)
    assert callable(retrieve_documents)
    assert callable(retrieve_documents_with_scores)


def test_bm25_lexical_scoring():
    from backend.rag.retrieval import _bm25_scores

    docs = [
        Document(page_content="Pocket TTS generates fast local speech on CPU."),
        Document(page_content="FAISS handles dense vector similarity search."),
    ]
    scores = _bm25_scores("Pocket TTS speech", docs)
    assert 0 in scores
    assert scores[0] > scores.get(1, 0)


def test_faiss_ingest_deduplicate_retrieve_and_delete(tmp_path, monkeypatch):
    from backend.rag import store as store_mod
    from backend.rag.retrieval import retrieve_documents_with_scores

    monkeypatch.setattr(store_mod, "VECTOR_STORE_DIR", str(tmp_path))
    monkeypatch.setattr(store_mod, "get_embeddings", lambda: FakeEmbeddings(size=32))
    store_mod.invalidate_store_cache()

    chunks = [
        Document(page_content="Alpha project uses Pocket TTS for local voice synthesis.", metadata={"source": "notes.txt", "start_index": 0}),
        Document(page_content="Beta module handles Faster-Whisper transcription.", metadata={"source": "notes.txt", "start_index": 60}),
    ]
    res1 = store_mod.ingest_document(chunks, filename="notes.txt", file_hash="hash123")
    assert res1["chunks_indexed"] == 2
    assert res1["duplicate"] is False

    res2 = store_mod.ingest_document(chunks, filename="notes.txt", file_hash="hash123")
    assert res2["duplicate"] is True
    assert len(store_mod.list_documents()) == 1

    hits = retrieve_documents_with_scores("Pocket TTS synthesis", k=2, min_score=-1.0)
    assert len(hits) >= 1
    assert any("Pocket TTS" in doc.page_content for doc, _ in hits)

    assert store_mod.delete_document(res1["doc_id"]) is True
    assert store_mod.list_documents() == []
    assert store_mod.load_store() is None
    store_mod.invalidate_store_cache()
