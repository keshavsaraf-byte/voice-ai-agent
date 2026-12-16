from langchain_core.documents import Document

from backend.rag import store as store_mod
from backend.rag.ingestion import compute_file_hash, load_and_split
from backend.rag.retrieval import _bm25_scores, retrieve_documents_with_scores


def test_bm25_lexical_scoring():
    docs = [
        Document(page_content="The browser speaks each sentence aloud."),
        Document(page_content="Groq transcribes the recording."),
    ]
    scores = _bm25_scores("browser sentence", docs)
    assert scores[0] > scores.get(1, 0)


def test_upload_deduplicate_search_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod, "DOCUMENT_STORE_FILE", tmp_path / "index.json")
    notes = tmp_path / "notes.txt"
    notes.write_text("Alpha project ships in March.\n\nBeta project is paused.", encoding="utf-8")
    chunks = load_and_split(str(notes), source_name="notes.txt")
    first = store_mod.ingest_document(chunks, "notes.txt", compute_file_hash(str(notes)))
    assert first["duplicate"] is False
    assert store_mod.ingest_document(chunks, "notes.txt", compute_file_hash(str(notes)))["duplicate"] is True
    assert len(store_mod.list_documents()) == 1

    hits = retrieve_documents_with_scores("when does Alpha ship")
    assert "Alpha" in hits[0][0].page_content
    assert retrieve_documents_with_scores("summarise everything")  # no shared words: still returns text

    assert store_mod.delete_document(first["doc_id"]) is True
    assert store_mod.list_documents() == []
    assert retrieve_documents_with_scores("Alpha") == []
