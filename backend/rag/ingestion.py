import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP

SUPPORTED = {".pdf", ".txt", ".md"}


def compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def load_and_split(file_path: str, source_name: str | None = None):
    """Load a PDF/TXT/MD file and split it into overlapping text chunks."""
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError("Supported file types are PDF, TXT and MD.")

    if path.suffix.lower() == ".pdf":
        documents = [
            Document(page_content=page.extract_text() or "", metadata={"page": number})
            for number, page in enumerate(PdfReader(str(path)).pages)
        ]
    else:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        documents = [Document(page_content=text, metadata={})]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
    )
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
    for chunk in chunks:
        chunk.metadata["source"] = source_name or path.name
    return chunks
