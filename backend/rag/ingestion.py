import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.config import CHUNK_SIZE, CHUNK_OVERLAP

SUPPORTED = {".pdf", ".txt", ".md"}


def compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_split(file_path: str, source_name: str | None = None):
    """Load a PDF/TXT/MD file and split it into clean overlapping text chunks."""
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError("Supported file types are PDF, TXT and MD.")

    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    else:
        loader = TextLoader(str(path), autodetect_encoding=True)

    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]

    clean_source = source_name or path.name
    for chunk in chunks:
        chunk.metadata["source"] = clean_source
    return chunks
