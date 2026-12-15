from collections import Counter
import math
import re
from langchain_core.prompts import ChatPromptTemplate
from backend.config import RAG_SCORE_THRESHOLD, RETRIEVAL_K
from backend.llm.model import get_llm
from backend.rag.store import iter_stored_documents, load_store

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the supplied document context. "
        "If the context does not contain the answer, say clearly that it was not found in the uploaded documents. "
        "Keep answers concise and accurate, and cite the source filename.",
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bm25_scores(query: str, docs: list, k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
    """Lightweight BM25 lexical scoring over stored document chunks."""
    q_terms = _tokenize(query)
    if not q_terms or not docs:
        return {}

    tokenized_docs = [_tokenize(d.page_content) for d in docs]
    avg_len = sum(len(t) for t in tokenized_docs) / len(tokenized_docs)
    if avg_len == 0:
        return {}

    df = Counter()
    for tokens in tokenized_docs:
        df.update(set(tokens))

    n_docs = len(docs)
    scores: dict[int, float] = {}
    for idx, tokens in enumerate(tokenized_docs):
        if not tokens:
            continue
        tf = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * (freq * (k1 + 1.0)) / denom
        if score > 0:
            scores[idx] = score
    return scores


def retrieve_documents_with_scores(
    question: str,
    k: int = RETRIEVAL_K,
    min_score: float = RAG_SCORE_THRESHOLD,
):
    """Hybrid dense (FAISS) + lexical (BM25) retrieval returning (Document, score) pairs."""
    store = load_store()
    if store is None or not question.strip():
        return []

    candidate_k = max(k * 2, 6)
    try:
        raw_hits = store.similarity_search_with_score(question, k=candidate_k)
        dense_hits = [(doc, 1.0 / (1.0 + max(float(dist), 0.0))) for doc, dist in raw_hits]
    except Exception:
        dense_hits = [(d, 0.5) for d in store.similarity_search(question, k=candidate_k)]

    all_docs = iter_stored_documents()
    bm25_map = _bm25_scores(question, all_docs)
    max_bm25 = max(bm25_map.values(), default=0.0)

    def _doc_key(doc) -> tuple:
        return (
            doc.metadata.get("doc_id", ""),
            doc.metadata.get("source", ""),
            doc.metadata.get("start_index", -1),
            doc.page_content[:80],
        )

    combined: dict[tuple, tuple[object, float, float]] = {}
    for doc, dense_score in dense_hits:
        key = _doc_key(doc)
        combined[key] = (doc, float(dense_score), 0.0)

    if max_bm25 > 0:
        top_lexical = sorted(bm25_map.items(), key=lambda x: x[1], reverse=True)[:candidate_k]
        for idx, raw_bm25 in top_lexical:
            doc = all_docs[idx]
            norm_bm25 = raw_bm25 / max_bm25
            key = _doc_key(doc)
            if key in combined:
                prev_doc, dense_score, _ = combined[key]
                combined[key] = (prev_doc, dense_score, norm_bm25)
            else:
                combined[key] = (doc, 0.0, norm_bm25)

    scored = []
    for doc, dense_score, norm_bm25 in combined.values():
        # Combine semantic similarity with lexical bonus; keep items meeting threshold or strong exact match.
        hybrid_score = 0.75 * max(dense_score, 0.0) + 0.25 * norm_bm25
        if dense_score >= min_score or norm_bm25 >= 0.65:
            scored.append((doc, hybrid_score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]


def retrieve_documents(question: str, k: int = RETRIEVAL_K, min_score: float = RAG_SCORE_THRESHOLD):
    """Retrieve relevant document chunks using hybrid search."""
    return [doc for doc, _ in retrieve_documents_with_scores(question, k=k, min_score=min_score)]


def answer_from_documents(question: str):
    """Answer a question strictly from indexed documents with source citations."""
    store = load_store()
    if store is None:
        return {
            "answer": "No indexed documents found. Upload a PDF, TXT, or MD file first.",
            "sources": [],
        }

    docs = retrieve_documents(question)
    if not docs:
        return {
            "answer": "I couldn't find relevant information about that in your uploaded documents.",
            "sources": [],
        }

    formatted_chunks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        formatted_chunks.append(f"[Source: {source}{page_label}]\n{doc.page_content}")

    context = "\n\n".join(formatted_chunks)
    chain = RAG_PROMPT | get_llm()
    result = chain.invoke({"context": context, "question": question})
    return {
        "answer": result.content if hasattr(result, "content") else str(result),
        "sources": list(dict.fromkeys(d.metadata.get("source", "unknown") for d in docs)),
    }
