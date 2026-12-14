"""Minimal retrieval helpers: chunking, embedding, in-memory vector search.

Deliberately small and dependency-light so every stage of the RAG path
(chunking -> embeddings -> similarity search) is readable in one file.
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from agentlab.config import default_embedding_model, embedding_kwargs

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

EMBEDDING_MODEL = default_embedding_model()
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 4


def make_embeddings(model: str = EMBEDDING_MODEL) -> Embeddings:
    """Embedding model used for both indexing and query.

    Gemini uses ``gemini-embedding-001`` through the OpenAI-compatible
    endpoint; OpenAI keeps ``text-embedding-3-small`` by default.
    """
    return OpenAIEmbeddings(**embedding_kwargs(model))


def chunk_text(text: str, *, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, preferring word boundaries.

    Overlap keeps a fact that straddles a chunk boundary retrievable from
    both sides instead of being lost between chunks.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and < size")

    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # break at the last space in the second half of the window
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary != -1:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        # advance to end-overlap, then snap to a word boundary so chunks
        # never start mid-word
        next_start = max(end - overlap, start + 1)
        if next_start > 0:
            boundary = text.find(" ", next_start, end)
            if boundary != -1:
                next_start = boundary + 1
        start = next_start
    return chunks


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[Path, str]]:
    """Load every markdown file in the knowledge-base directory."""
    docs = []
    for path in sorted(docs_dir.glob("*.md")):
        docs.append((path, path.read_text(encoding="utf-8")))
    return docs


_store: InMemoryVectorStore | None = None


def get_store(
    embeddings: Embeddings | None = None, docs_dir: Path = DOCS_DIR
) -> InMemoryVectorStore:
    """Build (and cache) the vector store over the knowledge base."""
    global _store
    if _store is None:
        store = InMemoryVectorStore(embeddings or make_embeddings())
        texts: list[str] = []
        metas: list[dict] = []
        for path, text in load_documents(docs_dir):
            for i, chunk in enumerate(chunk_text(text)):
                texts.append(chunk)
                metas.append({"source": path.name, "chunk": i})
        store.add_texts(texts, metadatas=metas)
        _store = store
    return _store


def reset_store() -> None:
    """Drop the cached store (used by tests)."""
    global _store
    _store = None


def similarity_search(query: str, *, k: int = TOP_K) -> list[dict]:
    """Top-k vector search; returns chunks with their source filenames."""
    results = get_store().similarity_search(query, k=k)
    return [
        {"source": doc.metadata.get("source", "?"), "text": doc.page_content} for doc in results
    ]
