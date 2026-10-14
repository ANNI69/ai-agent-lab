"""Chunking and vector-search tests using deterministic fake embeddings."""

import math
import re

import pytest
from langchain_core.embeddings import Embeddings

import agentlab.rag as rag
from agentlab.rag import chunk_text, load_documents, reset_store, similarity_search


class BagOfWordsEmbeddings(Embeddings):
    """Lexical bag-of-words vectors: enough structure to test ranking."""

    def __init__(self, vocab_words: list[str]):
        self.vocab = {w: i for i, w in enumerate(dict.fromkeys(vocab_words))}

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * len(self.vocab)
        for word in re.findall(r"\w+", text.lower()):
            if word in self.vocab:
                vec[self.vocab[word]] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture(autouse=True)
def fresh_store(monkeypatch):
    reset_store()
    words: list[str] = []
    for _, text in load_documents():
        words.extend(re.findall(r"\w+", text.lower()))
    monkeypatch.setattr(rag, "make_embeddings", lambda: BagOfWordsEmbeddings(words))
    yield
    reset_store()


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, size=60, overlap=20)
    assert len(chunks) > 3
    assert all(len(c) <= 60 for c in chunks)
    assert chunks[0] != chunks[1]
    # overlap: the tail of chunk 1 reappears (word-aligned) in chunk 2
    head = chunks[1].split()[:6]
    assert all(w in head for w in chunks[0].split()[-2:])
    # no chunk starts mid-word: every chunk begins with a full "wordN" token
    assert all(c.split()[0].startswith("word") for c in chunks)


def test_chunk_text_validates_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello", size=0)
    with pytest.raises(ValueError):
        chunk_text("hello", size=10, overlap=10)
    assert chunk_text("   ") == []


def test_similarity_search_returns_ranked_sources():
    hits = similarity_search("1536 dimensions of the embedding vectors", k=3)
    assert len(hits) == 3
    assert all({"source", "text"} <= set(h) for h in hits)
    assert hits[0]["source"] == "chunking-and-embeddings.md"


def test_search_ranks_agent_doc_for_agent_question():
    hits = similarity_search("conditional edges routing tools node LangGraph", k=4)
    assert hits[0]["source"] == "agents-and-tools.md"
