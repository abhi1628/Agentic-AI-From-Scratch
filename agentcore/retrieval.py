"""Text search from scratch: tokenising, BM25, embeddings, a vector store, chunking.

Used by memory (chapter 5), RAG (chapter 6) and the CO-PO mapper, which retrieves
the official Programme Outcome statements most relevant to each Course Outcome.

Everything here is plain Python, so it runs anywhere. ``OllamaEmbedder`` swaps
in a real neural embedding model when you have one.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .llm import post_json

STOPWORDS = frozenset(
    """a an and are as at be by can for from has have in into is it its of on or that the their
    this to was were will with which using use used able students student course unit should
    also such these those than then them they we you your our what why how when where who does do did
    should would could i me my""".split()
)


def stem(word: str) -> str:
    """A deliberately small suffix stripper (enough to match design/designing/designs)."""
    for suffix in ("ational", "ization", "ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if keep_stopwords or (w not in STOPWORDS and len(w) > 1)]


# --------------------------------------------------------------------------- #
# BM25: the classic keyword ranking function
# --------------------------------------------------------------------------- #


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = list(docs)
        self.tokens = [tokenize(d) for d in self.docs]
        self.avg_len = sum(map(len, self.tokens)) / max(len(self.tokens), 1)
        df: Counter[str] = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(t) for t in self.tokens]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, toks in zip(self.tf, self.tokens, strict=True):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * len(toks) / (self.avg_len or 1))
            for term in q:
                if term in tf:
                    s += self.idf[term] * tf[term] * (self.k1 + 1) / (tf[term] + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return [(i, s) for i, s in ranked[:k] if s > 0]


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class HashingEmbedder:
    """Offline embeddings by feature hashing of words, word pairs and character trigrams.

    It knows nothing about meaning, but it is deterministic, needs no download, and
    is good enough to teach how vector search works. Character trigrams give some
    robustness to spelling and word forms.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            for w in toks:
                padded = f"#{w}#"
                feats += [padded[i : i + 3] for i in range(len(padded) - 2)]
            for f in feats:
                idx, sign = self._bucket(f)
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OllamaEmbedder:
    """Real embeddings from a local Ollama model such as ``nomic-embed-text``."""

    def __init__(self, model: str = "nomic-embed-text", host: str = "http://localhost:11434") -> None:
        self.model, self.host = model, host.rstrip("/")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        data = post_json(f"{self.host}/api/embed", {"model": self.model, "input": list(texts)})
        return data["embeddings"]


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #


@dataclass
class Hit:
    text: str
    score: float
    meta: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """An in-memory vector store with cosine similarity search."""

    def __init__(self, embedder: Any = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.texts: list[str] = []
        self.metas: list[dict[str, Any]] = []
        self.vectors: list[list[float]] = []

    def add(self, texts: Sequence[str], metas: Sequence[dict[str, Any]] | None = None) -> None:
        if not texts:
            return
        self.texts += list(texts)
        self.metas += list(metas or [{} for _ in texts])
        self.vectors += self.embedder.embed(texts)

    def __len__(self) -> int:
        return len(self.texts)

    def search(self, query: str, k: int = 4, where: Callable[[dict], bool] | None = None) -> list[Hit]:
        if not self.texts:
            return []
        q = self.embedder.embed([query])[0]
        scored = [
            Hit(t, cosine(q, v), m)
            for t, v, m in zip(self.texts, self.vectors, self.metas, strict=True)
            if where is None or where(m)
        ]
        return sorted(scored, key=lambda h: -h.score)[:k]


def hybrid_search(query: str, store: VectorStore, k: int = 4, rrf_k: int = 60) -> list[Hit]:
    """Combine BM25 and vector rankings with reciprocal rank fusion."""
    if not store.texts:
        return []
    bm = BM25(store.texts)
    keyword_rank = [i for i, _ in bm.search(query, k=len(store.texts))]
    q = store.embedder.embed([query])[0]
    vector_rank = sorted(range(len(store.texts)), key=lambda i: -cosine(q, store.vectors[i]))
    fused: dict[int, float] = {}
    for ranking in (keyword_rank, vector_rank):
        for r, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r + 1)
    best = sorted(fused, key=lambda i: -fused[i])[:k]
    return [Hit(store.texts[i], fused[i], store.metas[i]) for i in best]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and sentence boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for p in paragraphs:
        if len(p) <= size:
            pieces.append(p)
        else:
            pieces += [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > size:
            chunks.append(current)
            tail = current[-overlap:]
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail  # start the overlap on a word
            current = f"{tail} {piece}" if overlap else piece
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks
