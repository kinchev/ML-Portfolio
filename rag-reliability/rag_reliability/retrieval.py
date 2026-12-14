"""Comparable lexical and dense retrieval baselines."""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("At least one chunk is required")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(chunk.text for chunk in chunks)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not query.strip():
            return []
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[int(i)], float(scores[i])) for i in order if scores[i] > 0]


class DenseIndex:
    def __init__(self, chunks: list[Chunk], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if not chunks:
            raise ValueError("At least one chunk is required")
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        # CPU keeps the embedding model usable alongside a local GPU-backed Ollama model.
        self.model = SentenceTransformer(model_name, device="cpu")
        self.matrix = self.model.encode(
            [chunk.text for chunk in chunks], convert_to_numpy=True, normalize_embeddings=True
        )

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not query.strip():
            return []
        vector = self.model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        scores = self.matrix @ vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[int(i)], float(scores[i])) for i in order]


def build_index(chunks: list[Chunk], mode: str = "tfidf") -> TfidfIndex | DenseIndex:
    if mode == "tfidf":
        return TfidfIndex(chunks)
    if mode == "dense":
        return DenseIndex(chunks)
    raise ValueError(f"Unknown retrieval mode: {mode}")
