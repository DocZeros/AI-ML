"""Vector-only baseline retriever over RFC chunks using TF-IDF cosine similarity."""

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_chunks(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load processed RFC chunks from a JSONL file."""
    chunks: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


class VectorRetriever:
    """Dense-style TF-IDF vector retriever over RFC section chunks."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        corpus = [
            f"{c['rfc']} Section {c['section']} {c['title']}\n{c['text']}"
            for c in chunks
        ]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
        )
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top-k chunks ranked by cosine similarity."""
        if not self.chunks or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        top_indices = scores.argsort()[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = dict(self.chunks[int(idx)])
            chunk["score"] = float(scores[int(idx)])
            chunk["retrieval_source"] = "vector"
            results.append(chunk)
        return results
