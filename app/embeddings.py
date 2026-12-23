"""Embedding interface with a local TF-IDF fallback (no API key needed).

Swap in a hosted embedding model by implementing `Embedder` and passing it
to `VectorStore`; the rest of the service does not change.
"""
import math, re
from collections import Counter
from typing import Protocol

TOKEN = re.compile(r"[a-z0-9]+")

def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

class TfidfEmbedder:
    """Corpus-fitted TF-IDF embedder. Deterministic and dependency-free."""
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        docs = [tokenize(t) for t in texts]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = max(len(docs), 1)
        self.idf = [math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df)]
        return self

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * len(self.vocab)
            counts = Counter(tokenize(text))
            for tok, c in counts.items():
                if tok in self.vocab:
                    i = self.vocab[tok]
                    vec[i] = (1 + math.log(c)) * self.idf[i]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    return sum(x * y for x, y in zip(a, b))
