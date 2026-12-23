"""In-memory vector store. Re-fits TF-IDF on ingest so scores stay comparable."""
from dataclasses import dataclass, field
from .chunking import chunk_text
from .embeddings import TfidfEmbedder, cosine

@dataclass
class Chunk:
    document_id: str
    chunk_index: int
    text: str
    metadata: dict = field(default_factory=dict)

@dataclass
class SearchHit:
    document_id: str
    chunk_index: int
    text: str
    score: float
    metadata: dict

class VectorStore:
    def __init__(self, chunk_size: int = 800, overlap: int = 120) -> None:
        self.chunk_size, self.overlap = chunk_size, overlap
        self.chunks: list[Chunk] = []
        self._embedder = TfidfEmbedder()
        self._vectors: list[list[float]] = []

    def add_document(self, document_id: str, text: str, metadata: dict | None = None) -> int:
        pieces = chunk_text(text, self.chunk_size, self.overlap)
        if not pieces:
            raise ValueError("document text is empty")
        # replace any previous version of this document
        self.chunks = [c for c in self.chunks if c.document_id != document_id]
        for i, piece in enumerate(pieces):
            self.chunks.append(Chunk(document_id, i, piece, metadata or {}))
        self._reindex()
        return len(pieces)

    def _reindex(self) -> None:
        texts = [c.text for c in self.chunks]
        self._embedder.fit(texts)
        self._vectors = self._embedder.embed(texts)

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks or not query.strip():
            return []
        qvec = self._embedder.embed([query])[0]
        scored = [
            SearchHit(c.document_id, c.chunk_index, c.text, cosine(qvec, v), c.metadata)
            for c, v in zip(self.chunks, self._vectors)
        ]
        scored = [h for h in scored if h.score > min_score]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def document_ids(self) -> list[str]:
        return sorted({c.document_id for c in self.chunks})
