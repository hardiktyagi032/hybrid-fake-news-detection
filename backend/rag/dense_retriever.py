"""Dense semantic retrieval: BGE-M3 embeddings + FAISS."""
from __future__ import annotations

from typing import List, Optional, Sequence

from .embedding_service import Embedder
from .schemas import Candidate, Passage
from .vector_store import VectorStore


def build_store(embedder: Embedder, passages: Sequence[Passage], base: Optional[VectorStore] = None) -> VectorStore:
    """Create a store for ``passages`` (embedded with ``embedder``), optionally seeded with ``base``.

    ``base`` (e.g. a persisted curated corpus) is copied by reconstructing its stored vectors, so
    nothing is re-embedded. Its ``model_id`` must match the embedder's.
    """
    store = VectorStore(embedder.dim, embedder.model_id)
    if base is not None and len(base):
        store.add(base.passages, base.reconstruct_all())
    new = [p for p in passages if p.passage_id not in store._ids]
    if new:
        store.add(new, embedder.encode_passages([p.retrieval_text() for p in new]))
    return store


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder, self.store = embedder, store

    def retrieve(self, query: str, top_k: int = 20) -> List[Candidate]:
        if len(self.store) == 0 or top_k < 1 or not query.strip():
            return []
        qvec = self.embedder.encode_queries([query])[0]
        return [Candidate(passage_id=p.passage_id, method="dense", rank=r, score=s)
                for r, (p, s) in enumerate(self.store.search(qvec, top_k), start=1)]
