"""FAISS vector store with a reliable vector-id -> passage mapping.

Design
------
* ``faiss.IndexFlatIP`` (exact inner-product search). With L2-normalised vectors this is cosine
  similarity. Exact search is fine for the per-request corpora (tens to a few thousand passages);
  switch to an IVF/HNSW index only if a large curated corpus needs it.
* Vector id == position in ``self.passages``. Both are only ever appended to together.
* Persistence: a directory holding ``index.faiss`` + ``passages.jsonl`` + ``meta.json``
  (format version, dim, embedding model id, count). ``load`` refuses mismatching models,
  dims or counts instead of silently returning wrong metadata.
* Updating: ``add`` appends new passages (existing passage ids are skipped). To change or remove
  passages, rebuild the store and save it again. Generated indexes are git-ignored.
* An empty store is valid: ``search`` returns ``[]``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import faiss
import numpy as np

from .exceptions import VectorStoreError
from .schemas import Passage

FORMAT_VERSION = 1


class VectorStore:
    def __init__(self, dim: int, model_id: Optional[str] = None):
        if dim < 1:
            raise VectorStoreError("dim must be >= 1")
        self.dim, self.model_id = dim, model_id
        self.index = faiss.IndexFlatIP(dim)
        self.passages: List[Passage] = []
        self._ids = set()

    def __len__(self) -> int:
        return len(self.passages)

    def add(self, passages: Sequence[Passage], vectors: np.ndarray) -> int:
        """Append passages with their vectors; returns how many were added (duplicates skipped)."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(passages) == 0:
            return 0
        if vectors.ndim != 2 or vectors.shape != (len(passages), self.dim):
            raise VectorStoreError(f"expected vectors of shape ({len(passages)}, {self.dim}), got {vectors.shape}")
        if not np.isfinite(vectors).all():
            raise VectorStoreError("vectors contain NaN/inf")
        keep = [i for i, p in enumerate(passages) if p.passage_id not in self._ids]
        if not keep:
            return 0
        self.index.add(np.ascontiguousarray(vectors[keep]))
        for i in keep:
            self.passages.append(passages[i])
            self._ids.add(passages[i].passage_id)
        return len(keep)

    def search(self, query_vector: np.ndarray, top_k: int) -> List[Tuple[Passage, float]]:
        if len(self) == 0 or top_k < 1:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise VectorStoreError(f"query dim {q.shape[1]} != index dim {self.dim}")
        scores, ids = self.index.search(q, min(top_k, len(self)))
        return [(self.passages[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def reconstruct_all(self) -> np.ndarray:
        """All stored vectors in id order (used to merge a curated store into a per-request store)."""
        if len(self) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.index.reconstruct_n(0, len(self)).astype(np.float32)

    # ------------------------------------------------------------ persistence
    def save(self, directory: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        with open(d / "passages.jsonl", "w", encoding="utf-8") as fh:
            for p in self.passages:
                fh.write(p.model_dump_json() + "\n")
        (d / "meta.json").write_text(json.dumps({
            "format_version": FORMAT_VERSION, "dim": self.dim, "model_id": self.model_id,
            "count": len(self.passages), "metric": "inner_product"}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str, expected_model_id: Optional[str] = None) -> "VectorStore":
        d = Path(directory)
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            index = faiss.read_index(str(d / "index.faiss"))
            with open(d / "passages.jsonl", encoding="utf-8") as fh:
                passages = [Passage.model_validate_json(line) for line in fh if line.strip()]
        except FileNotFoundError as exc:
            raise VectorStoreError(f"index files missing in {directory}") from exc
        except (ValueError, RuntimeError) as exc:
            raise VectorStoreError(f"index in {directory} is corrupt: {type(exc).__name__}") from exc
        if meta.get("format_version") != FORMAT_VERSION:
            raise VectorStoreError(f"unsupported index format {meta.get('format_version')}")
        if expected_model_id and meta.get("model_id") != expected_model_id:
            raise VectorStoreError(
                f"index was built with model '{meta.get('model_id')}', expected '{expected_model_id}'; rebuild it")
        if index.ntotal != len(passages) or meta.get("count") != len(passages):
            raise VectorStoreError("index and passage metadata are out of sync; rebuild the index")
        store = cls(int(meta["dim"]), meta.get("model_id"))
        store.index, store.passages = index, passages
        store._ids = {p.passage_id for p in passages}
        return store
