"""BGE-M3 dense embeddings.

``Embedder`` is the interface the rest of the package depends on. ``BGEM3Embedder`` is the
real implementation (sentence-transformers + PyTorch, CPU by default). Model weights are
loaded lazily, once per process per (model id, device), and reused across requests.

Consistency rule: queries and passages go through the same model, the same max length and
the same L2 normalisation, so inner product == cosine similarity (FAISS ``IndexFlatIP``).
BGE-M3 needs no query instruction prefix. This code path needs the model download (~2.3 GB)
and was NOT executed in the authoring environment; offline tests use a deterministic mock
embedder (``rag.mocks``).
"""
from __future__ import annotations

import logging
import threading
from typing import Dict, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from .config import RAGSettings
from .exceptions import EmbeddingError

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    model_id: str

    @property
    def dim(self) -> int: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """float32 array (n, dim), L2-normalised."""

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        """float32 array (n, dim), L2-normalised."""


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


_MODEL_CACHE: Dict[Tuple[str, str], object] = {}
_LOCK = threading.Lock()


class BGEM3Embedder:
    def __init__(self, model_id: str = "BAAI/bge-m3", device: str = "cpu", batch_size: int = 16, max_length: int = 512):
        self.model_id, self.device = model_id, device
        self.batch_size, self.max_length = batch_size, max_length

    @classmethod
    def from_settings(cls, s: RAGSettings) -> "BGEM3Embedder":
        return cls(s.embedding_model_id, s.device, s.embed_batch_size, s.embed_max_length)

    def _model(self):
        key = (self.model_id, self.device)
        with _LOCK:
            if key not in _MODEL_CACHE:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:
                    raise EmbeddingError("sentence-transformers is not installed; run `pip install -r requirements.txt`") from exc
                logger.info("Loading embedding model %s on %s (first use only)", self.model_id, self.device)
                try:
                    model = SentenceTransformer(self.model_id, device=self.device)
                    model.max_seq_length = self.max_length
                except Exception as exc:  # download/OOM/etc.
                    raise EmbeddingError(f"could not load embedding model '{self.model_id}': {type(exc).__name__}") from exc
                _MODEL_CACHE[key] = model
            return _MODEL_CACHE[key]

    @property
    def dim(self) -> int:
        return int(self._model().get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        try:
            vecs = self._model().encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True,
                                        normalize_embeddings=True, show_progress_bar=False)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"embedding failed: {type(exc).__name__}") from exc
        return l2_normalize(vecs)

    encode_queries = _encode
    encode_passages = _encode
