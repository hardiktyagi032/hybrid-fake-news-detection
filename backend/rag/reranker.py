"""BGE reranker: score (claim, passage) pairs and reorder candidates.

``PairScorer`` is the model interface. ``BGEReranker`` wraps the cross-encoder checkpoint
(default ``BAAI/bge-reranker-v2-m3``) via sentence-transformers, loaded lazily and reused.
The scorer is called with pairs in candidate order and must return one float per pair; the
alignment is verified. Scores are RELEVANCE scores, not probabilities of truth (any 0-1 range
comes from the model's output activation, not from calibration).

The real model path needs a ~2.3 GB download and was NOT run in the authoring environment.
"""
from __future__ import annotations

import logging
import math
import threading
from typing import Dict, List, Mapping, Protocol, Sequence, Tuple, runtime_checkable

from .config import RAGSettings
from .exceptions import RerankerError
from .schemas import FusedCandidate, Passage, RerankedCandidate

logger = logging.getLogger(__name__)


@runtime_checkable
class PairScorer(Protocol):
    def score(self, pairs: Sequence[Tuple[str, str]]) -> Sequence[float]:
        """One relevance score per ``(claim, passage_text)`` pair, same order."""


_MODEL_CACHE: Dict[Tuple[str, str], object] = {}
_LOCK = threading.Lock()


class BGEReranker:
    def __init__(self, model_id: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu",
                 batch_size: int = 16, max_length: int = 512):
        self.model_id, self.device, self.batch_size, self.max_length = model_id, device, batch_size, max_length

    @classmethod
    def from_settings(cls, s: RAGSettings) -> "BGEReranker":
        return cls(s.reranker_model_id, s.device, s.rerank_batch_size, s.rerank_max_length)

    def _model(self):
        key = (self.model_id, self.device)
        with _LOCK:
            if key not in _MODEL_CACHE:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise RerankerError("sentence-transformers is not installed; run `pip install -r requirements.txt`") from exc
                logger.info("Loading reranker %s on %s (first use only)", self.model_id, self.device)
                try:
                    _MODEL_CACHE[key] = CrossEncoder(self.model_id, device=self.device, max_length=self.max_length)
                except Exception as exc:
                    raise RerankerError(f"could not load reranker '{self.model_id}': {type(exc).__name__}") from exc
            return _MODEL_CACHE[key]

    def score(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        if not pairs:
            return []
        try:
            out = self._model().predict([list(p) for p in pairs], batch_size=self.batch_size, show_progress_bar=False)
        except RerankerError:
            raise
        except Exception as exc:
            raise RerankerError(f"reranking failed: {type(exc).__name__}") from exc
        return [float(x) for x in out]


class Reranker:
    def __init__(self, scorer: PairScorer, candidate_limit: int = 20, top_k: int = 5):
        if candidate_limit < 1 or top_k < 1:
            raise ValueError("candidate_limit and top_k must be >= 1")
        self.scorer, self.candidate_limit, self.top_k = scorer, candidate_limit, top_k

    def rerank(self, claim_text: str, fused: Sequence[FusedCandidate], passages_by_id: Mapping[str, Passage],
               top_k: int | None = None) -> List[RerankedCandidate]:
        candidates = list(fused)[: self.candidate_limit]
        if not candidates:
            return []
        missing = [c.passage_id for c in candidates if c.passage_id not in passages_by_id]
        if missing:
            raise RerankerError(f"candidate passages not found: {missing[:3]}")
        pairs = [(claim_text, passages_by_id[c.passage_id].retrieval_text()) for c in candidates]
        scores = list(self.scorer.score(pairs))
        if len(scores) != len(pairs):
            raise RerankerError(f"scorer returned {len(scores)} scores for {len(pairs)} pairs")
        if any(not isinstance(s, (int, float)) or not math.isfinite(s) for s in scores):
            raise RerankerError("scorer returned a non-finite or non-numeric score")
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].rrf_rank, candidates[i].passage_id))
        limit = top_k if top_k is not None else self.top_k
        return [RerankedCandidate(passage_id=candidates[i].passage_id, reranker_score=float(scores[i]),
                                  reranker_rank=r, rrf_rank=candidates[i].rrf_rank)
                for r, i in enumerate(order[:limit], start=1)]
