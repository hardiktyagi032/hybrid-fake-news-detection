"""Reciprocal Rank Fusion (Cormack et al., 2009).

    rrf_score(d) = sum over ranked lists L containing d of  1 / (k + rank_L(d))

``k`` (default 60) is configurable. Lists may be of different lengths and a passage may
appear in only one list. Within one list a repeated passage id keeps its best rank.

Deterministic tie-breaking, in order: higher RRF score; better (lower) best component rank;
appearing in more lists; ascending passage id. RRF scores are rank-based relevance signals only.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

from .schemas import Candidate, FusedCandidate


def reciprocal_rank_fusion(ranked_lists: Mapping[str, Sequence[Candidate]], k: int = 60,
                           top_k: Optional[int] = None) -> List[FusedCandidate]:
    if k < 1:
        raise ValueError("RRF constant k must be >= 1")
    ranks: Dict[str, Dict[str, int]] = {}
    scores: Dict[str, Dict[str, float]] = {}
    for method, cands in ranked_lists.items():
        for c in cands:
            cur = ranks.setdefault(c.passage_id, {})
            if method not in cur or c.rank < cur[method]:
                cur[method] = c.rank
                scores.setdefault(c.passage_id, {})[method] = c.score
    fused = []
    for pid, per_method in ranks.items():
        rrf = sum(1.0 / (k + r) for r in per_method.values())
        fused.append((pid, rrf, per_method))
    fused.sort(key=lambda t: (-round(t[1], 12), min(t[2].values()), -len(t[2]), t[0]))
    if top_k is not None:
        fused = fused[:top_k]
    order = list(ranked_lists.keys())
    return [FusedCandidate(
        passage_id=pid, rrf_score=rrf, rrf_rank=i,
        methods=[m for m in order if m in per_method],
        component_ranks=dict(per_method), component_scores=dict(scores[pid]))
        for i, (pid, rrf, per_method) in enumerate(fused, start=1)]
