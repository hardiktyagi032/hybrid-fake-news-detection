"""Package ranked passages into the output schema, preserving provenance."""
from __future__ import annotations

from typing import List, Mapping, Sequence

from .schemas import EvidenceItem, FusedCandidate, Passage, RerankedCandidate


def make_evidence_id(claim_id: str, position: int) -> str:
    return f"{claim_id}-evidence-{position:03d}"


def build_evidence(claim_id: str, reranked: Sequence[RerankedCandidate], passages_by_id: Mapping[str, Passage],
                   fused_by_id: Mapping[str, FusedCandidate]) -> List[EvidenceItem]:
    """One :class:`EvidenceItem` per reranked candidate, in reranked order.

    Nothing is filtered by content: passages that contradict the claim are kept exactly like
    supporting ones. All metadata comes from the source record; nothing is generated.
    """
    items = []
    for pos, rc in enumerate(reranked, start=1):
        p, f = passages_by_id[rc.passage_id], fused_by_id[rc.passage_id]
        items.append(EvidenceItem(
            evidence_id=make_evidence_id(claim_id, pos), title=p.title, snippet=p.text, url=p.url,
            publisher=p.publisher, published_at=p.published_at, source_type=p.source_type, text_kind=p.text_kind,
            truncated=p.truncated, retrieval_methods=list(f.methods), rrf_rank=f.rrf_rank, rrf_score=f.rrf_score,
            component_ranks=dict(f.component_ranks), component_scores=dict(f.component_scores),
            reranker_score=rc.reranker_score, reranker_rank=rc.reranker_rank,
            also_reported_by=[x.model_copy() for x in p.also_reported_by], extra=dict(p.extra)))
    return items
