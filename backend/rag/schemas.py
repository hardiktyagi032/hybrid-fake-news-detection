"""Typed data models: pipeline input, internal records/passages, and the output contract.

Output contract (version ``SCHEMA_VERSION``) is what the wider backend and the NLI
module consume. Retrieval and reranker scores are relevance signals only; they are
NOT probabilities that a claim is true.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"
SCORE_SEMANTICS = (
    "BM25, vector similarity, RRF and reranker scores measure retrieval relevance only. "
    "They are not probabilities that a claim is true. NLI labels are reported separately."
)

SourceType = Literal["newsapi", "gdelt", "factcheck", "curated"]
TextKind = Literal["full_text", "snippet", "title_only", "factcheck_summary"]
RetrievalStatus = Literal["evidence_found", "no_evidence", "retrieval_failed"]
NLIStatus = Literal["not_run", "completed", "failed"]
NLILabel = Literal["Supported", "Contradicted", "Unknown"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- input
class RAGRequest(_Model):
    """Input contract. Provide ``claims`` (preferred, from the upstream service) and/or ``text``."""

    request_id: str = Field(default_factory=lambda: f"req-{uuid.uuid4().hex[:12]}")
    text: Optional[str] = None
    article_url: Optional[str] = None
    claims: Optional[List[str]] = None
    max_evidence_per_claim: int = Field(default=5, ge=1, le=50)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, v):
        return v.strip() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _need_claims_or_text(self):
        has_claims = bool(self.claims) and any(isinstance(c, str) and c.strip() for c in self.claims)
        has_text = bool(self.text)
        if not has_claims and not has_text:
            raise ValueError("Provide at least one non-empty claim in 'claims' or non-empty 'text'")
        return self


# --------------------------------------------------------------- source / passages
class SearchQuery(_Model):
    claim_id: str
    claim_text: str
    keywords: List[str]
    general: str      # query string for NewsAPI
    gdelt: str        # query string for GDELT
    factcheck: str    # query string for Google Fact Check


class SourceRecord(_Model):
    """Common representation of one item returned by an evidence API.

    ``text_kind`` states how much of the article we actually hold:
    ``snippet`` (API description/excerpt), ``title_only`` (headline only),
    ``factcheck_summary`` (built from fact-check fields), ``full_text`` (complete body).
    """

    record_id: Optional[str] = None
    source_type: SourceType
    title: Optional[str] = None
    text: str = ""
    text_kind: TextKind = "snippet"
    truncated: bool = False
    url: Optional[str] = None
    publisher: Optional[str] = None
    published_at: Optional[str] = None
    language: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class SourceFetch(_Model):
    """Result of one client call: records plus a count of unusable raw items skipped."""

    source: str
    records: List[SourceRecord] = Field(default_factory=list)
    skipped: int = 0


class Provenance(_Model):
    """Another record that maps onto a passage (same URL, or identical text = syndicated copy)."""

    relationship: Literal["same_url", "same_text"]
    record_id: str
    url: str
    publisher: Optional[str] = None
    source_type: SourceType
    title: Optional[str] = None


class Passage(_Model):
    passage_id: str
    record_id: str
    title: Optional[str] = None
    text: str
    url: str
    publisher: Optional[str] = None
    published_at: Optional[str] = None
    source_type: SourceType
    text_kind: TextKind = "snippet"
    truncated: bool = False
    chunk_index: int = 0
    chunk_count: int = 1
    also_reported_by: List[Provenance] = Field(default_factory=list)
    extra: Dict[str, Any] = Field(default_factory=dict)

    def retrieval_text(self) -> str:
        """Text used for BM25, embeddings and reranking: headline + passage."""
        if self.title and self.title.lower() not in self.text.lower():
            return f"{self.title}. {self.text}"
        return self.text


# --------------------------------------------------------------------- candidates
class Candidate(_Model):
    passage_id: str
    method: Literal["bm25", "dense"]
    rank: int = Field(ge=1)
    score: float


class FusedCandidate(_Model):
    passage_id: str
    rrf_score: float
    rrf_rank: int
    methods: List[str]
    component_ranks: Dict[str, int]
    component_scores: Dict[str, float]


class RerankedCandidate(_Model):
    """``reranker_*`` are None only when the reranker failed and RRF order was used as a fallback."""

    passage_id: str
    reranker_score: Optional[float] = None
    reranker_rank: Optional[int] = None
    rrf_rank: int


# --------------------------------------------------------------------------- NLI
class NLIPair(_Model):
    """One claim-evidence pair sent to the (separate) DeBERTa NLI module."""

    claim_id: str
    evidence_id: str
    claim_text: str
    evidence_text: str
    evidence_title: Optional[str] = None
    evidence_url: Optional[str] = None


class NLIOutput(_Model):
    """Expected NLI response per pair. ``scores`` is optional (model-dependent)."""

    claim_id: Optional[str] = None
    evidence_id: Optional[str] = None
    label: str
    scores: Optional[Dict[str, float]] = None


class NLIResult(_Model):
    label: NLILabel
    scores: Optional[Dict[str, float]] = None
    verifier: Optional[str] = None


# -------------------------------------------------------------------------- output
class PipelineWarning(_Model):
    code: str
    message: str
    source: Optional[str] = None
    claim_id: Optional[str] = None


class EvidenceItem(_Model):
    evidence_id: str
    title: Optional[str] = None
    snippet: str
    url: str
    publisher: Optional[str] = None
    published_at: Optional[str] = None
    source_type: SourceType
    text_kind: TextKind
    truncated: bool = False
    retrieval_methods: List[str]
    rrf_rank: int
    rrf_score: float
    component_ranks: Dict[str, int]
    component_scores: Dict[str, float]
    reranker_score: Optional[float] = None   # None => reranker unavailable (see warnings)
    reranker_rank: Optional[int] = None
    also_reported_by: List[Provenance] = Field(default_factory=list)
    extra: Dict[str, Any] = Field(default_factory=dict)
    nli: Optional[NLIResult] = None


class ClaimResult(_Model):
    claim_id: str
    claim_text: str
    evidence: List[EvidenceItem] = Field(default_factory=list)
    retrieval_status: RetrievalStatus
    nli_status: NLIStatus = "not_run"
    source_status: Dict[str, str] = Field(default_factory=dict)
    warnings: List[PipelineWarning] = Field(default_factory=list)


class RAGResponse(_Model):
    schema_version: str = SCHEMA_VERSION
    request_id: str
    article_url: Optional[str] = None
    claims: List[ClaimResult] = Field(default_factory=list)
    warnings: List[PipelineWarning] = Field(default_factory=list)
    timings_ms: Dict[str, float] = Field(default_factory=dict)
    score_semantics: str = SCORE_SEMANTICS


# ------------------------------------------------------------------ debug tracing
class ClaimTrace(_Model):
    """Intermediate outputs for one claim (used by the demo and for debugging)."""

    claim_id: str
    claim_text: str
    queries: Optional[SearchQuery] = None
    source_summaries: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    source_records: List[SourceRecord] = Field(default_factory=list)
    passages: List[Passage] = Field(default_factory=list)
    bm25: List[Candidate] = Field(default_factory=list)
    dense: List[Candidate] = Field(default_factory=list)
    fused: List[FusedCandidate] = Field(default_factory=list)
    reranked: List[RerankedCandidate] = Field(default_factory=list)
    nli_pairs: List[NLIPair] = Field(default_factory=list)
    nli_outputs: List[NLIResult] = Field(default_factory=list)


class RAGTrace(_Model):
    claims: List[ClaimTrace] = Field(default_factory=list)
