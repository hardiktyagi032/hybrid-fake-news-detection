"""Central RAG settings.

All tunables live here. Values come from environment variables (prefix ``RAG_``
unless noted) and, optionally, a local ``.env`` file. Secrets are never given
defaults and are excluded from ``repr`` so they cannot leak through logging.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Mapping, Optional

from .exceptions import ConfigurationError


def _parse(name: str, raw: str, kind: type):
    try:
        if kind is bool:
            low = raw.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ValueError
        return kind(raw.strip())
    except ValueError:
        raise ConfigurationError(f"Invalid value for {name}: expected {kind.__name__}") from None


@dataclass(frozen=True)
class RAGSettings:
    # --- secrets (env names: NEWSAPI_KEY, GOOGLE_FACTCHECK_API_KEY) ---------
    newsapi_key: Optional[str] = field(default=None, repr=False)
    google_factcheck_key: Optional[str] = field(default=None, repr=False)

    # --- source endpoints / switches ---------------------------------------
    newsapi_url: str = "https://newsapi.org/v2/everything"
    gdelt_url: str = "https://api.gdeltproject.org/api/v2/doc/doc"
    factcheck_url: str = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    enable_newsapi: bool = True
    enable_gdelt: bool = True
    enable_factcheck: bool = True
    source_language: str = "en"          # NewsAPI/FactCheck language code
    gdelt_source_lang: str = "english"   # GDELT 'sourcelang:' filter ('' disables)
    gdelt_timespan: str = "3months"
    source_max_results: int = 20         # per source, per claim
    max_source_workers: int = 6

    # --- resilience --------------------------------------------------------
    request_timeout_s: float = 10.0
    max_retries: int = 2                 # retries AFTER the first attempt
    backoff_base_s: float = 0.5
    max_retry_after_s: float = 5.0       # longer Retry-After => give up, report rate limit

    # --- models ------------------------------------------------------------
    embedding_model_id: str = "BAAI/bge-m3"
    reranker_model_id: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"                  # "cpu" | "cuda" | "cuda:0"
    embed_batch_size: int = 16
    embed_max_length: int = 512
    rerank_batch_size: int = 16
    rerank_max_length: int = 512

    # --- retrieval limits --------------------------------------------------
    bm25_top_k: int = 20
    dense_top_k: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20          # fused candidates sent to the reranker
    final_top_k: int = 5                 # hard cap on evidence per claim

    # --- passages ----------------------------------------------------------
    chunk_max_words: int = 150
    chunk_overlap_sentences: int = 1

    # --- claims / input limits --------------------------------------------
    max_claims: int = 5
    claim_max_chars: int = 500
    max_text_chars: int = 50_000

    # --- index -------------------------------------------------------------
    curated_index_dir: Optional[str] = None  # optional persisted FAISS corpus

    log_level: str = "INFO"

    def __post_init__(self):
        positives = ["source_max_results", "max_source_workers", "embed_batch_size", "embed_max_length",
                     "rerank_batch_size", "rerank_max_length", "bm25_top_k", "dense_top_k", "rrf_k",
                     "rerank_candidates", "final_top_k", "chunk_max_words", "max_claims",
                     "claim_max_chars", "max_text_chars"]
        for name in positives:
            if getattr(self, name) < 1:
                raise ConfigurationError(f"{name} must be >= 1")
        if self.request_timeout_s <= 0:
            raise ConfigurationError("request_timeout_s must be > 0")
        if self.max_retries < 0 or self.chunk_overlap_sentences < 0:
            raise ConfigurationError("max_retries and chunk_overlap_sentences must be >= 0")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, load_dotenv_file: bool = True) -> "RAGSettings":
        """Build settings from ``env`` (default ``os.environ``) and an optional ``.env`` file."""
        if env is None:
            if load_dotenv_file:
                try:
                    from dotenv import load_dotenv

                    load_dotenv(override=False)
                except ImportError:  # python-dotenv is optional at runtime
                    pass
            env = os.environ
        kwargs = {}
        for f in fields(cls):
            if f.name in ("newsapi_key", "google_factcheck_key"):
                continue
            raw = env.get(f"RAG_{f.name.upper()}")
            if raw is None or raw == "":
                continue
            kind = {"int": int, "float": float, "bool": bool}.get(str(f.type).replace("typing.", ""), str)
            if "Optional" in str(f.type):
                kind = str
            kwargs[f.name] = _parse(f"RAG_{f.name.upper()}", raw, kind)
        kwargs["newsapi_key"] = (env.get("NEWSAPI_KEY") or "").strip() or None
        kwargs["google_factcheck_key"] = (env.get("GOOGLE_FACTCHECK_API_KEY") or "").strip() or None
        return cls(**kwargs)
