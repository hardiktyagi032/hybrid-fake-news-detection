"""Typed errors for the RAG module.

Every error derives from :class:`RAGError` so callers can catch one base class.
Source errors carry a stable ``code`` that the pipeline turns into a structured
warning. Error messages NEVER contain request URLs, query strings or API keys.
"""
from __future__ import annotations

from typing import Optional


class RAGError(Exception):
    """Base class for all RAG module errors."""

    code = "RAG_ERROR"


class ConfigurationError(RAGError):
    code = "CONFIGURATION_ERROR"


class InvalidInputError(RAGError):
    code = "INVALID_INPUT"


class SourceError(RAGError):
    """An external evidence API failed. ``source`` is e.g. 'newsapi'."""

    code = "SOURCE_ERROR"

    def __init__(self, source: str, message: str = ""):
        self.source = source
        super().__init__(f"[{source}] {message}".strip())


class MissingAPIKeyError(SourceError):
    code = "SOURCE_NOT_CONFIGURED"

    def __init__(self, source: str, env_var: str):
        self.env_var = env_var
        super().__init__(source, f"API key not configured (set {env_var})")


class SourceAuthError(SourceError):
    code = "SOURCE_AUTH_ERROR"


class SourceTimeoutError(SourceError):
    code = "SOURCE_TIMEOUT"


class RateLimitError(SourceError):
    code = "SOURCE_RATE_LIMITED"

    def __init__(self, source: str, message: str = "rate limit reached", retry_after: Optional[float] = None):
        self.retry_after = retry_after
        super().__init__(source, message)


class SourceHTTPError(SourceError):
    code = "SOURCE_HTTP_ERROR"


class MalformedResponseError(SourceError):
    code = "SOURCE_MALFORMED_RESPONSE"


class EmbeddingError(RAGError):
    code = "EMBEDDING_ERROR"


class VectorStoreError(RAGError):
    code = "VECTOR_STORE_ERROR"


class RerankerError(RAGError):
    code = "RERANKER_ERROR"


class NLIError(RAGError):
    code = "NLI_ERROR"


class ClaimExtractionError(RAGError):
    code = "CLAIM_EXTRACTION_ERROR"
