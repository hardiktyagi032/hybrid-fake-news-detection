"""Clients for NewsAPI, GDELT DOC 2.0 and the Google Fact Check Tools API.

Each client:
  * reads configuration from :class:`RAGSettings`;
  * returns normalised :class:`SourceRecord` objects (never invents fields);
  * retries timeouts / connection errors / HTTP 5xx / short rate limits with bounded backoff;
  * raises typed :class:`SourceError` subclasses (messages never contain URLs or keys);
  * can be tested with any object exposing ``get(url, params=..., headers=..., timeout=...)``.

IMPORTANT: none of these APIs is guaranteed to return an article body. NewsAPI gives a
description and a ~200-char excerpt, GDELT's article list gives metadata and a headline
only, and Fact Check returns claim/rating metadata. ``SourceRecord.text_kind`` records
what we really have. Field mappings follow the providers' public documentation and have
been exercised only against synthetic fixtures here, not live endpoints.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from .config import RAGSettings
from .exceptions import (MalformedResponseError, MissingAPIKeyError, RateLimitError, SourceAuthError,
                         SourceError, SourceHTTPError, SourceTimeoutError)
from .schemas import SearchQuery, SourceFetch, SourceRecord
from .text_utils import clean_text, normalize_date

logger = logging.getLogger(__name__)
_TRUNC_MARK = re.compile(r"\s*\[\+\d+\s*chars?\]\s*$", re.I)


class BaseSourceClient:
    name = "base"
    source_type = "newsapi"
    key_env_var: Optional[str] = None

    def __init__(self, settings: RAGSettings, session: Any = None, sleep: Callable[[float], None] = time.sleep):
        self.settings = settings
        self.session = session if session is not None else requests.Session()
        self._sleep = sleep

    # -- configuration -----------------------------------------------------
    @property
    def api_key(self) -> Optional[str]:
        return None

    def is_enabled(self) -> bool:
        return True

    def is_configured(self) -> bool:
        return self.key_env_var is None or bool(self.api_key)

    # -- to be provided by subclasses ---------------------------------------
    def _build_request(self, query: SearchQuery) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
        raise NotImplementedError

    def parse(self, payload: Any) -> SourceFetch:
        raise NotImplementedError

    # -- public API ----------------------------------------------------------
    def search(self, query: SearchQuery) -> SourceFetch:
        if self.key_env_var and not self.api_key:
            raise MissingAPIKeyError(self.name, self.key_env_var)
        url, params, headers = self._build_request(query)
        payload = self._request_json(url, params, headers)
        return self.parse(payload)

    # -- HTTP with bounded retries ----------------------------------------------
    def _request_json(self, url: str, params: Dict[str, Any], headers: Dict[str, str]) -> Any:
        s = self.settings
        attempts = s.max_retries + 1
        last: Optional[SourceError] = None
        for attempt in range(attempts):
            wait = s.backoff_base_s * (2 ** attempt)
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=s.request_timeout_s)
            except requests.Timeout:
                last = SourceTimeoutError(self.name, f"request timed out after {s.request_timeout_s}s")
            except requests.RequestException:
                last = SourceHTTPError(self.name, "connection error")
            else:
                status = resp.status_code
                if status == 429:
                    retry_after = self._retry_after(resp)
                    if retry_after is not None and retry_after > s.max_retry_after_s:
                        raise RateLimitError(self.name, "rate limited (Retry-After too long to wait)", retry_after)
                    last = RateLimitError(self.name, "rate limited", retry_after)
                    wait = retry_after if retry_after is not None else wait
                elif status in (401, 403):
                    raise SourceAuthError(self.name, f"authentication/permission error (HTTP {status})")
                elif status >= 500:
                    last = SourceHTTPError(self.name, f"server error (HTTP {status})")
                elif status >= 400:
                    raise SourceHTTPError(self.name, f"request rejected (HTTP {status})")
                else:
                    return self._decode(resp)
            if attempt < attempts - 1:
                logger.info("source=%s attempt=%d failed (%s); retrying", self.name, attempt + 1, type(last).__name__)
                self._sleep(wait)
        assert last is not None
        raise last

    @staticmethod
    def _retry_after(resp: Any) -> Optional[float]:
        try:
            return float((getattr(resp, "headers", None) or {}).get("Retry-After"))
        except (TypeError, ValueError):
            return None

    def _decode(self, resp: Any) -> Any:
        try:
            return resp.json()
        except ValueError:
            raise MalformedResponseError(self.name, "response body is not valid JSON") from None


# ------------------------------------------------------------------------- NewsAPI
class NewsAPIClient(BaseSourceClient):
    name = "newsapi"
    source_type = "newsapi"
    key_env_var = "NEWSAPI_KEY"

    @property
    def api_key(self):
        return self.settings.newsapi_key

    def is_enabled(self):
        return self.settings.enable_newsapi

    def _build_request(self, query):
        params = {"q": query.general, "language": self.settings.source_language, "sortBy": "relevancy",
                  "pageSize": min(self.settings.source_max_results, 100)}
        return self.settings.newsapi_url, params, {"X-Api-Key": self.api_key}

    def parse(self, payload: Any) -> SourceFetch:
        if not isinstance(payload, dict):
            raise MalformedResponseError(self.name, "unexpected top-level JSON type")
        if payload.get("status") == "error":
            code = str(payload.get("code", ""))
            if code == "rateLimited":
                raise RateLimitError(self.name)
            if code.startswith("apiKey"):
                raise SourceAuthError(self.name, f"API error code {code}")
            raise SourceHTTPError(self.name, f"API error code {code or 'unknown'}")
        articles = payload.get("articles")
        if articles is None and payload.get("status") == "ok":
            articles = []
        if not isinstance(articles, list):
            raise MalformedResponseError(self.name, "'articles' missing or not a list")
        records, skipped = [], 0
        for item in articles:
            rec = self._record(item)
            if rec is None:
                skipped += 1
            else:
                records.append(rec)
        return SourceFetch(source=self.name, records=records, skipped=skipped)

    def _record(self, item: Any) -> Optional[SourceRecord]:
        if not isinstance(item, dict):
            return None
        title = clean_text(item.get("title")) or None
        if title == "[Removed]":
            return None
        desc = clean_text(item.get("description"))
        raw_content = item.get("content") if isinstance(item.get("content"), str) else ""
        truncated = bool(_TRUNC_MARK.search(raw_content))
        content = clean_text(_TRUNC_MARK.sub("", raw_content))
        # 'content' usually repeats the description; keep both only when they differ.
        if desc and content and (content.startswith(desc[:60]) or desc.startswith(content[:60])):
            text = content if len(content) > len(desc) else desc
        else:
            text = " ".join(p for p in (desc, content) if p)
        source = item.get("source") if isinstance(item.get("source"), dict) else {}
        return SourceRecord(
            source_type="newsapi", title=title, text=text, text_kind="snippet", truncated=truncated,
            url=item.get("url") if isinstance(item.get("url"), str) else None,
            publisher=clean_text(source.get("name")) or None,
            published_at=normalize_date(item.get("publishedAt")),
            extra={k: v for k, v in (("author", clean_text(item.get("author")) or None),) if v},
        )


# --------------------------------------------------------------------------- GDELT
class GDELTClient(BaseSourceClient):
    name = "gdelt"
    source_type = "gdelt"
    key_env_var = None  # public API, no key

    def is_enabled(self):
        return self.settings.enable_gdelt

    def _build_request(self, query):
        q = query.gdelt
        if self.settings.gdelt_source_lang:
            q = f"{q} sourcelang:{self.settings.gdelt_source_lang}".strip()
        params = {"query": q, "mode": "artlist", "format": "json", "sort": "hybridrel",
                  "maxrecords": min(self.settings.source_max_results, 250), "timespan": self.settings.gdelt_timespan}
        return self.settings.gdelt_url, params, {}

    def search(self, query: SearchQuery) -> SourceFetch:
        if not query.gdelt:
            return SourceFetch(source=self.name)  # nothing usable to search for
        return super().search(query)

    def _decode(self, resp):
        # GDELT sends an empty body for no matches and plain text for query errors.
        if not (getattr(resp, "text", None) or "").strip():
            return {}
        return super()._decode(resp)

    def parse(self, payload: Any) -> SourceFetch:
        if not isinstance(payload, dict):
            raise MalformedResponseError(self.name, "unexpected top-level JSON type")
        if "articles" not in payload:
            if not payload:
                return SourceFetch(source=self.name)
            raise MalformedResponseError(self.name, "'articles' key missing")
        articles = payload["articles"]
        if not isinstance(articles, list):
            raise MalformedResponseError(self.name, "'articles' is not a list")
        records, skipped = [], 0
        for item in articles:
            if not isinstance(item, dict) or not isinstance(item.get("url"), str):
                skipped += 1
                continue
            title = clean_text(item.get("title")) or None
            records.append(SourceRecord(
                source_type="gdelt", title=title, text=title or "", text_kind="title_only", url=item["url"],
                publisher=clean_text(item.get("domain")) or None,
                published_at=normalize_date(item.get("seendate")),
                language=clean_text(item.get("language")) or None,
                extra={k: v for k, v in (("source_country", clean_text(item.get("sourcecountry")) or None),) if v},
            ))
        return SourceFetch(source=self.name, records=records, skipped=skipped)


# --------------------------------------------------------------- Google Fact Check
class FactCheckClient(BaseSourceClient):
    name = "factcheck"
    source_type = "factcheck"
    key_env_var = "GOOGLE_FACTCHECK_API_KEY"

    @property
    def api_key(self):
        return self.settings.google_factcheck_key

    def is_enabled(self):
        return self.settings.enable_factcheck

    def _build_request(self, query):
        params = {"query": query.factcheck, "pageSize": min(self.settings.source_max_results, 100),
                  "languageCode": self.settings.source_language, "key": self.api_key}
        return self.settings.factcheck_url, params, {}

    def parse(self, payload: Any) -> SourceFetch:
        if not isinstance(payload, dict):
            raise MalformedResponseError(self.name, "unexpected top-level JSON type")
        if "error" in payload:
            raise SourceHTTPError(self.name, "API returned an error object")
        claims = payload.get("claims", [])  # field is absent when there are no matches
        if not isinstance(claims, list):
            raise MalformedResponseError(self.name, "'claims' is not a list")
        records, skipped = [], 0
        for claim in claims:
            reviews = claim.get("claimReview") if isinstance(claim, dict) else None
            if not isinstance(reviews, list) or not reviews:
                skipped += 1
                continue
            claim_text = clean_text(claim.get("text"))
            claimant = clean_text(claim.get("claimant")) or None
            for rv in reviews:
                if not isinstance(rv, dict) or not isinstance(rv.get("url"), str):
                    skipped += 1
                    continue
                pub = rv.get("publisher") if isinstance(rv.get("publisher"), dict) else {}
                publisher = clean_text(pub.get("name")) or clean_text(pub.get("site")) or None
                rating = clean_text(rv.get("textualRating")) or None
                parts = []
                if claim_text:
                    parts.append(f"Reviewed claim: {claim_text}.")
                if claimant:
                    parts.append(f"Claimant: {claimant}.")
                if rating:
                    parts.append(f"Rating by {publisher or 'reviewer'}: {rating}.")
                records.append(SourceRecord(
                    source_type="factcheck", title=clean_text(rv.get("title")) or None, text=" ".join(parts),
                    text_kind="factcheck_summary", url=rv["url"], publisher=publisher,
                    published_at=normalize_date(rv.get("reviewDate")), language=clean_text(rv.get("languageCode")) or None,
                    extra={k: v for k, v in (("textual_rating", rating), ("claimant", claimant),
                                            ("reviewed_claim", claim_text or None),
                                            ("claim_date", normalize_date(claim.get("claimDate")))) if v},
                ))
        return SourceFetch(source=self.name, records=records, skipped=skipped)


def build_clients(settings: RAGSettings, session: Any = None) -> List[BaseSourceClient]:
    """The three clients that are switched on in ``settings`` (key presence is checked at call time)."""
    clients = [NewsAPIClient(settings, session), GDELTClient(settings, session), FactCheckClient(settings, session)]
    return [c for c in clients if c.is_enabled()]
