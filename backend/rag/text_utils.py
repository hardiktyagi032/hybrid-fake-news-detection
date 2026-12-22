"""Small, dependency-free text helpers shared by several modules."""
from __future__ import annotations

import hashlib
import html
import re
from datetime import datetime, timezone
from typing import Any, List, Optional
from urllib.parse import parse_qsl, urlsplit

STOPWORDS = frozenset(
    """a an and are as at be been being but by for from had has have he her his i in into is it its
    of on or our s she that the their them they this to was were will with would you your we not no
    than then there these those which who whom what when where why how also can could should may
    might do does did over after before about up out so if""".split()
)

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN_RE = re.compile(r"[^\W_]+(?:[.,][^\W_]+)*", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_TRACKING_PARAMS = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref_src", "igshid")


def clean_text(value: Any) -> str:
    """Strip HTML, decode entities, drop control chars and collapse whitespace.

    Non-string input yields ``""`` (never raises).
    """
    if not isinstance(value, str):
        return ""
    value = _SCRIPT_STYLE_RE.sub(" ", value)
    value = _TAG_RE.sub(" ", value)
    value = html.unescape(value)
    value = _CTRL_RE.sub(" ", value)
    return _WS_RE.sub(" ", value).strip()


def tokenize(text: str) -> List[str]:
    """Lower-cased word/number tokens (``40,000`` and ``3.5`` stay single tokens)."""
    return _TOKEN_RE.findall((text or "").lower())


def content_tokens(text: str) -> List[str]:
    """Tokens without stopwords; falls back to all tokens if nothing remains."""
    toks = tokenize(text)
    kept = [t for t in toks if t not in STOPWORDS]
    return kept or toks


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence splitter (known limitation: abbreviations like 'Dr. Smith')."""
    text = _WS_RE.sub(" ", text or "").strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]


def is_valid_http_url(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc) and " " not in url.strip()


def url_key(url: str) -> Optional[str]:
    """Canonical key for duplicate detection (never shown to users).

    Lower-cases the host, drops ``www.``, scheme, fragment, tracking params and a trailing slash.
    The *original* URL is always what gets reported.
    """
    if not is_valid_http_url(url):
        return None
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = f":{parts.port}" if parts.port and parts.port not in (80, 443) else ""
    path = parts.path.rstrip("/")
    query = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                   if not k.lower().startswith(_TRACKING_PARAMS))
    qs = "&".join(f"{k}={v}" for k, v in query)
    return f"{host}{port}{path}" + (f"?{qs}" if qs else "")


def normalize_date(value: Any) -> Optional[str]:
    """Return an ISO-8601 string, or ``None`` if the value is missing/unparseable.

    Accepts ISO strings (with ``Z``), ``YYYY-MM-DD`` and GDELT ``YYYYMMDDTHHMMSSZ``.
    Date-only input stays date-only (no invented time component).
    """
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(v, fmt).replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            pass
    try:
        if len(v) == 10:
            return datetime.strptime(v, "%Y-%m-%d").date().isoformat()
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        return dt.isoformat()
    except ValueError:
        return None


def content_hash(text: str) -> str:
    """Hash of normalised tokens: identical wording => identical hash."""
    return hashlib.sha1(" ".join(tokenize(text)).encode("utf-8")).hexdigest()
