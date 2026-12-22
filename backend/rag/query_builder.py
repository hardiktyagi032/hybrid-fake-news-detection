"""Build focused search queries from a claim.

Strategy: keep numbers, capitalised words (names/places) and other content words,
drop stopwords, and cap the keyword count. NewsAPI/GDELT queries join keywords with OR
for recall (precision is restored later by BM25 + dense + RRF + reranker). The Fact
Check API receives the claim text itself. Live behaviour of these query shapes against
the real APIs has NOT been verified in this repository's test environment.
"""
from __future__ import annotations

import re
from typing import List

from .schemas import SearchQuery
from .text_utils import STOPWORDS, clean_text, tokenize

_CAPITALISED = re.compile(r"\b[A-Z][\w'-]+")
_BAD_QUERY_CHARS = re.compile(r"[()\"“”:]")


def extract_keywords(claim_text: str, max_keywords: int = 6) -> List[str]:
    """Return up to ``max_keywords`` lower-case keywords, important ones first, de-duplicated."""
    text = clean_text(claim_text)
    toks = tokenize(text)
    content = [t for t in toks if t not in STOPWORDS and (len(t) > 2 or t.isdigit())]
    caps = {w.lower() for w in _CAPITALISED.findall(text)}
    priority = [t for t in content if t.isdigit() or any(c.isdigit() for c in t) or t in caps]
    rest = [t for t in content if t not in priority]
    out: List[str] = []
    for t in priority + rest:
        if t not in out:
            out.append(t)
        if len(out) >= max_keywords:
            break
    return out


def build_query(claim_id: str, claim_text: str, max_keywords: int = 6) -> SearchQuery:
    claim_text = clean_text(claim_text)
    kws = extract_keywords(claim_text, max_keywords)
    safe = [_BAD_QUERY_CHARS.sub("", k) for k in kws if _BAD_QUERY_CHARS.sub("", k)]
    general = " OR ".join(safe) if safe else _BAD_QUERY_CHARS.sub(" ", claim_text)[:200]
    # GDELT rejects very short keywords; OR groups need parentheses.
    g_kws = [k for k in safe if len(k) >= 3]
    gdelt = f"({' OR '.join(g_kws)})" if len(g_kws) > 1 else (g_kws[0] if g_kws else "")
    return SearchQuery(
        claim_id=claim_id,
        claim_text=claim_text,
        keywords=kws,
        general=general,
        gdelt=gdelt,
        factcheck=claim_text[:250],
    )
