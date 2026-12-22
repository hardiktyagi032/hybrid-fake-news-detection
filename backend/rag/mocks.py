"""MOCKS FOR OFFLINE TESTS AND THE DEMO ONLY. None of these is a production component.

* ``ConceptEmbedder``      - deterministic hashed bag-of-words embedder with a tiny synonym table.
                             It stands in for BGE-M3; it has NO real semantic knowledge.
* ``LexicalOverlapScorer`` - stands in for the BGE reranker (token-overlap score).
* ``MockNLIVerifier``      - rule-based stand-in for the DeBERTa NLI module (NOT a model).
* ``StaticClaimExtractor`` - returns a fixed list of claims.
* ``FakeResponse`` / ``FixtureSession`` / ``ScriptedSession`` - fake HTTP layer; ``FixtureSession``
  serves SYNTHETIC fixture JSON (fictional events and example.* URLs), never live data.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .embedding_service import l2_normalize
from .schemas import NLIOutput, NLIPair
from .text_utils import STOPWORDS, tokenize

DEFAULT_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "approve": ("approve", "approved", "approves", "approval", "passed", "passes", "backed", "endorsed"),
    "budget": ("budget", "funding", "funds", "allocation"),
    "tram": ("tram", "streetcar", "trams"),
    "reopen": ("reopen", "reopened", "reopens", "reopening"),
    "closed": ("closed", "shut", "closure"),
    "bridge": ("bridge", "crossing"),
}


class ConceptEmbedder:
    model_id = "mock-concept-embedder"

    def __init__(self, dim: int = 256, synonyms: Optional[Dict[str, Iterable[str]]] = None):
        self._dim = dim
        table = synonyms or DEFAULT_SYNONYMS
        self._canon = {w: c for c, ws in table.items() for w in ws}
        self.query_calls = 0
        self.passage_calls = 0

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for tok in tokenize(text):
            if tok in STOPWORDS:
                continue
            tok = self._canon.get(tok, tok)
            h = int(hashlib.sha1(tok.encode()).hexdigest(), 16)
            v[h % self._dim] += 1.0
        return v

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.query_calls += 1
        return l2_normalize(np.stack([self._vec(t) for t in texts])) if len(texts) else np.zeros((0, self._dim), np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        self.passage_calls += 1
        return l2_normalize(np.stack([self._vec(t) for t in texts])) if len(texts) else np.zeros((0, self._dim), np.float32)


class LexicalOverlapScorer:
    """Mock reranker: fraction of claim content tokens present in the passage."""

    def score(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        out = []
        for claim, passage in pairs:
            c = {t for t in tokenize(claim) if t not in STOPWORDS}
            p = set(tokenize(passage))
            out.append(len(c & p) / len(c) if c else 0.0)
        return out


_NEG = ("not", "denied", "false", "never", "hoax", "debunked", "incorrect", "misleading", "rejected", "delayed", "no longer")


class MockNLIVerifier:
    """Rule-based stand-in. Overlap < 0.4 -> Unknown; negation cue in evidence -> Contradicted; else Supported."""

    name = "MOCK-NLI-rules (not a model)"

    def verify(self, pairs: Sequence[NLIPair]) -> List[NLIOutput]:
        out = []
        for p in pairs:
            claim = {t for t in tokenize(p.claim_text) if t not in STOPWORDS}
            ev_tokens = tokenize(p.evidence_text)
            overlap = len(claim & set(ev_tokens)) / len(claim) if claim else 0.0
            text = " ".join(ev_tokens)
            if overlap < 0.4:
                label = "Unknown"
            elif any(f" {n} " in f" {text} " for n in _NEG):
                label = "Contradicted"
            else:
                label = "Supported"
            out.append(NLIOutput(claim_id=p.claim_id, evidence_id=p.evidence_id, label=label,
                                 scores={"overlap": round(overlap, 3)}))
        return out


class StaticClaimExtractor:
    name = "static-mock-claims"

    def __init__(self, claims: Sequence[str]):
        self.claims = list(claims)

    def extract(self, text: str, max_claims: int) -> List[str]:
        return self.claims[:max_claims]


# ------------------------------------------------------------------- fake HTTP
class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: Optional[str] = None,
                 headers: Optional[Dict[str, str]] = None):
        self.status_code, self.headers, self._payload = status_code, headers or {}, payload
        self.text = text if text is not None else (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            return json.loads(self.text)  # raises ValueError for non-JSON text
        return self._payload


class ScriptedSession:
    """Returns/raises queued items in order; records every call (url, params, headers, timeout)."""

    def __init__(self, script: Sequence[Any]):
        self.script, self.calls = list(script), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, BaseException):
            raise item
        return item


class FixtureSession:
    """Serves synthetic fixture payloads per API, keeping only items that share a query keyword
    (a crude stand-in for server-side search). ``failures`` maps source name -> exception/response."""

    _ITEM_KEY = {"newsapi": "articles", "gdelt": "articles", "factcheck": "claims"}

    def __init__(self, payloads: Dict[str, Any], failures: Optional[Dict[str, Any]] = None):
        self.payloads, self.failures, self.calls = payloads, failures or {}, []

    @staticmethod
    def _source(url: str) -> str:
        return "newsapi" if "newsapi" in url else "gdelt" if "gdelt" in url else "factcheck"

    def get(self, url, params=None, headers=None, timeout=None):
        src = self._source(url)
        self.calls.append({"source": src, "params": dict(params or {})})
        if src in self.failures:
            f = self.failures[src]
            if isinstance(f, BaseException):
                raise f
            return f
        params = params or {}
        query = params.get("q") or params.get("query") or ""
        terms = {t for t in tokenize(query) if t not in STOPWORDS and t not in ("or", "and", "sourcelang", "english")}
        payload = json.loads(json.dumps(self.payloads[src]))
        key = self._ITEM_KEY[src]
        if isinstance(payload.get(key), list):
            payload[key] = [i for i in payload[key] if terms & set(tokenize(json.dumps(i)))]
            if src == "newsapi":
                payload["totalResults"] = len(payload[key])
        return FakeResponse(200, payload)
