"""Claim extraction (used ONLY when the request has article ``text`` but no ``claims``).

The handoff guide says to use an upstream LLM claim-extraction service if one exists.
This module therefore defines a small :class:`ClaimExtractor` protocol so that service
can be plugged in, and ships one deterministic **heuristic baseline**. The baseline is
not an LLM and not a production-quality extractor: it selects existing sentences
verbatim (it never rewrites or invents claims) using simple cues.
"""
from __future__ import annotations

import re
from typing import List, Protocol, runtime_checkable

from .text_utils import clean_text, split_sentences

_ATTRIBUTION = re.compile(
    r"\b(said|says|announced|reported|confirmed|approved|voted|found|discovered|killed|died|"
    r"signed|banned|launched|won|lost|rose|fell|increased|decreased|claimed|according|"
    r"will|has|have|had|was|were|is|are)\b", re.I)
_OPINION = re.compile(r"\b(i think|i believe|in my opinion|should|must|best|worst|amazing|terrible)\b", re.I)
_CAPS = re.compile(r"(?<!^)\b[A-Z][a-z]+")


@runtime_checkable
class ClaimExtractor(Protocol):
    def extract(self, text: str, max_claims: int) -> List[str]:
        """Return up to ``max_claims`` verifiable claim strings taken from ``text``."""


class HeuristicClaimExtractor:
    """Deterministic sentence scorer (baseline; see module docstring)."""

    name = "heuristic-sentence-scorer"

    def __init__(self, min_words: int = 6, max_words: int = 60):
        self.min_words = min_words
        self.max_words = max_words

    def _score(self, sentence: str) -> int:
        words = sentence.split()
        if sentence.endswith("?") or not (self.min_words <= len(words) <= self.max_words):
            return -1
        score = 0
        score += 2 if re.search(r"\d", sentence) else 0
        score += min(len(_CAPS.findall(sentence)), 2)
        score += 1 if _ATTRIBUTION.search(sentence) else 0
        score -= 2 if _OPINION.search(sentence) else 0
        return score

    def extract(self, text: str, max_claims: int) -> List[str]:
        sentences = split_sentences(clean_text(text))
        scored = [(self._score(s), i, s) for i, s in enumerate(sentences)]
        eligible = [t for t in scored if t[0] >= 2]
        top = sorted(eligible, key=lambda t: (-t[0], t[1]))[:max_claims]
        return [s for _, _, s in sorted(top, key=lambda t: t[1])]  # keep article order
