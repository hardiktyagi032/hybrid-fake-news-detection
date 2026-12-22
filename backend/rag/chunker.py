"""Split long text into overlapping, sentence-aligned passages."""
from __future__ import annotations

from typing import List

from .text_utils import split_sentences


def chunk_text(text: str, max_words: int = 150, overlap_sentences: int = 1) -> List[str]:
    """Greedy sentence packing up to ``max_words`` words per chunk.

    * Text that fits in one chunk is returned unchanged (as a single chunk).
    * A single sentence longer than ``max_words`` is split on word boundaries.
    * The last ``overlap_sentences`` sentences of a chunk are repeated at the start of
      the next one when they still fit, so context is not cut mid-thought.
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    units: List[str] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        if len(words) <= max_words:
            units.append(sentence)
        else:
            units.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
    chunks: List[str] = []
    cur: List[str] = []
    cur_words = 0
    for unit in units:
        w = len(unit.split())
        if cur and cur_words + w > max_words:
            chunks.append(" ".join(cur))
            carry = cur[-overlap_sentences:] if overlap_sentences else []
            while carry and sum(len(c.split()) for c in carry) + w > max_words:
                carry.pop(0)
            cur = list(carry)
            cur_words = sum(len(c.split()) for c in cur)
        cur.append(unit)
        cur_words += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks
