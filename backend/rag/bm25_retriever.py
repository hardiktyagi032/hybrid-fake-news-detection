"""BM25 keyword retrieval (rank-bm25 / Okapi BM25).

Two entry points:
  * :class:`BM25Retriever` - works on :class:`Passage` objects and returns :class:`Candidate`s.
  * :func:`bm25_search` - convenience wrapper for the original prototype use case:
    a claim plus a list of plain document dicts -> ranked ``{url, score, ...}`` dicts.

Notes: rank-bm25 crashes on an empty corpus, so that case is handled here, and its IDF is replaced
by an always-positive variant (see ``_PositiveIDFBM25``). Only passages
sharing at least one query term are returned (a zero/negative Okapi score on a tiny corpus
is not evidence of irrelevance, and a passage with no overlap is never a lexical match).
Ties are broken by passage id so results are deterministic.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence

from rank_bm25 import BM25Okapi

from .schemas import Candidate, Passage
from .text_utils import content_tokens


class _PositiveIDFBM25(BM25Okapi):
    """Okapi BM25 with the Lucene/Elasticsearch IDF, ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    rank-bm25's default IDF is zero when a term occurs in exactly half of the documents and negative
    when it occurs in more. With the small per-claim corpora used here that collapses scores to ~0
    and ranking degenerates into tie-breaking. This IDF is always positive; everything else
    (k1, b, length normalisation) is unchanged.
    """

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


class BM25Retriever:
    def __init__(self, passages: Sequence[Passage]):
        self.passages = list(passages)
        self._tokens = [content_tokens(p.retrieval_text()) for p in self.passages]
        self._index = _PositiveIDFBM25(self._tokens) if self.passages else None

    def retrieve(self, query: str, top_k: int = 20) -> List[Candidate]:
        if self._index is None or top_k < 1:
            return []
        q = content_tokens(query)
        if not q:
            return []
        scores = self._index.get_scores(q)
        qset = set(q)
        hits = [(float(scores[i]), self.passages[i].passage_id) for i in range(len(self.passages))
                if qset & set(self._tokens[i])]
        hits.sort(key=lambda t: (-t[0], t[1]))
        return [Candidate(passage_id=pid, method="bm25", rank=r, score=s)
                for r, (s, pid) in enumerate(hits[:top_k], start=1)]


def bm25_search(claim: str, documents: Sequence[Mapping[str, Any]], top_k: int = 5,
                text_field: str = "text", url_field: str = "url") -> List[Dict[str, Any]]:
    """Rank plain dict documents against ``claim``; returns copies with ``score`` and ``rank`` added."""
    passages = []
    for i, doc in enumerate(documents):
        text = str(doc.get(text_field) or "")
        passages.append(Passage(passage_id=f"doc-{i}", record_id=f"doc-{i}", text=text or " ",
                                title=doc.get("title"), url=str(doc.get(url_field) or f"doc://{i}"),
                                source_type="curated"))
    out = []
    for cand in BM25Retriever(passages).retrieve(claim, top_k):
        idx = int(cand.passage_id.split("-")[1])
        out.append({**dict(documents[idx]), "score": cand.score, "rank": cand.rank})
    return out
