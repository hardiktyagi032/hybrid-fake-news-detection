"""Normalise, validate, de-duplicate and chunk source records into passages.

De-duplication keeps provenance:
  * Same canonical URL (tracking params/``www``/fragment ignored) -> ONE record; the
    richest text wins, missing metadata is filled from the duplicate (same article), and the
    duplicate is listed in ``also_reported_by`` with relationship ``same_url``.
  * Identical passage wording under a DIFFERENT URL (syndicated copy) -> ONE passage; the
    other URLs are listed with relationship ``same_text``. They are never counted as
    independent confirmation.
Records without a valid http(s) URL or without any text are dropped and counted, because
evidence that cannot be traced to a source must not be used.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from .chunker import chunk_text
from .config import RAGSettings
from .schemas import Passage, Provenance, SourceRecord
from .text_utils import clean_text, content_hash, normalize_date, tokenize, url_key

MIN_TOKENS_FOR_TEXT_DEDUP = 5  # very short strings (e.g. generic headlines) are not collapsed


class ProcessingReport(BaseModel):
    input_records: int = 0
    dropped_invalid: int = 0
    drop_reasons: Dict[str, int] = Field(default_factory=dict)
    same_url_merged: int = 0
    same_text_linked: int = 0
    passages: int = 0


class ProcessedCorpus(BaseModel):
    passages: List[Passage] = Field(default_factory=list)
    report: ProcessingReport = Field(default_factory=ProcessingReport)


def _record_id(key: str) -> str:
    return "rec-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def normalize_record(rec: SourceRecord) -> tuple[Optional[SourceRecord], Optional[str]]:
    """Clean one record. Returns ``(record, None)`` or ``(None, drop_reason)``."""
    key = url_key(rec.url or "")
    if key is None:
        return None, "invalid_or_missing_url"
    title = clean_text(rec.title) or None
    text = clean_text(rec.text)
    if not text and not title:
        return None, "empty_text"
    kind = rec.text_kind
    if not text:
        text, kind = title, "title_only"
    return rec.model_copy(update={
        "record_id": _record_id(key), "title": title, "text": text, "text_kind": kind,
        "url": rec.url.strip(), "publisher": clean_text(rec.publisher) or None,
        "published_at": normalize_date(rec.published_at) if rec.published_at else None,
    }), None


def _prov(rec: SourceRecord, relationship: str) -> Provenance:
    return Provenance(relationship=relationship, record_id=rec.record_id, url=rec.url, publisher=rec.publisher,
                      source_type=rec.source_type, title=rec.title)


def process_records(records: Sequence[SourceRecord], settings: Optional[RAGSettings] = None) -> ProcessedCorpus:
    settings = settings or RAGSettings()
    report = ProcessingReport(input_records=len(records))
    drops: Counter = Counter()

    # 1) clean + validate + merge same-URL duplicates (first-seen order is preserved)
    merged: Dict[str, SourceRecord] = {}
    dup_links: Dict[str, List[Provenance]] = {}
    for raw in records:
        rec, reason = normalize_record(raw)
        if rec is None:
            drops[reason] += 1
            continue
        if rec.record_id in merged:
            keep = merged[rec.record_id]
            report.same_url_merged += 1
            better = rec if len(rec.text) > len(keep.text) else keep
            other = keep if better is rec else rec
            filled = better.model_copy(update={
                "title": better.title or other.title, "publisher": better.publisher or other.publisher,
                "published_at": better.published_at or other.published_at,
                "extra": {**other.extra, **better.extra}})
            merged[rec.record_id] = filled
            dup_links.setdefault(rec.record_id, []).append(_prov(other, "same_url"))
        else:
            merged[rec.record_id] = rec
    report.dropped_invalid = sum(drops.values())
    report.drop_reasons = dict(drops)

    # 2) chunk into passages + link syndicated (identical-text) passages
    passages: List[Passage] = []
    by_hash: Dict[str, Passage] = {}
    for rid, rec in merged.items():
        chunks = chunk_text(rec.text, settings.chunk_max_words, settings.chunk_overlap_sentences) or [rec.text]
        for i, chunk in enumerate(chunks):
            p = Passage(
                passage_id=f"{rid}#p{i}", record_id=rid, title=rec.title, text=chunk, url=rec.url,
                publisher=rec.publisher, published_at=rec.published_at, source_type=rec.source_type,
                text_kind=rec.text_kind, truncated=rec.truncated, chunk_index=i, chunk_count=len(chunks),
                also_reported_by=list(dup_links.get(rid, [])) if i == 0 else [], extra=dict(rec.extra))
            if len(tokenize(chunk)) >= MIN_TOKENS_FOR_TEXT_DEDUP:
                h = content_hash(chunk)
                if h in by_hash:
                    by_hash[h].also_reported_by.append(_prov(rec, "same_text"))
                    report.same_text_linked += 1
                    continue
                by_hash[h] = p
            passages.append(p)
    report.passages = len(passages)
    return ProcessedCorpus(passages=passages, report=report)
