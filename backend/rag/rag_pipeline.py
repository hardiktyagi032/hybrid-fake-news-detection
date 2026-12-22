"""Orchestrates the RAG stages in the order fixed by the handoff guide:

  1 external APIs (NewsAPI | GDELT | Google Fact Check, parallel)
  2 normalise / validate / de-duplicate / chunk
  3A BM25   3B BGE-M3 + FAISS
  4 RRF
  5 BGE reranker
  6 NLI (separate module, via :class:`NLIAdapter`)
  7 structured output

Failure policy: one failing source never aborts the request; it becomes a warning. A failing
dense stage degrades to BM25-only; a failing reranker degrades to RRF order (reranker fields
are null); a failing NLI stage leaves ``nli`` null. Nothing is ever fabricated to fill a gap.
Request/article text is never logged; only ids, counts and timings are.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pydantic import ValidationError

from .bm25_retriever import BM25Retriever
from .claim_extractor import ClaimExtractor, HeuristicClaimExtractor
from .config import RAGSettings
from .dense_retriever import DenseRetriever, build_store
from .document_processor import process_records
from .embedding_service import BGEM3Embedder, Embedder
from .evidence_builder import build_evidence
from .exceptions import (ClaimExtractionError, EmbeddingError, InvalidInputError, NLIError, RAGError,
                         RerankerError, SourceError, VectorStoreError)
from .fusion import reciprocal_rank_fusion
from .nli_adapter import NLIAdapter, NLIVerifier
from .query_builder import build_query
from .reranker import BGEReranker, PairScorer, Reranker
from .schemas import (ClaimResult, ClaimTrace, NLIPair, Passage, PipelineWarning, RAGRequest, RAGResponse,
                      RAGTrace, RerankedCandidate, SourceFetch)
from .source_clients import BaseSourceClient, build_clients
from .text_utils import url_key
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, settings: RAGSettings, clients: Sequence[BaseSourceClient], embedder: Embedder,
                 scorer: PairScorer, nli_verifier: Optional[NLIVerifier] = None,
                 claim_extractor: Optional[ClaimExtractor] = None, curated_store: Optional[VectorStore] = None):
        if curated_store is not None and curated_store.model_id and curated_store.model_id != embedder.model_id:
            raise VectorStoreError(
                f"curated index model '{curated_store.model_id}' != embedder model '{embedder.model_id}'")
        self.settings, self.clients, self.embedder = settings, list(clients), embedder
        self.reranker = Reranker(scorer, settings.rerank_candidates, settings.final_top_k)
        self.nli = NLIAdapter(nli_verifier) if nli_verifier is not None else None
        self.claim_extractor = claim_extractor if claim_extractor is not None else HeuristicClaimExtractor()
        self.curated_store = curated_store

    # ------------------------------------------------------------------ public
    def run(self, request: Union[RAGRequest, Mapping[str, Any]]) -> RAGResponse:
        return self.run_with_trace(request)[0]

    def run_with_trace(self, request: Union[RAGRequest, Mapping[str, Any]]) -> Tuple[RAGResponse, RAGTrace]:
        t_start = time.perf_counter()
        timings: Dict[str, float] = defaultdict(float)
        req = self._validate(request)
        warnings: List[PipelineWarning] = []
        claims = self._resolve_claims(req, warnings)
        article_key = url_key(req.article_url) if req.article_url else None
        if req.article_url and article_key is None:
            warnings.append(PipelineWarning(code="INVALID_ARTICLE_URL", message="article_url is not a valid http(s) URL; ignored"))

        queries = {cid: build_query(cid, text) for cid, text in claims}
        active, fetched = self._fetch_all(queries, warnings, timings)

        results: List[ClaimResult] = []
        traces: List[ClaimTrace] = []
        for cid, text in claims:
            res, trace = self._process_claim(cid, text, queries[cid], active, fetched.get(cid, {}),
                                             req.max_evidence_per_claim, article_key, timings)
            results.append(res)
            traces.append(trace)

        all_warnings = warnings + [w for r in results for w in r.warnings]
        timings["total"] = (time.perf_counter() - t_start) * 1000
        logger.info("request=%s claims=%d evidence=%d warnings=%d total_ms=%.0f", req.request_id, len(results),
                    sum(len(r.evidence) for r in results), len(all_warnings), timings["total"])
        return (RAGResponse(request_id=req.request_id, article_url=req.article_url, claims=results,
                            warnings=all_warnings, timings_ms={k: round(v, 2) for k, v in timings.items()}),
                RAGTrace(claims=traces))

    # ---------------------------------------------------------------- stage helpers
    @staticmethod
    @contextmanager
    def _timed(timings: Dict[str, float], stage: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            timings[stage] += (time.perf_counter() - t) * 1000

    def _validate(self, request) -> RAGRequest:
        try:
            req = request if isinstance(request, RAGRequest) else RAGRequest.model_validate(request)
        except ValidationError as exc:  # report field + reason only (never echo user text)
            detail = "; ".join(f"{'.'.join(str(x) for x in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors())
            raise InvalidInputError(f"invalid request: {detail}") from None
        if req.text and len(req.text) > self.settings.max_text_chars:
            raise InvalidInputError(f"text exceeds {self.settings.max_text_chars} characters")
        return req

    def _resolve_claims(self, req: RAGRequest, warnings: List[PipelineWarning]) -> List[Tuple[str, str]]:
        supplied = [c.strip() for c in (req.claims or []) if c and c.strip()]
        if req.claims and len(supplied) < len(req.claims):
            warnings.append(PipelineWarning(code="EMPTY_CLAIMS_IGNORED", message="blank claims were ignored"))
        texts = supplied
        if not texts:
            try:
                texts = self.claim_extractor.extract(req.text or "", self.settings.max_claims)
            except (ClaimExtractionError, Exception) as exc:
                warnings.append(PipelineWarning(code="CLAIM_EXTRACTION_FAILED",
                                                message=f"claim extraction failed: {type(exc).__name__}"))
                return []
            name = getattr(self.claim_extractor, "name", type(self.claim_extractor).__name__)
            warnings.append(PipelineWarning(code="CLAIMS_EXTRACTED", message=f"claims were extracted from text by '{name}'"))
            if not texts:
                warnings.append(PipelineWarning(code="NO_CLAIMS_FOUND", message="no verifiable claims found in the text"))
                return []
        seen, unique = set(), []
        for t in texts:
            t = " ".join(t.split())
            if len(t) > self.settings.claim_max_chars:
                t = t[: self.settings.claim_max_chars].rstrip()
                warnings.append(PipelineWarning(code="CLAIM_TRUNCATED", message=f"a claim was cut to {self.settings.claim_max_chars} characters"))
            if t.lower() not in seen:
                seen.add(t.lower())
                unique.append(t)
        if len(unique) > self.settings.max_claims:
            warnings.append(PipelineWarning(code="CLAIMS_CAPPED", message=f"only the first {self.settings.max_claims} claims were processed"))
            unique = unique[: self.settings.max_claims]
        return [(f"claim-{i:03d}", t) for i, t in enumerate(unique, start=1)]

    def _fetch_all(self, queries, warnings, timings):
        active = []
        for c in self.clients:
            if c.is_configured():
                active.append(c)
            else:
                warnings.append(PipelineWarning(code="SOURCE_NOT_CONFIGURED", source=c.name,
                                                message=f"{c.name} skipped: API key not configured ({c.key_env_var})"))
        tasks = [(cid, c) for cid in queries for c in active]
        fetched: Dict[str, Dict[str, Union[SourceFetch, SourceError, Exception]]] = defaultdict(dict)

        def work(task):
            cid, client = task
            t = time.perf_counter()
            try:
                out = client.search(queries[cid])
            except Exception as exc:  # noqa: BLE001 - one source must never crash the request
                out = exc
            return cid, client.name, out, (time.perf_counter() - t) * 1000

        with self._timed(timings, "sources"):
            if tasks:
                with ThreadPoolExecutor(max_workers=min(self.settings.max_source_workers, len(tasks))) as ex:
                    for cid, name, out, ms in ex.map(work, tasks):
                        fetched[cid][name] = (out, ms)
        return active, fetched

    def _process_claim(self, cid, text, query, active, results, max_evidence, article_key, timings):
        s = self.settings
        warns: List[PipelineWarning] = []
        trace = ClaimTrace(claim_id=cid, claim_text=text, queries=query)
        source_status: Dict[str, str] = {}
        records = []
        errors = 0
        for client in active:
            out, ms = results.get(client.name, (SourceError(client.name, "no result"), 0.0))
            if isinstance(out, SourceFetch):
                source_status[client.name] = "ok"
                records.extend(out.records)
                trace.source_summaries[client.name] = {"status": "ok", "records": len(out.records), "skipped": out.skipped, "ms": round(ms, 1)}
                if out.skipped:
                    warns.append(PipelineWarning(code="SOURCE_RECORDS_SKIPPED", source=client.name, claim_id=cid,
                                                 message=f"{out.skipped} unusable item(s) skipped"))
            else:
                errors += 1
                code = getattr(out, "code", "SOURCE_UNEXPECTED_ERROR")
                msg = str(out) if isinstance(out, RAGError) else f"{client.name} failed unexpectedly ({type(out).__name__})"
                source_status[client.name] = f"error:{code}"
                trace.source_summaries[client.name] = {"status": f"error:{code}", "records": 0, "skipped": 0, "ms": round(ms, 1)}
                warns.append(PipelineWarning(code=code, source=client.name, claim_id=cid, message=msg))
        trace.source_records = records

        with self._timed(timings, "processing"):
            corpus = process_records(records, s)
        passages = corpus.passages
        if corpus.report.dropped_invalid:
            warns.append(PipelineWarning(code="RECORDS_DROPPED", claim_id=cid,
                                         message=f"{corpus.report.dropped_invalid} record(s) dropped (missing URL/text): {corpus.report.drop_reasons}"))
        if article_key:
            kept = [p for p in passages if url_key(p.url) != article_key]
            if len(kept) != len(passages):
                warns.append(PipelineWarning(code="ARTICLE_SELF_REFERENCE_EXCLUDED", claim_id=cid,
                                             message="evidence pointing at the article under review was excluded"))
            passages = kept
        if self.curated_store is not None:
            have = {p.passage_id for p in passages}
            passages = passages + [p for p in self.curated_store.passages if p.passage_id not in have]
        trace.passages = passages

        def finish(status, evidence=(), nli_status="not_run"):
            return ClaimResult(claim_id=cid, claim_text=text, evidence=list(evidence), retrieval_status=status,
                               nli_status=nli_status, source_status=source_status, warnings=warns), trace

        if not passages:
            failed = (not active and self.curated_store is None) or (active and errors == len(active))
            if not failed:
                warns.append(PipelineWarning(code="NO_EVIDENCE_FOUND", claim_id=cid, message="no usable evidence was retrieved for this claim"))
            return finish("retrieval_failed" if failed else "no_evidence")

        by_id: Dict[str, Passage] = {p.passage_id: p for p in passages}
        with self._timed(timings, "bm25"):
            bm25 = BM25Retriever(passages).retrieve(text, s.bm25_top_k)
        dense = []
        with self._timed(timings, "dense"):
            try:
                store = build_store(self.embedder, passages, base=self.curated_store)
                dense = DenseRetriever(self.embedder, store).retrieve(text, s.dense_top_k)
            except (EmbeddingError, VectorStoreError) as exc:
                warns.append(PipelineWarning(code="DENSE_RETRIEVAL_FAILED", claim_id=cid,
                                             message=f"dense retrieval unavailable, using BM25 only: {exc}"))
        trace.bm25, trace.dense = bm25, dense
        with self._timed(timings, "fusion"):
            fused = reciprocal_rank_fusion({"bm25": bm25, "dense": dense}, k=s.rrf_k)
        trace.fused = fused
        if not fused:
            warns.append(PipelineWarning(code="NO_EVIDENCE_FOUND", claim_id=cid, message="no candidates after retrieval"))
            return finish("no_evidence")

        top_k = min(max_evidence, s.final_top_k)
        with self._timed(timings, "rerank"):
            try:
                reranked = self.reranker.rerank(text, fused, by_id, top_k=top_k)
            except RerankerError as exc:
                warns.append(PipelineWarning(code="RERANKER_FAILED", claim_id=cid,
                                             message=f"reranker unavailable, evidence is in RRF order with null reranker scores: {exc}"))
                reranked = [RerankedCandidate(passage_id=f.passage_id, rrf_rank=f.rrf_rank) for f in fused[:top_k]]
        trace.reranked = reranked
        evidence = build_evidence(cid, reranked, by_id, {f.passage_id: f for f in fused})

        nli_status = "not_run"
        if self.nli is not None:
            pairs = [NLIPair(claim_id=cid, evidence_id=e.evidence_id, claim_text=text, evidence_text=e.snippet,
                             evidence_title=e.title, evidence_url=e.url) for e in evidence]
            trace.nli_pairs = pairs
            with self._timed(timings, "nli"):
                try:
                    outs = self.nli.verify(pairs)
                    for e, o in zip(evidence, outs):
                        e.nli = o
                    trace.nli_outputs = outs
                    nli_status = "completed"
                    labels = {o.label for o in outs}
                    if {"Supported", "Contradicted"} <= labels:
                        warns.append(PipelineWarning(code="CONFLICTING_EVIDENCE", claim_id=cid,
                                                     message="retrieved evidence contains both Supported and Contradicted NLI labels; both are kept"))
                except NLIError as exc:
                    nli_status = "failed"
                    warns.append(PipelineWarning(code="NLI_FAILED", claim_id=cid, message=str(exc)))
        return finish("evidence_found", evidence, nli_status)


def build_pipeline(settings: Optional[RAGSettings] = None, *, session: Any = None, embedder: Optional[Embedder] = None,
                   scorer: Optional[PairScorer] = None, nli_verifier: Optional[NLIVerifier] = None,
                   claim_extractor: Optional[ClaimExtractor] = None, clients: Optional[Sequence[BaseSourceClient]] = None,
                   curated_store: Optional[VectorStore] = None) -> RAGPipeline:
    """Assemble a pipeline. Defaults: real API clients, BGE-M3 embedder, BGE reranker, heuristic claim
    extractor, no NLI (supply ``nli_verifier``), and the persisted curated index if configured."""
    settings = settings or RAGSettings.from_env()
    embedder = embedder or BGEM3Embedder.from_settings(settings)
    if curated_store is None and settings.curated_index_dir:
        curated_store = VectorStore.load(settings.curated_index_dir, expected_model_id=embedder.model_id)
    return RAGPipeline(settings, clients if clients is not None else build_clients(settings, session), embedder,
                       scorer or BGEReranker.from_settings(settings), nli_verifier, claim_extractor, curated_store)
