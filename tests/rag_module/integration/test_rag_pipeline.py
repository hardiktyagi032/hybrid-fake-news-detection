"""End-to-end tests: fake HTTP (synthetic fixtures) + mock embedder/reranker/NLI. Fully offline."""
import json

import pytest
import requests

from backend.rag.config import RAGSettings
from backend.rag.dense_retriever import build_store
from backend.rag.exceptions import InvalidInputError, RerankerError, VectorStoreError
from backend.rag.mocks import ConceptEmbedder, FakeResponse, FixtureSession, StaticClaimExtractor
from backend.rag.schemas import RAGResponse

BRIDGE = "The Old Mill Bridge reopened to traffic on March 3."
TRAM = "The Riverton city council approved a 40 million dollar budget for the new tram line."
NOTHING = "Scientists in Norland discovered a moon orbiting Mars."
SCHOOLS = "Riverton schools will close for a week in April."


def codes(resp):
    return {w.code for w in resp.warnings}


def test_evidence_found_with_provenance_and_schema(make_pipeline):
    resp = make_pipeline().run({"request_id": "req-1", "claims": [TRAM], "max_evidence_per_claim": 3})
    assert isinstance(resp, RAGResponse) and resp.request_id == "req-1"
    claim = resp.claims[0]
    assert claim.claim_id == "claim-001" and claim.claim_text == TRAM and claim.retrieval_status == "evidence_found"
    assert 1 <= len(claim.evidence) <= 3
    top = claim.evidence[0]
    assert top.url.startswith("https://") and ".example." in top.url          # real fixture URL, nothing invented
    assert top.title and top.publisher and top.published_at and top.source_type in ("newsapi", "gdelt", "factcheck")
    assert set(top.retrieval_methods) <= {"bm25", "dense"} and top.rrf_rank >= 1
    assert top.reranker_score is not None and top.reranker_rank == 1
    assert [e.reranker_rank for e in claim.evidence] == list(range(1, len(claim.evidence) + 1))
    assert claim.nli_status == "completed" and all(e.nli and e.nli.label for e in claim.evidence)
    assert {"newsapi", "gdelt", "factcheck"} == set(claim.source_status) and set(claim.source_status.values()) == {"ok"}
    assert "not probabilities" in resp.score_semantics
    assert {"sources", "processing", "bm25", "dense", "fusion", "rerank", "nli", "total"} <= set(resp.timings_ms)


def test_output_is_json_serialisable_and_roundtrips(make_pipeline):
    resp = make_pipeline().run({"claims": [BRIDGE]})
    payload = json.loads(json.dumps(resp.model_dump(mode="json")))
    assert RAGResponse.model_validate(payload) == resp
    ev = payload["claims"][0]["evidence"][0]
    for field in ("evidence_id", "title", "snippet", "url", "publisher", "published_at", "source_type",
                  "retrieval_methods", "rrf_rank", "reranker_score", "nli"):
        assert field in ev
    assert "retrieval_status" in payload["claims"][0] and "warnings" in payload


def test_syndicated_copy_is_linked_not_double_counted(make_pipeline):
    resp = make_pipeline().run({"claims": [TRAM], "max_evidence_per_claim": 10})
    urls = [e.url for e in resp.claims[0].evidence]
    assert not any("valleywire" in u for u in urls)                            # duplicate text appears once, not as 2nd source
    assert sum("tram" in u for u in urls) >= 1
    ledger = next(e for e in resp.claims[0].evidence if "ledger.example.org/2026/02/tram-budget" in e.url)
    assert [(a.relationship, a.url) for a in ledger.also_reported_by][0][0] == "same_text"
    assert "valleywire.example.net" in ledger.also_reported_by[0].url         # provenance preserved
    assert ledger.truncated is True and ledger.text_kind == "snippet"          # limitation flagged


def test_conflicting_evidence_is_preserved(make_pipeline):
    resp = make_pipeline().run({"claims": [BRIDGE], "max_evidence_per_claim": 6})
    claim = resp.claims[0]
    labels = {e.nli.label for e in claim.evidence}
    assert {"Supported", "Contradicted"} <= labels
    texts = " ".join(e.snippet for e in claim.evidence)
    assert "has not reopened" in texts and "reopened to traffic on March 3" in texts
    assert "CONFLICTING_EVIDENCE" in codes(resp)
    assert any(e.source_type == "factcheck" and e.extra.get("textual_rating") == "Partly true" for e in claim.evidence)


def test_no_evidence_found(make_pipeline):
    resp = make_pipeline().run({"claims": [NOTHING]})
    c = resp.claims[0]
    assert c.evidence == [] and c.retrieval_status == "no_evidence" and c.nli_status == "not_run"
    assert "NO_EVIDENCE_FOUND" in codes(resp)


def test_weak_evidence_still_returned_with_low_relevance(make_pipeline):
    resp = make_pipeline().run({"claims": [SCHOOLS]})
    c = resp.claims[0]
    assert c.retrieval_status == "evidence_found"
    assert "school" in (c.evidence[0].url + c.evidence[0].snippet).lower()     # most relevant first
    assert c.evidence[0].reranker_score < 1.0                                  # not a perfect match


def test_claims_are_kept_separate(make_pipeline):
    resp = make_pipeline().run({"claims": [BRIDGE, TRAM, NOTHING], "max_evidence_per_claim": 4})
    assert [c.claim_id for c in resp.claims] == ["claim-001", "claim-002", "claim-003"]
    assert all(e.evidence_id.startswith(c.claim_id) for c in resp.claims for e in c.evidence)
    assert resp.claims[2].evidence == []
    assert not any("tram" in e.snippet.lower() for e in resp.claims[0].evidence[:1])


def test_max_evidence_per_claim_respected_and_capped_by_settings(make_pipeline, settings):
    assert len(make_pipeline().run({"claims": [TRAM], "max_evidence_per_claim": 1}).claims[0].evidence) == 1
    capped = RAGSettings(newsapi_key="k", google_factcheck_key="k", backoff_base_s=0, final_top_k=2)
    assert len(make_pipeline(cfg=capped).run({"claims": [BRIDGE], "max_evidence_per_claim": 9}).claims[0].evidence) <= 2


# ------------------------------------------------------------ source failures
def test_partial_failure_one_api_times_out(make_pipeline, payloads):
    session = FixtureSession(payloads, failures={"gdelt": requests.Timeout("slow")})
    resp = make_pipeline(session).run({"claims": [TRAM]})
    c = resp.claims[0]
    assert c.retrieval_status == "evidence_found" and c.evidence
    assert c.source_status["gdelt"] == "error:SOURCE_TIMEOUT" and c.source_status["newsapi"] == "ok"
    assert "SOURCE_TIMEOUT" in codes(resp)
    assert not any(e.source_type == "gdelt" for e in c.evidence)


def test_partial_failure_rate_limit_and_malformed(make_pipeline, payloads):
    session = FixtureSession(payloads, failures={"newsapi": FakeResponse(429, {}, headers={"Retry-After": "999"}),
                                                  "factcheck": FakeResponse(200, text="<html>")})
    resp = make_pipeline(session).run({"claims": [TRAM]})
    assert {"SOURCE_RATE_LIMITED", "SOURCE_MALFORMED_RESPONSE"} <= codes(resp)
    assert resp.claims[0].retrieval_status == "evidence_found"             # GDELT still delivered


def test_all_sources_fail(make_pipeline, payloads):
    session = FixtureSession(payloads, failures={n: requests.ConnectionError("x") for n in ("newsapi", "gdelt", "factcheck")})
    resp = make_pipeline(session).run({"claims": [TRAM]})
    assert resp.claims[0].retrieval_status == "retrieval_failed" and resp.claims[0].evidence == []
    assert "SOURCE_HTTP_ERROR" in codes(resp)


def test_missing_api_keys_skip_sources_with_warning(make_pipeline, payloads):
    cfg = RAGSettings(backoff_base_s=0)                                    # no keys at all
    session = FixtureSession(payloads)
    resp = make_pipeline(session, cfg=cfg).run({"claims": [TRAM]})
    assert [c["source"] for c in session.calls] == ["gdelt"]                # only the keyless API was called
    assert sum(1 for w in resp.warnings if w.code == "SOURCE_NOT_CONFIGURED") == 2
    assert resp.claims[0].retrieval_status == "evidence_found"
    assert all(e.source_type == "gdelt" for e in resp.claims[0].evidence)
    blob = resp.model_dump_json()
    assert "test-newsapi-key" not in blob


def test_no_sources_configured_at_all(make_pipeline, payloads):
    cfg = RAGSettings(enable_gdelt=False)
    resp = make_pipeline(cfg=cfg, session=FixtureSession(payloads)).run({"claims": [TRAM]})
    assert resp.claims[0].retrieval_status == "retrieval_failed"
    assert "SOURCE_NOT_CONFIGURED" in codes(resp)


def test_secrets_never_in_warnings_even_on_errors(make_pipeline, payloads):
    session = FixtureSession(payloads, failures={"factcheck": requests.ConnectionError("https://x/?key=test-factcheck-key")})
    resp = make_pipeline(session).run({"claims": [TRAM]})
    assert "test-factcheck-key" not in resp.model_dump_json()


# ------------------------------------------------------------------ inputs
def test_invalid_and_empty_inputs(make_pipeline):
    p = make_pipeline()
    for bad in ({}, {"claims": []}, {"text": "   "}, {"claims": ["  "]}, {"claims": ["x"], "max_evidence_per_claim": 0}, {"claims": [1]}):
        with pytest.raises(InvalidInputError):
            p.run(bad)
    with pytest.raises(InvalidInputError, match="exceeds"):
        p.run({"text": "x" * 60_000})


def test_invalid_input_error_does_not_echo_user_text(make_pipeline):
    with pytest.raises(InvalidInputError) as e:
        make_pipeline().run({"claims": ["PRIVATE-ARTICLE-TEXT"], "max_evidence_per_claim": 0})
    assert "PRIVATE-ARTICLE-TEXT" not in str(e.value)


def test_text_without_claims_uses_extractor_and_says_so(make_pipeline):
    text = f"Welcome! {BRIDGE} What a day. {TRAM}"
    resp = make_pipeline().run({"text": text})
    assert len(resp.claims) >= 1 and "CLAIMS_EXTRACTED" in codes(resp)
    assert all(c.claim_text in text for c in resp.claims)                    # verbatim sentences


def test_supplied_claims_take_precedence_over_text(make_pipeline):
    resp = make_pipeline(claim_extractor=StaticClaimExtractor(["SHOULD NOT BE USED"])).run({"text": BRIDGE + " More text.", "claims": [TRAM]})
    assert [c.claim_text for c in resp.claims] == [TRAM] and "CLAIMS_EXTRACTED" not in codes(resp)


def test_text_with_no_extractable_claims(make_pipeline):
    resp = make_pipeline().run({"text": "Hello there. Nice day."})
    assert resp.claims == [] and "NO_CLAIMS_FOUND" in codes(resp)


def test_duplicate_blank_long_and_excess_claims(make_pipeline):
    cfg = RAGSettings(newsapi_key="k", google_factcheck_key="k", backoff_base_s=0, max_claims=2, claim_max_chars=60)
    resp = make_pipeline(cfg=cfg).run({"claims": [TRAM, TRAM.upper(), "  ", BRIDGE + " " + "x" * 200, NOTHING]})
    assert len(resp.claims) == 2 and codes(resp) >= {"EMPTY_CLAIMS_IGNORED", "CLAIM_TRUNCATED", "CLAIMS_CAPPED"}
    assert all(len(c.claim_text) <= 60 for c in resp.claims)


def test_article_under_review_is_not_used_as_evidence(make_pipeline):
    resp = make_pipeline().run({"claims": [TRAM], "article_url": "https://www.ledger.example.org/2026/02/tram-budget/?utm_source=x"})
    assert not any("ledger.example.org/2026/02/tram-budget" in e.url for e in resp.claims[0].evidence)
    assert "ARTICLE_SELF_REFERENCE_EXCLUDED" in codes(resp)


# --------------------------------------------------------------------- NLI
def test_nli_pairs_are_aligned_with_evidence(make_pipeline):
    seen = []

    class Spy:
        name = "spy"

        def verify(self, pairs):
            seen.extend(pairs)
            return [{"label": "neutral"} for _ in pairs]

    resp = make_pipeline(nli=Spy()).run({"claims": [BRIDGE]})
    ev = resp.claims[0].evidence
    assert [(p.claim_id, p.evidence_id, p.evidence_text) for p in seen] == [("claim-001", e.evidence_id, e.snippet) for e in ev]
    assert all(e.nli.label == "Unknown" and e.nli.verifier == "spy" for e in ev)


def test_nli_failure_degrades_gracefully(make_pipeline):
    class Broken:
        def verify(self, pairs):
            raise RuntimeError("model crashed")

    resp = make_pipeline(nli=Broken()).run({"claims": [TRAM]})
    c = resp.claims[0]
    assert c.nli_status == "failed" and c.evidence and all(e.nli is None for e in c.evidence) and "NLI_FAILED" in codes(resp)


def test_nli_invalid_output_is_rejected_not_guessed(make_pipeline):
    class Bad:
        def verify(self, pairs):
            return [{"label": "kinda"} for _ in pairs]

    c = make_pipeline(nli=Bad()).run({"claims": [TRAM]}).claims[0]
    assert c.nli_status == "failed" and all(e.nli is None for e in c.evidence)


def test_pipeline_runs_without_nli(make_pipeline):
    c = make_pipeline(nli=None).run({"claims": [TRAM]}).claims[0]
    assert c.nli_status == "not_run" and c.evidence and all(e.nli is None for e in c.evidence)


# ------------------------------------------------------- degraded model stages
def test_reranker_failure_falls_back_to_rrf_order_with_null_scores(make_pipeline):
    class Dead:
        def score(self, pairs):
            raise RerankerError("boom")

    resp = make_pipeline(scorer=Dead()).run({"claims": [TRAM]})
    ev = resp.claims[0].evidence
    assert ev and all(e.reranker_score is None and e.reranker_rank is None for e in ev)
    assert [e.rrf_rank for e in ev] == sorted(e.rrf_rank for e in ev) and "RERANKER_FAILED" in codes(resp)


def test_dense_failure_falls_back_to_bm25_only(make_pipeline):
    from backend.rag.exceptions import EmbeddingError

    class DeadEmbedder(ConceptEmbedder):
        def encode_passages(self, texts):
            raise EmbeddingError("no model")

    resp = make_pipeline(embedder=DeadEmbedder()).run({"claims": [TRAM]})
    ev = resp.claims[0].evidence
    assert ev and all(e.retrieval_methods == ["bm25"] for e in ev) and "DENSE_RETRIEVAL_FAILED" in codes(resp)


def test_retrieval_methods_show_both_when_both_find_passage(make_pipeline):
    ev = make_pipeline().run({"claims": [BRIDGE], "max_evidence_per_claim": 5}).claims[0].evidence
    assert any(e.retrieval_methods == ["bm25", "dense"] for e in ev)
    both = next(e for e in ev if len(e.retrieval_methods) == 2)
    assert set(both.component_ranks) == {"bm25", "dense"} and set(both.component_scores) == {"bm25", "dense"}


# --------------------------------------------------------------- curated index
def test_curated_store_adds_evidence_and_checks_model(make_pipeline, settings, sample_passages, payloads):
    emb = ConceptEmbedder()
    store = build_store(emb, sample_passages)
    cfg = RAGSettings(enable_newsapi=False, enable_gdelt=False, enable_factcheck=False)
    resp = make_pipeline(cfg=cfg, session=FixtureSession(payloads), embedder=emb, curated_store=store).run({"claims": [BRIDGE]})
    c = resp.claims[0]
    assert c.retrieval_status == "evidence_found" and all(e.source_type == "curated" for e in c.evidence)
    assert any("bridge-status" in e.url for e in c.evidence)

    class Other(ConceptEmbedder):
        model_id = "different-model"

    with pytest.raises(VectorStoreError):
        make_pipeline(embedder=Other(), curated_store=store)


def test_models_are_loaded_once_not_per_request(make_pipeline):
    emb = ConceptEmbedder()
    pipe = make_pipeline(embedder=emb)
    pipe.run({"claims": [TRAM]})
    pipe.run({"claims": [BRIDGE]})
    assert emb.query_calls == 2           # one query encode per claim; same embedder instance reused


def test_trace_exposes_every_stage(make_pipeline):
    resp, trace = make_pipeline().run_with_trace({"claims": [BRIDGE]})
    t = trace.claims[0]
    assert t.source_records and t.passages and t.bm25 and t.dense and t.fused and t.reranked and t.nli_pairs and t.nli_outputs
    assert set(t.source_summaries) == {"newsapi", "gdelt", "factcheck"}

