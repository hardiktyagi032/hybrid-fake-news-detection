"""Demonstration of the full RAG pipeline with every intermediate stage printed.

DEFAULT (offline) mode
    * HTTP layer      : MOCKED - synthetic fixture JSON in tests/fixtures served through a fake session.
                        The events/URLs are fictional (example.* domains). This is NOT live evidence.
    * Embeddings      : MOCK concept embedder (stands in for BGE-M3)
    * Reranker        : MOCK lexical-overlap scorer (stands in for BGE reranker)
    * NLI             : MOCK rule-based verifier (stands in for the DeBERTa module)
    BM25, RRF, chunking, de-duplication, FAISS and the orchestration are the REAL implementations.

    python scripts/demo_rag_pipeline.py

LIVE mode (needs keys in .env, internet, and BGE model downloads; NLI is still a MOCK)
    python scripts/demo_rag_pipeline.py --live --claim "Your claim here"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.rag import RAGSettings, build_pipeline  # noqa: E402
from backend.rag.mocks import ConceptEmbedder, FixtureSession, LexicalOverlapScorer, MockNLIVerifier  # noqa: E402
from backend.rag.rag_pipeline import RAGPipeline  # noqa: E402
from backend.rag.source_clients import build_clients  # noqa: E402

CLAIMS = [
    "The Riverton city council approved a 40 million dollar budget for the new tram line.",   # well supported
    "The Old Mill Bridge reopened to traffic on March 3.",                                    # conflicting evidence
    "Riverton schools will close for a week in April.",                                       # weak evidence
    "Scientists in Norland discovered a moon orbiting Mars.",                                 # no evidence
]


def short(text, n=90):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1] + "â€¦"


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def build_offline():
    fx = ROOT / "tests" / "fixtures"
    payloads = {k: json.loads((fx / f"{v}_response.json").read_text(encoding="utf-8"))
                for k, v in (("newsapi", "newsapi"), ("gdelt", "gdelt"), ("factcheck", "factcheck"))}
    settings = RAGSettings(newsapi_key="demo-placeholder", google_factcheck_key="demo-placeholder", backoff_base_s=0)
    session = FixtureSession(payloads)
    return RAGPipeline(settings, build_clients(settings, session), ConceptEmbedder(), LexicalOverlapScorer(), MockNLIVerifier())


def show(resp, trace):
    for ct, cr in zip(trace.claims, resp.claims):
        label = {p.passage_id: p for p in ct.passages}
        name = lambda pid: f"{short(label[pid].title or label[pid].text, 52)} <{label[pid].source_type}>"
        banner(f"{cr.claim_id}: {ct.claim_text}")
        print(f"keywords: {ct.queries.keywords}\n  newsapi q : {ct.queries.general}\n  gdelt q   : {ct.queries.gdelt}")

        print("\n[1] SOURCE API RESULTS (raw normalised records, before de-duplication)")
        for src, summ in ct.source_summaries.items():
            print(f"  {src:<10} status={summ['status']:<28} records={summ['records']} skipped={summ['skipped']}")
        for r in ct.source_records:
            print(f"    - [{r.source_type}/{r.text_kind}] {short(r.title, 60)}  {r.url}  ({r.publisher}, {r.published_at})")
        print(f"  -> {len(ct.passages)} passage(s) after cleaning, de-duplication and chunking")
        for p in ct.passages:
            extra = f"  also_reported_by={[a.url for a in p.also_reported_by]}" if p.also_reported_by else ""
            print(f"    Â· {p.passage_id} {short(p.title, 40)}{extra}")

        print("\n[2] BM25 CANDIDATES")
        for c in ct.bm25 or []:
            print(f"  #{c.rank:<2} score={c.score:7.3f}  {name(c.passage_id)}")
        if not ct.bm25:
            print("  (none)")
        print("\n[3] DENSE (embedding + FAISS) CANDIDATES")
        for c in ct.dense or []:
            print(f"  #{c.rank:<2} cos={c.score:6.3f}  {name(c.passage_id)}")
        if not ct.dense:
            print("  (none)")
        print("\n[4] RRF ORDERING (scores are ranks-based relevance, not probabilities)")
        for f in ct.fused[:8]:
            print(f"  #{f.rrf_rank:<2} rrf={f.rrf_score:.5f} ranks={f.component_ranks}  {name(f.passage_id)}")
        print("\n[5] RERANKED (relevance only)")
        for r in ct.reranked:
            print(f"  #{r.reranker_rank} score={r.reranker_score:.3f} (rrf rank {r.rrf_rank})  {name(r.passage_id)}")
        print("\n[6] NLI INPUT -> OUTPUT  (MOCK verifier)")
        for pair, out in zip(ct.nli_pairs, ct.nli_outputs):
            print(f"  {pair.evidence_id}\n    claim   : {short(pair.claim_text)}\n    evidence: {short(pair.evidence_text)}\n    => {out.label}  scores={out.scores}")
        if not ct.nli_pairs:
            print("  (no evidence, NLI not called)")
        print(f"\n  retrieval_status={cr.retrieval_status}  nli_status={cr.nli_status}")
    banner("[7] FINAL STRUCTURED OUTPUT (JSON)")
    print(json.dumps(resp.model_dump(mode="json"), indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="real APIs + real BGE models (NLI stays mocked)")
    ap.add_argument("--claim", action="append", help="claim text (repeatable); default: 4 built-in demo claims")
    ap.add_argument("--max-evidence", type=int, default=5)
    args = ap.parse_args()
    if args.live:
        banner("LIVE MODE: real APIs and BGE models. NLI is still the MOCK verifier (the real one is a separate module).")
        pipeline = build_pipeline(RAGSettings.from_env(), nli_verifier=MockNLIVerifier())
    else:
        banner("OFFLINE DEMO: SYNTHETIC fixtures via a MOCKED HTTP layer + mock embedder/reranker/NLI. Not live evidence.")
        pipeline = build_offline()
    resp, trace = pipeline.run_with_trace({"request_id": "demo-001", "claims": args.claim or CLAIMS,
                                           "max_evidence_per_claim": args.max_evidence})
    show(resp, trace)
    print("\nWarnings:", [(w.code, w.claim_id, w.source) for w in resp.warnings] or "none")
    print("Timings (ms):", resp.timings_ms)


if __name__ == "__main__":
    main()

