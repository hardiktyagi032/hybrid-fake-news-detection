"""OPT-IN live smoke test. Skipped unless RAG_RUN_LIVE=1. Needs real keys in .env, internet access and
(for the model path) the BGE model downloads. NOT executed by the author of this module."""
import os

import pytest

from backend.rag.config import RAGSettings
from backend.rag.rag_pipeline import build_pipeline

pytestmark = pytest.mark.skipif(os.environ.get("RAG_RUN_LIVE") != "1", reason="set RAG_RUN_LIVE=1 to run live smoke tests")


def test_live_pipeline_smoke():
    pipeline = build_pipeline(RAGSettings.from_env())
    resp = pipeline.run({"claims": ["The Eiffel Tower is located in Paris."], "max_evidence_per_claim": 3})
    assert resp.claims[0].retrieval_status in ("evidence_found", "no_evidence", "retrieval_failed")
    for e in resp.claims[0].evidence:
        assert e.url.startswith("http")

