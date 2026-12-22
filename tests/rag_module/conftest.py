"""Shared fixtures. Everything here is offline: synthetic JSON, mock embedder/scorer/NLI, fake HTTP."""
import json
from pathlib import Path

import pytest

from backend.rag.config import RAGSettings
from backend.rag.document_processor import process_records
from backend.rag.mocks import ConceptEmbedder, FixtureSession, LexicalOverlapScorer, MockNLIVerifier
from backend.rag.rag_pipeline import RAGPipeline
from backend.rag.schemas import SourceRecord
from backend.rag.source_clients import build_clients

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def settings():
    return RAGSettings(newsapi_key="test-newsapi-key", google_factcheck_key="test-factcheck-key",
                       backoff_base_s=0.0, max_retries=2)


@pytest.fixture
def payloads():
    return {"newsapi": load("newsapi_response.json"), "gdelt": load("gdelt_response.json"),
            "factcheck": load("factcheck_response.json")}


@pytest.fixture
def sample_passages(settings):
    recs = [SourceRecord(**r) for r in load("sample_evidence.json")]
    return process_records(recs, settings).passages


@pytest.fixture
def make_pipeline(settings, payloads):
    def _make(session=None, nli=MockNLIVerifier(), cfg=None, **kw):
        cfg = cfg or settings
        session = session or FixtureSession(payloads)
        clients = kw.pop("clients", None)
        if clients is None:
            clients = build_clients(cfg, session)
            for c in clients:
                c._sleep = lambda s: None
        return RAGPipeline(cfg, clients, kw.pop("embedder", ConceptEmbedder()),
                           kw.pop("scorer", LexicalOverlapScorer()), nli, **kw)
    return _make

