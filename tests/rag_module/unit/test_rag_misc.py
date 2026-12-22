import pytest
from pydantic import ValidationError

from backend.rag.claim_extractor import HeuristicClaimExtractor
from backend.rag.config import RAGSettings
from backend.rag.exceptions import ConfigurationError
from backend.rag.query_builder import build_query, extract_keywords
from backend.rag.schemas import RAGRequest


def test_settings_from_env_parses_types_and_secrets():
    s = RAGSettings.from_env({"RAG_BM25_TOP_K": "7", "RAG_ENABLE_GDELT": "false", "RAG_REQUEST_TIMEOUT_S": "2.5",
                              "NEWSAPI_KEY": " abc ", "RAG_CURATED_INDEX_DIR": "idx"}, load_dotenv_file=False)
    assert (s.bm25_top_k, s.enable_gdelt, s.request_timeout_s, s.newsapi_key, s.curated_index_dir) == (7, False, 2.5, "abc", "idx")
    assert s.google_factcheck_key is None and s.rrf_k == 60 and s.embedding_model_id == "BAAI/bge-m3"


def test_settings_never_reveal_keys_in_repr():
    s = RAGSettings(newsapi_key="SUPER-SECRET", google_factcheck_key="ALSO-SECRET")
    assert "SUPER-SECRET" not in repr(s) and "ALSO-SECRET" not in repr(s)


@pytest.mark.parametrize("env", [{"RAG_BM25_TOP_K": "abc"}, {"RAG_BM25_TOP_K": "0"}, {"RAG_ENABLE_GDELT": "maybe"},
                                 {"RAG_REQUEST_TIMEOUT_S": "-1"}, {"RAG_RRF_K": "0"}])
def test_settings_invalid_values(env):
    with pytest.raises(ConfigurationError):
        RAGSettings.from_env(env, load_dotenv_file=False)


def test_request_validation():
    assert RAGRequest(claims=["x"]).request_id.startswith("req-")
    with pytest.raises(ValidationError):
        RAGRequest()
    with pytest.raises(ValidationError):
        RAGRequest(text="   ", claims=["  "])
    with pytest.raises(ValidationError):
        RAGRequest(claims=["x"], max_evidence_per_claim=0)
    with pytest.raises(ValidationError):
        RAGRequest(claims=["x"], surprise_field=1)


def test_keywords_prioritise_numbers_and_names():
    kws = extract_keywords("The Mayor said the budget is 40 million for Riverton", 4)
    assert "40" in kws and "riverton" in kws and "the" not in kws and len(kws) == 4


def test_query_builder_shapes_and_edge_cases():
    q = build_query("claim-001", "Is it true that (the) \"Old Mill Bridge\" reopened?")
    assert "(" not in q.general and '"' not in q.general and q.gdelt.startswith("(") and q.factcheck.startswith("Is it true")
    empty = build_query("c", "the and of")           # nothing but stopwords: no crash, no invented keywords
    assert empty.keywords == [] and empty.gdelt == ""
    assert build_query("c", "x" * 1000).factcheck.__len__() == 250


def test_heuristic_claim_extractor_is_verbatim_and_bounded():
    text = ("Welcome to our site! The Riverton council voted 7-2 on Tuesday to approve a 40 million dollar budget. "
            "What do you think? I think this is the best thing ever and everyone should agree. "
            "The Old Mill Bridge reopened on March 3 according to the transport office.")
    out = HeuristicClaimExtractor().extract(text, 5)
    assert len(out) == 2 and all(c in text for c in out)                # sentences copied, never rewritten
    assert HeuristicClaimExtractor().extract(text, 1) and len(HeuristicClaimExtractor().extract(text, 1)) == 1
    assert HeuristicClaimExtractor().extract("", 3) == [] and HeuristicClaimExtractor().extract("Hi.", 3) == []

