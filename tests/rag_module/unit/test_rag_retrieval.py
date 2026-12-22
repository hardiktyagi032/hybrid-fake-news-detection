import numpy as np
import pytest

from backend.rag.bm25_retriever import BM25Retriever, bm25_search
from backend.rag.dense_retriever import DenseRetriever, build_store
from backend.rag.exceptions import VectorStoreError
from backend.rag.mocks import ConceptEmbedder
from backend.rag.schemas import Passage
from backend.rag.vector_store import VectorStore


def P(pid, text, title=None, url=None):
    return Passage(passage_id=pid, record_id=pid, text=text, title=title, url=url or f"https://{pid}.example.org/a", source_type="curated")


# ------------------------------------------------------------------------ BM25
def test_bm25_exact_terms_names_and_numbers(sample_passages):
    r = BM25Retriever(sample_passages)
    top = r.retrieve("Riverton tram project 40 million dollars", 3)
    assert sample_passages[[p.passage_id for p in sample_passages].index(top[0].passage_id)].url.endswith("tram-funding")
    assert [c.rank for c in top] == list(range(1, len(top) + 1))
    assert all(c.method == "bm25" for c in top)
    bridge = r.retrieve("Old Mill Bridge closed", 1)[0]
    assert next(p for p in sample_passages if p.passage_id == bridge.passage_id).url.endswith("bridge-status")


def test_bm25_number_token_matters():
    docs = [P("a", "The vote was 7-2 in favour."), P("b", "The vote was 5-4 against.")]
    assert BM25Retriever(docs).retrieve("5-4 vote", 1)[0].passage_id == "b"


def test_bm25_no_overlap_and_empty_inputs():
    r = BM25Retriever([P("a", "completely unrelated words")])
    assert r.retrieve("zebra quantum", 5) == []
    assert BM25Retriever([]).retrieve("anything", 5) == []
    assert r.retrieve("", 5) == [] and r.retrieve("words", 0) == []


def test_bm25_deterministic_tie_break_by_passage_id():
    docs = [P("b", "same text here"), P("a", "same text here")]
    assert [c.passage_id for c in BM25Retriever(docs).retrieve("same text", 5)] == ["a", "b"]


def test_bm25_search_legacy_dict_interface():
    docs = [{"url": "u1", "text": "The tram budget is 40 million"}, {"url": "u2", "text": "weather is nice"}]
    out = bm25_search("tram budget", docs, top_k=3)
    assert [d["url"] for d in out] == ["u1"] and out[0]["rank"] == 1 and out[0]["score"] > 0


# ---------------------------------------------------------------- vector store
def vecs(emb, passages):
    return emb.encode_passages([p.retrieval_text() for p in passages])


def test_vector_store_maps_vectors_to_correct_passage(sample_passages):
    emb = ConceptEmbedder()
    store = build_store(emb, sample_passages)
    assert len(store) == len(sample_passages)
    for p in sample_passages:                       # each passage's own text must retrieve itself first
        hit, score = store.search(emb.encode_queries([p.retrieval_text()])[0], 1)[0]
        assert hit.passage_id == p.passage_id and hit.url == p.url and score == pytest.approx(1.0, abs=1e-5)


def test_vector_store_empty_corpus_is_valid():
    s = VectorStore(8)
    assert len(s) == 0 and s.search(np.ones(8, np.float32), 3) == []
    assert s.reconstruct_all().shape == (0, 8)


def test_vector_store_rejects_bad_shapes_and_nan():
    s = VectorStore(4)
    with pytest.raises(VectorStoreError):
        s.add([P("a", "x")], np.ones((1, 3), np.float32))
    with pytest.raises(VectorStoreError):
        s.add([P("a", "x")], np.full((1, 4), np.nan, np.float32))
    s.add([P("a", "x")], np.ones((1, 4), np.float32))
    with pytest.raises(VectorStoreError):
        s.search(np.ones(3, np.float32), 1)               # query dim != index dim


def test_vector_store_add_skips_duplicates_and_updates_incrementally():
    s = VectorStore(4)
    v = np.eye(4, dtype=np.float32)
    assert s.add([P("a", "x"), P("b", "y")], v[:2]) == 2
    assert s.add([P("b", "y"), P("c", "z")], v[1:3]) == 1       # 'b' skipped
    assert [p.passage_id for p in s.passages] == ["a", "b", "c"] and s.index.ntotal == 3


def test_vector_store_save_load_roundtrip(tmp_path, sample_passages):
    emb = ConceptEmbedder()
    store = build_store(emb, sample_passages)
    store.save(str(tmp_path / "idx"))
    loaded = VectorStore.load(str(tmp_path / "idx"), expected_model_id=emb.model_id)
    assert [p.model_dump() for p in loaded.passages] == [p.model_dump() for p in store.passages]
    q = emb.encode_queries(["streetcar funding approved"])[0]
    assert [(p.passage_id, round(s, 5)) for p, s in loaded.search(q, 3)] == [(p.passage_id, round(s, 5)) for p, s in store.search(q, 3)]


def test_vector_store_load_errors(tmp_path, sample_passages):
    emb = ConceptEmbedder()
    d = tmp_path / "idx"
    build_store(emb, sample_passages).save(str(d))
    with pytest.raises(VectorStoreError, match="rebuild"):
        VectorStore.load(str(d), expected_model_id="some-other-model")
    with pytest.raises(VectorStoreError, match="missing"):
        VectorStore.load(str(tmp_path / "nope"))
    (d / "passages.jsonl").write_text((d / "passages.jsonl").read_text().splitlines()[0] + "\n")  # drop rows
    with pytest.raises(VectorStoreError, match="out of sync"):
        VectorStore.load(str(d))
    (d / "meta.json").write_text("{not json")
    with pytest.raises(VectorStoreError, match="corrupt"):
        VectorStore.load(str(d))


def test_build_store_seeds_from_base_without_reembedding(sample_passages):
    emb = ConceptEmbedder()
    base = build_store(emb, sample_passages[:2])
    before = emb.passage_calls
    new = P("new1", "A newly fetched passage about harbour fog.")
    merged = build_store(emb, [sample_passages[0], new], base=base)
    assert emb.passage_calls == before + 1                        # only the single new passage was embedded
    assert len(merged) == 3 and {p.passage_id for p in merged.passages} == {sample_passages[0].passage_id, sample_passages[1].passage_id, "new1"}


# ----------------------------------------------------------------------- dense
def test_dense_retrieval_finds_semantic_match_without_shared_words(sample_passages):
    # query shares NO surface words with the target passage ("streetcar funding passed" vs "tram ... funding ... approval")
    emb = ConceptEmbedder()
    r = DenseRetriever(emb, build_store(emb, sample_passages))
    top = r.retrieve("streetcar allocation passed", 2)
    assert top[0].method == "dense" and top[0].rank == 1
    assert next(p for p in sample_passages if p.passage_id == top[0].passage_id).url.endswith("tram-funding")
    assert top[0].score > top[1].score


def test_dense_uses_query_and_passage_encoders_consistently(sample_passages):
    emb = ConceptEmbedder()
    r = DenseRetriever(emb, build_store(emb, sample_passages))
    r.retrieve("bridge closed", 3)
    assert emb.passage_calls == 1 and emb.query_calls == 1


def test_dense_empty_store_and_blank_query():
    emb = ConceptEmbedder()
    r = DenseRetriever(emb, VectorStore(emb.dim, emb.model_id))
    assert r.retrieve("anything", 5) == []
    assert DenseRetriever(emb, build_store(emb, [P("a", "x y z")])).retrieve("   ", 5) == []

