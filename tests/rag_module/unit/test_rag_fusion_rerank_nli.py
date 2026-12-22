import math

import pytest

from backend.rag.exceptions import NLIError, RerankerError
from backend.rag.fusion import reciprocal_rank_fusion
from backend.rag.mocks import LexicalOverlapScorer, MockNLIVerifier
from backend.rag.nli_adapter import NLIAdapter, normalize_label
from backend.rag.reranker import Reranker
from backend.rag.schemas import Candidate, FusedCandidate, NLIPair, Passage


def C(pid, method, rank, score=0.0):
    return Candidate(passage_id=pid, method=method, rank=rank, score=score)


# ------------------------------------------------------------------------ RRF
def test_rrf_scores_match_formula_and_order():
    bm25 = [C("a", "bm25", 1, 9.0), C("b", "bm25", 2, 5.0), C("c", "bm25", 3, 1.0)]
    dense = [C("b", "dense", 1, .9), C("a", "dense", 2, .8), C("d", "dense", 3, .1)]
    out = reciprocal_rank_fusion({"bm25": bm25, "dense": dense}, k=60)
    by = {f.passage_id: f for f in out}
    assert by["a"].rrf_score == pytest.approx(1 / 61 + 1 / 62)
    assert by["b"].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert by["c"].rrf_score == pytest.approx(1 / 63) and by["c"].methods == ["bm25"]
    assert [f.rrf_rank for f in out] == [1, 2, 3, 4]
    assert [f.passage_id for f in out][:2] == ["a", "b"]           # tie on score -> best component rank, then id
    assert out[-1].passage_id in ("c", "d")


def test_rrf_preserves_component_ranks_and_scores_and_handles_missing():
    out = reciprocal_rank_fusion({"bm25": [C("a", "bm25", 1, 3.3)], "dense": [C("a", "dense", 4, .5), C("z", "dense", 1, .9)]})
    a = next(f for f in out if f.passage_id == "a")
    assert a.component_ranks == {"bm25": 1, "dense": 4} and a.component_scores == {"bm25": 3.3, "dense": .5}
    assert a.methods == ["bm25", "dense"]
    z = next(f for f in out if f.passage_id == "z")
    assert z.methods == ["dense"] and "bm25" not in z.component_ranks


def test_rrf_duplicates_within_list_keep_best_rank_and_count_once():
    out = reciprocal_rank_fusion({"bm25": [C("a", "bm25", 3, 1.0), C("a", "bm25", 1, 2.0)]}, k=10)
    assert len(out) == 1 and out[0].component_ranks["bm25"] == 1 and out[0].rrf_score == pytest.approx(1 / 11)


def test_rrf_ties_are_deterministic():
    a = {"bm25": [C("y", "bm25", 1)], "dense": [C("x", "dense", 1)]}
    b = {"dense": [C("x", "dense", 1)], "bm25": [C("y", "bm25", 1)]}
    assert [f.passage_id for f in reciprocal_rank_fusion(a)] == ["x", "y"] == [f.passage_id for f in reciprocal_rank_fusion(b)]


def test_rrf_k_changes_scores_and_validation_and_empty_and_topk():
    l = {"bm25": [C("a", "bm25", 1)]}
    assert reciprocal_rank_fusion(l, k=1)[0].rrf_score == pytest.approx(0.5)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(l, k=0)
    assert reciprocal_rank_fusion({"bm25": [], "dense": []}) == []
    assert len(reciprocal_rank_fusion({"bm25": [C("a", "bm25", 1), C("b", "bm25", 2)]}, top_k=1)) == 1


# ------------------------------------------------------------------- reranker
def passages(*texts):
    ps = {f"p{i}": Passage(passage_id=f"p{i}", record_id=f"p{i}", text=t, url=f"https://x{i}.example.org/a", source_type="curated", title=None)
          for i, t in enumerate(texts)}
    fused = [FusedCandidate(passage_id=pid, rrf_score=1 / (60 + i + 1), rrf_rank=i + 1, methods=["bm25"],
                            component_ranks={"bm25": i + 1}, component_scores={"bm25": 1.0}) for i, pid in enumerate(ps)]
    return ps, fused


class SpyScorer:
    def __init__(self, scores=None):
        self.pairs, self.scores = None, scores

    def score(self, pairs):
        self.pairs = list(pairs)
        return self.scores if self.scores is not None else [float(i) for i in range(len(pairs))]


def test_reranker_pair_alignment_and_ordering():
    ps, fused = passages("alpha", "beta", "gamma")
    spy = SpyScorer([0.1, 0.9, 0.5])
    out = Reranker(spy).rerank("the claim", fused, ps)
    assert spy.pairs == [("the claim", "alpha"), ("the claim", "beta"), ("the claim", "gamma")]   # pair i <-> candidate i
    assert [o.passage_id for o in out] == ["p1", "p2", "p0"]
    assert [o.reranker_rank for o in out] == [1, 2, 3] and out[0].reranker_score == 0.9 and out[0].rrf_rank == 2


def test_reranker_limits_candidates_and_output():
    ps, fused = passages(*[f"t{i}" for i in range(6)])
    spy = SpyScorer()
    out = Reranker(spy, candidate_limit=4, top_k=2).rerank("c", fused, ps)
    assert len(spy.pairs) == 4 and len(out) == 2 and out[0].passage_id == "p3"
    assert len(Reranker(SpyScorer(), 4, 5).rerank("c", fused, ps, top_k=3)) == 3


def test_reranker_empty_candidates_and_ties_use_rrf_rank():
    assert Reranker(SpyScorer()).rerank("c", [], {}) == []
    ps, fused = passages("a", "b")
    assert [o.passage_id for o in Reranker(SpyScorer([1.0, 1.0])).rerank("c", fused, ps)] == ["p0", "p1"]


def test_reranker_uses_title_in_pair_text():
    ps, fused = passages("body text")
    ps["p0"] = ps["p0"].model_copy(update={"title": "Headline"})
    spy = SpyScorer()
    Reranker(spy).rerank("c", fused, ps)
    assert spy.pairs[0][1] == "Headline. body text"


@pytest.mark.parametrize("bad", [[1.0], [1.0, 2.0, 3.0], [1.0, float("nan")], [1.0, math.inf], [1.0, "x"]])
def test_reranker_rejects_misaligned_or_invalid_scores(bad):
    ps, fused = passages("a", "b")
    with pytest.raises(RerankerError):
        Reranker(SpyScorer(bad)).rerank("c", fused, ps)


def test_reranker_missing_passage():
    ps, fused = passages("a")
    with pytest.raises(RerankerError):
        Reranker(SpyScorer()).rerank("c", fused, {})


def test_lexical_mock_scorer_prefers_overlap():
    s = LexicalOverlapScorer().score([("old mill bridge", "the old mill bridge"), ("old mill bridge", "harbour fog")])
    assert s[0] > s[1]


# ------------------------------------------------------------------------ NLI
def pair(i=1, claim="The Old Mill Bridge reopened on March 3", ev="The Old Mill Bridge reopened on March 3 after repairs"):
    return NLIPair(claim_id="claim-001", evidence_id=f"claim-001-evidence-{i:03d}", claim_text=claim, evidence_text=ev)


def test_nli_adapter_supported_contradicted_unknown_with_mock():
    pairs = [pair(1), pair(2, ev="The Old Mill Bridge has not reopened and remains closed"), pair(3, ev="Fog expected over the harbour tonight")]
    res = NLIAdapter(MockNLIVerifier()).verify(pairs)
    assert [r.label for r in res] == ["Supported", "Contradicted", "Unknown"]
    assert all(r.verifier.startswith("MOCK-NLI") for r in res)


def test_nli_adapter_empty_input():
    assert NLIAdapter(MockNLIVerifier()).verify([]) == []


class Fixed:
    name = "fixed"

    def __init__(self, out):
        self.out, self.received = out, None

    def verify(self, pairs):
        self.received = list(pairs)
        return self.out


def test_nli_adapter_sends_correctly_shaped_pairs_and_maps_synonyms_dicts():
    v = Fixed([{"label": "entailment", "scores": {"entailment": 0.9}}, {"label": "CONTRADICTION"}, {"label": "neutral"}])
    res = NLIAdapter(v).verify([pair(1), pair(2), pair(3)])
    assert [r.label for r in res] == ["Supported", "Contradicted", "Unknown"] and res[0].scores == {"entailment": 0.9}
    assert all(isinstance(p, NLIPair) and p.claim_text and p.evidence_text for p in v.received)


@pytest.mark.parametrize("out", [[], [{"label": "Supported"}] * 2, [{"label": "maybe?"}], [{"nolabel": 1}],
                                  [{"label": "Supported", "claim_id": "other"}], [{"label": "Supported", "evidence_id": "zzz"}]])
def test_nli_adapter_rejects_bad_outputs(out):
    with pytest.raises(NLIError):
        NLIAdapter(Fixed(out)).verify([pair(1)])


def test_nli_adapter_wraps_verifier_exceptions():
    class Boom:
        def verify(self, pairs):
            raise RuntimeError("secret internals")

    with pytest.raises(NLIError) as e:
        NLIAdapter(Boom()).verify([pair()])
    assert "secret internals" not in str(e.value)


def test_normalize_label_and_adapter_requires_verify():
    assert normalize_label("Not Enough Info") == "Unknown" and normalize_label(" supports ") == "Supported"
    with pytest.raises(NLIError):
        normalize_label("sort of")
    with pytest.raises(NLIError):
        NLIAdapter(object())

