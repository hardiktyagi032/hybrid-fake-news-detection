import importlib.util
from pathlib import Path

from backend.rag.mocks import ConceptEmbedder
from backend.rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[3]


def load_script():
    spec = importlib.util.spec_from_file_location("build_index_script", ROOT / "scripts" / "rag_build_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_index_script_creates_and_updates_index(tmp_path):
    mod, emb = load_script(), ConceptEmbedder()
    out = str(tmp_path / "idx")
    store, report = mod.build(ROOT / "tests/rag_module/fixtures/sample_evidence.json", out, embedder=emb)
    assert len(store) == 4 and report.dropped_invalid == 0
    extra = tmp_path / "more.json"
    extra.write_text('[{"source_type":"curated","url":"https://archive.example.org/new","text":"A brand new archived passage about harbour fog."},'
                     '{"source_type":"curated","url":"https://archive.example.org/tram-funding","text":"duplicate url"}]')
    store2, _ = mod.build(extra, out, update=True, embedder=emb)
    assert len(store2) == 5      # new URL appended; the record re-using an indexed URL is skipped (update never rewrites passages)
    loaded = VectorStore.load(out, expected_model_id=emb.model_id)
    assert len(loaded) == len(store2) and any(p.url.endswith("/new") for p in loaded.passages)


