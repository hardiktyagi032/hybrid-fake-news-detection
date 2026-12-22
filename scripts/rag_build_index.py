"""Build a persisted FAISS index (curated corpus) from a JSON list of source records.

    python scripts/build_index.py tests/fixtures/sample_evidence.json indexes/curated
    python scripts/build_index.py records.json indexes/curated --update    # append to an existing index

Each JSON item needs at least: source_type, url, and text and/or title (see rag.schemas.SourceRecord).
Uses the real BGE-M3 embedder (model download on first run). Then set RAG_CURATED_INDEX_DIR=indexes/curated.
The index folder is git-ignored; rebuild it whenever the embedding model changes.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.rag.config import RAGSettings  # noqa: E402
from backend.rag.dense_retriever import build_store  # noqa: E402
from backend.rag.document_processor import process_records  # noqa: E402
from backend.rag.embedding_service import BGEM3Embedder  # noqa: E402
from backend.rag.schemas import SourceRecord  # noqa: E402
from backend.rag.vector_store import VectorStore  # noqa: E402


def build(records_path, out_dir, update=False, embedder=None, settings=None):
    settings = settings or RAGSettings.from_env()
    embedder = embedder or BGEM3Embedder.from_settings(settings)
    records = [SourceRecord(**r) for r in json.loads(Path(records_path).read_text(encoding="utf-8"))]
    corpus = process_records(records, settings)
    base = VectorStore.load(out_dir, expected_model_id=embedder.model_id) if update and (Path(out_dir) / "meta.json").exists() else None
    store = build_store(embedder, corpus.passages, base=base)
    store.save(out_dir)
    return store, corpus.report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records_json")
    ap.add_argument("out_dir")
    ap.add_argument("--update", action="store_true", help="append to the existing index instead of overwriting")
    a = ap.parse_args()
    store, rep = build(a.records_json, a.out_dir, a.update)
    print(f"saved {len(store)} passages to {a.out_dir}  (report: {rep.model_dump()})")

