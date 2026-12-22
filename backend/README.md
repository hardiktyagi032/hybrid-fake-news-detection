# Backend

## Implementation status

The backend contains separate modules for APIs, preprocessing, ML, retrieval, NLI, credibility, auxiliary analysis, fusion, LLM explanation, persistence, caching, and utilities.

### Implemented modules

**RAG (`backend/rag/`)**
- Document processing and chunking.
- Dense and BM25 retrieval.
- Retrieval fusion and reranking.
- Claim extraction and evidence construction.
- External source clients.
- RAG pipeline and NLI adapter.

**NLI (`backend/nli/`)**
- DeBERTa-based Natural Language Inference.
- Classifies claim-evidence pairs as Supported, Contradicted, or Unknown.
- Uses the RAG module's `NLIPair` schema.

### Dependencies

Install RAG and NLI dependencies from the repository root using:

`pip install -r requirements-rag.txt`

### Testing

Run the complete test suite from the repository root using:

`python -m pytest tests -q`

The live RAG smoke test is skipped by default. Set `RAG_RUN_LIVE=1` to enable it.

### Remaining backend work

The other backend modules remain separate areas of development. Implementation of the RAG and NLI modules does not imply that the entire backend is production-ready.
