"""RAG / evidence-retrieval package for the Fake News Detection project.

Quick use::

    from backend.rag import build_pipeline, RAGRequest
    pipeline = build_pipeline(nli_verifier=my_nli_adapter)   # reads .env / environment
    response = pipeline.run({"request_id": "r1", "claims": ["..."], "max_evidence_per_claim": 5})
    payload = response.model_dump(mode="json")
"""
from .config import RAGSettings
from .exceptions import RAGError
from .rag_pipeline import RAGPipeline, build_pipeline
from .schemas import (SCHEMA_VERSION, ClaimResult, EvidenceItem, NLIOutput, NLIPair, NLIResult, RAGRequest,
                      RAGResponse)

__all__ = ["RAGPipeline", "build_pipeline", "RAGSettings", "RAGRequest", "RAGResponse", "ClaimResult",
           "EvidenceItem", "NLIPair", "NLIOutput", "NLIResult", "RAGError", "SCHEMA_VERSION"]

