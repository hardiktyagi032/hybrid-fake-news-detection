
"""Live RAG demo using real evidence sources and real local AI models."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.rag import RAGSettings
from backend.rag.rag_pipeline import RAGPipeline
from backend.rag.source_clients import build_clients
from backend.rag.embedding_service import BGEM3Embedder
from backend.rag.reranker import BGEReranker
from backend.nli import DeBERTaNLIVerifier


def main():
    parser = argparse.ArgumentParser(
        description="Live evidence retrieval and NLI verification"
    )
    parser.add_argument(
        "--claim",
        action="append",
        required=True,
        help="Claim to investigate. Can be supplied multiple times."
    )
    parser.add_argument(
        "--max-evidence",
        type=int,
        default=5
    )
    args = parser.parse_args()

    # Load local .env configuration and API credentials.
    settings = RAGSettings.from_env()

    print("\nEnabled evidence sources:")
    clients = build_clients(settings)

    for client in clients:
        print(f" - {client.name}")

    print("\nLoading real AI models...")

    embedder = BGEM3Embedder.from_settings(settings)
    reranker = BGEReranker.from_settings(settings)
    nli_verifier = DeBERTaNLIVerifier(device=settings.device)

    pipeline = RAGPipeline(
        settings,
        clients,
        embedder,
        reranker,
        nli_verifier,
    )

    print("\nSearching live sources and verifying evidence...\n")

    response, trace = pipeline.run_with_trace({
        "request_id": "live-rag-001",
        "claims": args.claim,
        "max_evidence_per_claim": args.max_evidence,
    })

    for claim_trace, result in zip(trace.claims, response.claims):
        print("\n" + "=" * 75)
        print("CLAIM:", claim_trace.claim_text)

        print("\nSOURCE RESULTS:")
        for source, summary in claim_trace.source_summaries.items():
            print(
                f" {source}: status={summary['status']}, "
                f"records={summary['records']}, "
                f"skipped={summary['skipped']}"
            )

        print("\nRETRIEVED EVIDENCE:")
        for item in result.evidence:
            print(f"\nTitle: {item.title}")
            print(f"Source: {item.source_type}")
            print(f"URL: {item.url}")
            print(f"NLI: {item.nli.label if item.nli else 'Not run'}")
            print(f"Scores: {item.nli.scores if item.nli else None}")

        print("\nRetrieval status:", result.retrieval_status)
        print("NLI status:", result.nli_status)

    print("\nWARNINGS:")
    print([(w.code, w.claim_id) for w in response.warnings])

    print("\nTIMINGS:")
    print(response.timings_ms)

    print("\nFINAL STRUCTURED OUTPUT:")
    print(json.dumps(
        response.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    main()


