# Teammate component audit — transformer and RAG/NLI branches

## Audit scope and method

Read-only inspection of remote commits `6358bee` (`feature/transformer`) and `4b1e46f` (`feature/rag-nli-integration`) on 23 December 2026. No teammate notebook, training script, live API call, model download or model artifact was executed. The local interpreter is Python 3.15 and has none of the branches' FastAPI/ML/RAG dependencies installed, so this review cannot claim either real model path loads locally.

## Transformer branch

| Audit item | Finding |
| --- | --- |
| Trained model | Documented as a fine-tuned `answerdotai/ModernBERT-base` winner; DeBERTa-v3-base was screened. No weights or deployable package are committed. |
| Artifact availability | The handoff says the deployable `model/` package is in Kaggle notebook output and is about 600 MB. It must be supplied with an artifact hash before integration. |
| Training data | `tf-clean-1.1`: 74,830 train and 8,682 validation records from ISOT, IFND, BharatGather and LIAR endpoints; English/Latin-script only. Indian Fake News is evaluation-only because its label semantics conflict with other datasets. |
| Labels/balance | Binary fake/real mapping is documented; class/dataset balancing is described. IFND/fact-check label mismatch and class imbalance remain important limitations. |
| Leakage/shortcut findings | The branch documents source/style shortcuts, especially ISOT/IFND, and removes some surface markers. It explicitly finds poor never-seen-dataset transfer; cleaning did not remove the core shortcut problem. |
| Training/evaluation | Four notebooks cover preparation, training, winner run and final evaluation. Reported final in-domain test macro-F1 is 0.980; reported never-seen ISOT/IFND macro-F1 is 0.50/0.43. These are teammate-reported, not independently reproduced in this audit. |
| Input/output | Title/body are combined with a 512-token head+tail strategy. The intended output is calibrated fake probability plus thresholded class; it is a style/content signal, not evidence verification. |
| Dependencies | Python 3.13, transformers 4.57.6, tokenizers 0.22.2 and PyTorch in Colab/Kaggle are documented. Compatibility with the planned backend environment is unverified. |
| Provenance | Base IDs are documented. Fine-tuned checkpoint hash, exact package lockfile, licence record, deployed artifact contents and inference smoke-test output are still missing from the repository. |

### Recommendation

Do not merge notebooks into the runtime path and do not retrain. Request the 600 MB deployable package, SHA-256, inference entry point, licence/provenance record and a CPU smoke-test result. Integrate it later as an optional, lazily loaded `article_classification` module. Its documented cross-dataset weakness means it must be down-weighted and visibly labelled as a non-factual signal.

## RAG/NLI branch

| Audit item | Finding |
| --- | --- |
| Code present | Typed request/response schemas; deterministic heuristic claim extraction; NewsAPI/GDELT/Google Fact Check clients; document cleaning/deduplication/chunking; BM25; BGE-M3 dense retrieval; reciprocal-rank fusion; BGE reranker; NLI adapter; optional FAISS store; DeBERTa NLI wrapper. |
| Retrieval/verification separation | Good: schemas explicitly call retrieval scores relevance-only; NLI labels map to Supported, Contradicted and Unknown; conflicts are preserved; source/API failures become warnings. |
| Tests | Extensive unit/integration tests use synthetic source fixtures and mock embedding/reranking/NLI implementations. A live smoke test is opt-in and marked as not run by the author. No real provider/model evaluation evidence is committed. |
| Claim extraction | The shipped baseline is heuristic and copies selected sentences rather than judging/rephrasing claims. An upstream LLM can be plugged in, but its prompt/schema/security behavior is not implemented. |
| External services | NewsAPI and Google Fact Check require keys; GDELT is keyless. Clients have timeouts, bounded retries and safe error messages. Provider terms, quotas and live behavior still need verification before use. |
| Dense/reranker models | BGE-M3 and BGE reranker each document an approximately 2.3 GB first download and were not run by the author. They are CPU by default and load lazily, but the pipeline can cause both to load in one request. |
| NLI model | `cross-encoder/nli-deberta-v3-base`, default CPU, batch size 8 and max length 512. It is not covered by a real-model test or documented with checkpoint hash/size/licence/evaluation. |
| Index | FAISS persistence validates format/model ID/count but should only load a project-trusted index. No curated corpus/index artifact is committed. |
| Integration | No FastAPI route, database persistence, job lifecycle, frontend adapter, SSRF URL fetcher, article-level aggregation or real-world NLI evaluation is included. |

### Integration risks to resolve before merge

1. Do not install `requirements-rag.txt` or enable `build_pipeline()` as-is in the first backend slice: it defaults to BGE-M3 and a reranker, which can require roughly 4.6 GB of downloads before NLI and framework caches.
2. Keep all real models off the request path until a memory budget and model-load policy exist. On the 6 GB GPU, never load BGE-M3, BGE reranker and DeBERTa NLI simultaneously. Start BM25 + provider adapters or mocked adapters; add one model at a time, with CPU fallback.
3. The branch's `article_url` is metadata/self-reference filtering, not the required SSRF-safe article-fetch implementation. URL ingestion still needs the dedicated P0 fetch service/tests in `docs/threat_model.md`.
4. Source results are often snippets/titles, not full article evidence. Preserve `text_kind`, do not overstate NLI confidence, and define evidence quality thresholds before verdict aggregation.
5. The branch does not calculate a claim-level final verdict from multiple NLI items or the approved article-level verdict. Keep that decision layer separate.
6. Pin compatible versions in a Python 3.11–3.13 virtual environment. Do not use the current global Python 3.15 for this stack until package support is established.

### Recommendation

Adopt selected RAG interfaces and offline tests after the FastAPI/database foundation, not a wholesale merge. First integrate schemas, source provenance, document de-duplication, BM25/RRF and mocked client tests. Then independently verify live GDELT and one NLI model. Defer BGE-M3, BGE reranking, FAISS indexing and LLM claim extraction until measured retrieval quality and resource use justify them.

## Overall disposition

Both branches contain valuable work. Neither is ready to be presented as a locally verified production module. The transformer branch is a documented trained artifact awaiting a trusted handoff; the RAG/NLI branch is a well-tested offline module awaiting real dependency/model/API verification and backend integration.
