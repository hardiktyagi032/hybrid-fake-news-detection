# Part 1D — Architecture assessment

## Current verified state

The repository has a setup/status module and a classical ML implementation, not a running FastAPI application. Its tests cover synthetic classical-model and data-preparation behavior. The local checkout has no `models/` artifacts and no raw/processed datasets, so the models cannot currently be loaded or executed here. Existing documents report a three-model TF-IDF experiment (Logistic Regression preferred, plus calibrated Linear SVM and Random Forest) trained on selected datasets. Those results are documented historical experiment outputs, not independently rerun in this review.

The documented dataset preparation report identifies serious source shortcuts and task mismatch: the selected classifier is a content-pattern signal, not factual verification. That distinction should be maintained in the API and UI.

## Assessment of the supplied architecture PDF

The PDF is a useful target architecture. Its strongest design statements are adopted here: a classification signal is different from evidence-grounded verification; claim extraction makes atomic claims without judging them; retrieval asks whether evidence is relevant while NLI asks whether it supports or contradicts; and explanations follow the decision. Its stated feasibility is not evidence that every listed technology is needed or proven on this project.

The PDF lists Tesseract, spaCy, DeBERTa/ModernBERT, BGE-M3, FAISS, a BGE reranker, XGBoost/weighted fusion, Redis, MLflow and Docker. These are candidates rather than first-slice dependencies. In particular, the local ML audit already shows source-transfer weakness in the classical data; adding a transformer or fusion model before claim/evidence evaluation and provenance are defined would create more complexity without resolving that evidence gap.

## Practical technology choices

| Decision | Recommendation now | Reason |
| --- | --- | --- |
| Web/API | FastAPI + Uvicorn + Pydantic | Small, typed Python service appropriate for the current scope. |
| Persistence | PostgreSQL + SQLAlchemy 2 + Alembic | Durable jobs/results and repeatable schema change control. SQLite may be used only for isolated local tests. |
| Job handling | FastAPI background task | Enough for the first single-process prototype if interrupted jobs are recovered. No Celery/Redis yet. |
| Article classifier | Integrate the verified classical loader only after artifacts/manifests are supplied | It is lightweight and already designed to check checksums. Do not train again now. |
| URL text | `httpx` plus a single SSRF-safe fetch service; Trafilatura only after fetch | Centralizes redirects, DNS/IP checks, limits and timeouts. |
| PDF | PyMuPDF initially | Covers controlled text extraction; defer OCR and Office parsing. |
| Retrieval | Begin with provider/fact-check APIs plus PostgreSQL-persisted evidence and BM25 | It is explainable and avoids immediate embedding/model downloads. Add local vector retrieval only when a curated corpus justifies it. |
| Embeddings/reranking | Defer BGE-M3, FAISS and reranker | Their operational/VRAM cost is unjustified until baseline retrieval quality is measured. |
| NLI/transformer | Defer pending data/interface audit and approval | A 6 GB GPU can run a small inference model one at a time, but evidence pipelines should not load several transformer models together. |
| LLM claim extraction/explanation | Optional external service behind a strict interface | It adds cost, prompt-injection risk and nondeterminism. Rule-based/LLM-free baseline can ship first. |
| Fusion | Transparent rules/decision record only | Do not train fusion without aligned, leakage-safe claim/evidence labels and out-of-fold base predictions. |

## Windows and hardware assessment

FastAPI, PostgreSQL, SQLAlchemy, Alembic, scikit-learn, PyMuPDF and HTTP clients work on Windows 11. Prefer a Python 3.11–3.13 virtual environment for the service, even though the existing project allows 3.14: transformer/PyTorch wheels and some NLP tools commonly trail newest Python releases. PostgreSQL can run as a local Windows service or in Docker Desktop/WSL2 if the team already uses it; do not make Docker a prerequisite for the first slice.

The RTX 3050 (6 GB) is adequate for small/batched inference, not comfortable local fine-tuning of DeBERTa/ModernBERT or concurrent embedding + NLI + classifier models. CPU classical inference is a safe default. Before any transformer download, report the exact chosen model and approximate model/cache size; run only one heavy model process at a time and expose a CPU fallback. Use Colab for transformer training if approved.

## Recommended repository layout

Keep the current separate `frontend/` and `backend/` folders. Add only directories that have code in them:

```text
backend/
  main.py                 application factory and router registration
  config/                 typed environment settings
  api/                    health and analysis routes
  schemas/                request/response models
  services/               orchestration, input fetching/extraction
  ml/                     existing classical loader/inference adapter
  database/               SQLAlchemy models, sessions, repositories
  migrations/             Alembic environment and revisions
  tests/                  API/service/security tests
docs/                     architecture, contract, threat model, decisions, learning log
```

Add `rag/`, `nli/`, `llm/`, `credibility/`, `fusion/` and `cache/` only when their first real component is approved. This reduces empty abstractions and makes operational dependencies visible.

## Database and migration approach

Use a migration-defined schema from day one. Initial core tables should be `analyses`, `analysis_attempts` or stage events, `claims`, `sources`, `evidence_items`, and `claim_evidence_links`. Keep inputs/result JSON only where flexible module outputs justify it; place job state, timestamps, foreign keys and frequently queried fields in normal columns. Hash input content for deduplication/audit without exposing it in logs.

Generate every schema change with Alembic, review its upgrade/downgrade operations, apply locally with `alembic upgrade head`, and test upgrade from an empty database plus at least one prior revision. Roll back only a safe, reversible migration with `alembic downgrade -1`; destructive data migrations require backup/explicit release notes rather than assuming downgrade restores lost data. Never rely on `create_all()` in production.

## Major risks

1. **Truth claim overreach:** article classifiers learn dataset/source artefacts; present them only as pattern signals.
2. **Evidence quality and availability:** APIs may have quotas, changing terms, weak coverage, duplication or outages. Persist provenance and surface degraded mode.
3. **SSRF and parser abuse:** URL/PDF ingestion is the highest early security risk; implement controlled fetch/extraction before enabling UI submission.
4. **Data/model provenance gap:** current model artifacts, raw datasets, manifests and current evaluation environment are absent locally. No model should be advertised as available until supplied and checksum-verified.
5. **Long-running work:** in-process background tasks risk restart loss and resource contention. Make interruption visible and defer queues until measurements demand them.
6. **Scope:** full RAG, semantic retrieval, NLI, fusion, LLM chat, dashboard and account features cannot responsibly be built in one initial slice. A runnable path is text -> persisted job -> classical signal -> result/error first.

## Decisions requested before Part 2 / implementation

1. Approve or amend the two-track architecture and the proposed article-assessment aggregation policy.
2. Confirm PDF-only upload for the first release and whether URL ingestion is in the same first implementation slice.
3. Provide the architecture PDF and, when available, the classical model directory plus `benchmark.json` manifest; do not send secrets in chat or commit them.
4. Confirm PostgreSQL is available locally (or whether a documented local setup step is acceptable) and set the intended data retention policy.
