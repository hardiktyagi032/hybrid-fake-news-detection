# Part 2E — Delivery plan through 27 December

## Priority order

The minimum credible demo is not the full presentation architecture. It is a secure, persistent workflow that accepts bounded text, runs a verified classical **classification signal**, saves a job/result, and displays its provenance/limitations in the existing frontend. Claim extraction, retrieval and NLI follow only when that path is stable.

| Priority | Deliverable | Why it precedes the next item | Fallback |
| --- | --- | --- | --- |
| P0 | Reproducible backend foundation, health route, tests | Establishes dependency and configuration discipline | Keep health/database readiness only if PostgreSQL setup blocks |
| P0 | Text submission, persistent job lifecycle, polling | Gives the frontend one real end-to-end path | In-process task with visible `interrupted` state |
| P0 | Classical-model adapter, only if trusted artifacts arrive | Reuses audited work without retraining | Return `unavailable` classification module; do not fake a result |
| P1 | URL extraction with SSRF controls | Enables a key input type but carries substantial risk | Text-only demo until SSRF tests pass |
| P1 | PDF upload/extraction with limits | Supports a narrow document path | PDF-only; defer DOC/DOCX and OCR |
| P1 | First frontend integration | Replaces simulated progress/results for the P0 flow | Keep unrelated dashboard/history screens marked as unavailable |

## 22–23 December — audit and locked interfaces

**Deliverables:** approve Parts 1–2; obtain model artifact/manifest status; select supported input order; establish local PostgreSQL method; create model provenance record template; write API examples and threat-model test cases.

**Dependencies:** decision on retention; PostgreSQL 17 local connection; trusted artifact transfer method; no credentials in source control.

**Risks:** using a missing/untested artifact; scope expansion into RAG before the job path exists; undocumented teammate interfaces.

**Fallback:** text-only API with classification status `unavailable`; retain frontend mock fixtures only for visual development and label them as fixtures.

## 24 December — backend foundation (first code slice, after a separate approval)

**Deliverables:** FastAPI application factory; typed settings; `/api/health`; test setup; strict CORS for the Vite development origin; SQLAlchemy session boundary; Alembic initial migration for `analyses`; health/API tests.

**Dependencies:** Python virtual environment, pinned runtime requirements, PostgreSQL connection string in local `.env`, Alembic review.

**Risks:** version incompatibility on Windows and accidental reliance on `create_all()`.

**Fallback:** run migrations against a local PostgreSQL instance; use SQLite only for isolated unit tests, never as an unannounced production substitute.

## 25 December — text analyses and durable background lifecycle

**Deliverables:** text request schema, `POST /api/analyses`, `GET /api/analyses/{id}`, persistent status transitions, bounded background task, recovery of abandoned running jobs, structured safe errors, idempotency/retry policy, API tests.

**Dependencies:** initial migration, transaction/locking approach, input-size limits.

**Risks:** duplicate processing, worker crash leaving jobs running, exposing raw text in logs.

**Fallback:** execute analysis synchronously for a tiny development-only path while retaining the same persisted response contract; do not expose a fake asynchronous status.

## 26 December — controlled ingestion and available ML signal

**Deliverables:** conservative preprocessing; verified classical adapter if artifacts and manifest arrive; explicit unavailable state if they do not; SSRF-safe URL fetch design/tests started. Review the teammate RAG interfaces offline; do not enable BGE-M3/reranking/NLI yet. PDF signature/size/page limits remain a later slice.

**Dependencies:** trusted model files/checksums; test fixtures; explicit maximum sizes/timeouts.

**Risks:** unsafe deserialization of unknown joblib, SSRF redirects/rebinding, malicious PDFs, model memory pressure.

**Fallback:** submit text only and omit the ML output when its artifact is unavailable. No model download/training without review and user approval.

## 27 December — first frontend connection and demo checkpoint

**Deliverables:** connect `NewAnalysis` to the real submit/poll API; replace the corresponding result with real status/module output; loading/error/empty/degraded states; CORS integration test; manual end-to-end text demo; learning log and decision record.

**Dependencies:** stable API contract and a running local backend.

**Risks:** frontend displays a pattern signal as factual proof, polling leaks, or API error shape drifts.

**Fallback:** demonstrate only the text workflow plus status/result view. Keep dashboard, history, source explorer, chat, transformer/RAG/NLI/fusion, OCR, Redis, Docker and MLflow out of the critical path.

## Definition of done on 27 December

The system can be started from documented commands; migrated PostgreSQL persists a text analysis; the React UI submits and polls it; the result accurately labels the classical output as a content-classification signal or shows it as unavailable; errors are safe; and tests cover the chosen security boundaries. It is not yet a fact-verification system until claim/evidence/NLI work is implemented and evaluated.
