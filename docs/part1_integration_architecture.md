# Part 1B — Integration architecture

## Recommendation

Use a single FastAPI process with PostgreSQL for the initial prototype. It receives an immutable submission record, persists an analysis job, executes bounded background work, and stores an auditable result. React talks only to the API; it never receives model/API secrets or connects directly to evidence providers or PostgreSQL.

The supplied feasibility PDF is directionally aligned: it describes React/FastAPI/PostgreSQL, parallel classification and RAG/NLI work, and an explanation after the decision. This document intentionally stages its proposed Transformer, BGE-M3/FAISS/reranker, XGBoost and LLM additions behind measurable need and approval; a presentation architecture is not an implementation commitment.

```text
React/Vite -> FastAPI API -> PostgreSQL
                  |
                  +-> controlled input extraction
                  |      text | SSRF-protected URL fetch | bounded PDF extraction
                  |
                  +-> Track A: classical content classifier
                  |
                  +-> Track B: claims -> retrieval -> ranking -> NLI
                  |                 |                         |
                  |                 +-> persisted sources       +-> claim verdicts
                  |
                  +-> decision record -> article assessment -> grounded explanation
```

No arrow from Track A to a factual claim verdict is allowed. Track A identifies patterns learned from labelled text and may be unavailable; Track B alone turns evidence into Supported, Contradicted or Unknown claim verdicts.

## Component responsibilities

| Component | Responsibility | Explicit non-responsibility |
| --- | --- | --- |
| React | Collect input; poll; present status, uncertainty, evidence and warnings | Truth decisions, secret storage, source fetching |
| API/routes | Authenticate later if added; validate shape/limits; create/read jobs; map safe errors | ML, retrieval or database business rules |
| Analysis service | Orchestrate idempotent state transitions and persist the decision record | Rendering UI language |
| Input service | Normalize text or extract URL/PDF text with provenance | Determining truth |
| Track A service | Run checksum-verified local classical artifact, return a labelled classification signal | Claim verification or article truth proof |
| Track B services | Extract atomic factual claims, retrieve/rank evidence, run NLI and store traceability | Treating relevance/credibility as entailment |
| Decision service | Apply an approved aggregation policy; preserve disagreement and degradation | Inventing citations/explanations |
| Explanation service | Summarize an already persisted decision using only selected evidence | Changing verdicts or following retrieved instructions |
| PostgreSQL | Persist jobs, inputs, claims, sources, evidence links, outputs and audit metadata | Queue/broker semantics |

## Request lifecycle

1. The browser sends a bounded text/URL request or a multipart PDF upload.
2. The API validates one input mode, creates an `analysis` row in `pending`, and returns `202 Accepted` with its UUID and polling URL.
3. A FastAPI background task claims that row atomically (`pending -> running`). It records stage events without putting article content in ordinary logs.
4. Extraction creates retained raw/provenance metadata and normalized text. URL redirects and each resolved destination are revalidated; PDFs are signature/page/size bounded.
5. Track A runs if a trusted local artifact is configured; otherwise it records `unavailable`, not `0`.
6. Track B extracts claims, retrieves traceable evidence, scores relevance, then runs NLI on claim/evidence pairs. Neutral or inadequate evidence maps to `Unknown`.
7. The decision service stores per-claim outcomes, quality/coverage/conflict information, a proposed article assessment and warnings. A grounded explanation is generated only after this record exists, and only if that module is enabled.
8. The job becomes `complete`, `complete_with_warnings`, `failed`, or `interrupted`. The UI polls, displays the terminal record and stops.

On application startup, rows left in `running` from an earlier process are marked `interrupted` with an explicit retry policy. A user retry must create a new attempt or an auditable attempt number; it must never silently execute the same work twice.

## Proposed article assessment policy — approval required

Do not implement this policy until approved. First classify claims as factual/verifiable, opinion, or unverifiable. Only verifiable factual claims participate in factual coverage.

- Determine each claim's importance before verification (centrality to title/lead/repetition, bounded 1–3) without using its predicted truth.
- For each claim, combine NLI stance with evidence quality, source independence, relevance and conflict. Multiple pages that merely repeat one originating source do not count as independent corroboration.
- Mark a claim Supported or Contradicted only when evidence passes a minimum quality/relevance threshold; otherwise it is Unknown. Preserve competing high-quality evidence as `conflicted`, with an Unknown article impact unless a later approved resolution policy applies.
- Calculate coverage as the importance-weighted fraction of verifiable factual claims with adequate evidence. Coverage is a separate field, not a truth percentage.
- Return an article assessment of `supported`, `contradicted`, `mixed`, or `inconclusive` only with a rationale linking central claims and coverage. Prefer `inconclusive` when central claims are Unknown, evidence is too thin, or services were unavailable.

Examples: one strongly contradicted headline claim can make an otherwise supported article `mixed` or `contradicted`; five supported minor facts cannot cancel it. A political opinion without checkable content is excluded from factual coverage. Two quality sources in conflict remain visible and should lower certainty, not be averaged into support.

## Background-task boundary

FastAPI `BackgroundTasks` is sufficient for a single developer machine or one small server where jobs are short, concurrency is low, and restart interruption is acceptable and visible. It is not a durable queue: long jobs compete with web requests, cannot be distributed, and are lost on process restart. Move to a real worker/queue only when request latency, concurrent work, retries, schedules, or horizontal scaling require it; Redis/Celery should not be introduced before that concrete need.
