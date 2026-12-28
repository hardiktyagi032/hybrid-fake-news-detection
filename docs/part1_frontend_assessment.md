# Part 1A — Frontend assessment

## Scope and evidence

This assessment covers the checked-out `frontend/` directory. It is a React 19 + Vite interface using local component state and a hand-written page switcher; it does not use a routing or data-fetching library. The repository contains no frontend tests. The supplied architecture PDF was reviewed after the repository inspection; its React/Tailwind/Vite dashboard concept agrees with this interface, but it does not make mock UI values real outputs.

The UI is visually and structurally useful, but its apparent analysis output is demonstrably mock content. No displayed verdict, confidence, evidence count, source, claim count, pipeline stage, dashboard statistic, profile field, or history item is currently a backend result.

## Existing screens and reusable work

| Area | Current implementation | Reuse value |
| --- | --- | --- |
| New analysis | Text area, URL shortcut, client-side file chooser, clear and submit controls | Reuse layout and input affordances; replace submission flow and add input validation/errors. |
| Progress | `AnalysisProgress` and `PipelineStages` | Reuse presentation only; feed server status/progress instead of fixed completed stages. |
| Results | Summary, confidence, explanation, findings, evidence cards, optional model view | Strong reusable shell; bind every field to an analysis response and represent unavailable/unknown states. |
| Evidence/source explorer | Cards, filtering UI and source page | Reuse after adding analysis-scoped evidence and real source metadata. |
| History/dashboard | Lists, cards and charts | Reuse later with persisted analyses; currently entirely fabricated. |
| Settings | Theme and local preferences | Theme is functional in client state. Server-backed user preferences are out of scope until authentication/privacy policy is decided. |
| API wrapper | `apiClient.js`, `analysisService.js`, `useAnalysis.js` | A useful starting seam, but the main pages do not call it yet and error handling is too generic. |

## Confirmed hardcoded or simulated behavior

- `NewAnalysis.jsx` changes to `running`, waits 1.3 seconds, then marks the job complete and opens a result. It never submits text, a URL, or a file.
- `mock/mockAnalysis.js` provides all pipeline stages, sources, history entries, dashboard counts, verdicts, confidences and explanatory prose. Result components import it directly.
- `ResultSummary`, `KeyFindings`, and `ExplanationPanel` contain fixed vaccine-related conclusions and describe a fusion/NLI decision that has not run.
- `Dashboard`, `History`, and `Sources` use local mock data. The dashboard's numbers and coverage statement cannot be shown as operational statistics.
- File selection displays a filename but neither uploads nor reads the file. It currently accepts `.doc` and `.docx`, while the proposed backend scope only needs a tightly controlled PDF/text path initially.
- The API wrapper exposes `POST /analyses` and `GET /analyses/{id}`, but no FastAPI endpoint exists and `NewAnalysis` does not invoke the wrapper. Other wrappers name future dashboard, history, settings and source endpoints without any backend implementation.
- `apiClient.js` throws only `Request failed: <status>`; it discards safe structured API error messages and does not distinguish validation, rate-limit, unavailable-service and network failures.

## Integration changes required

1. Replace the simulated submit function with one `POST /api/analyses` call for text/URL and a distinct multipart upload call for PDF. Store the returned analysis ID.
2. Poll `GET /api/analyses/{id}` while status is `pending` or `running`; route to results only when a terminal response is received. Stop polling on unmount, timeout, failure or cancellation.
3. Replace all imports from `mock/` in production pages/components with props derived from the returned analysis. Keep mock fixtures only for UI/unit tests, clearly labelled as fixtures.
4. Make the result state analysis-ID scoped. Opening history must load that record, not a single universal mock result.
5. Add explicit loading, validation-error, processing-error, unavailable-module, no-evidence and insufficient-evidence states. `unavailable` must never become a score of zero.
6. Render claim-level verdicts and their evidence links. A relevance score, source reputation and classifier probability must be labelled as separate indicators, not proof.
7. Display server-reported degraded mode, such as `fact_check_api_unavailable`, and distinguish it from a completed search that found no evidence.
8. For the first backend slice, keep dashboard, settings persistence, profile, follow-up chat, sharing and export out of the API contract. They should not be made to look functional until their behavior is implemented.

## Frontend contract requirements

The UI needs: analysis ID; status; optional progress stage/message; input metadata; article-classification signal; claim verification results; article-level assessment; evidence records with URL, publisher, publication date, retrieved date, excerpt and stance; provenance/version metadata where displayable; warnings; and safe error objects.

The backend should return stable machine-readable enums and nullable/absent optional objects rather than display strings. The frontend owns human-readable wording and visual severity. It should treat an analysis as incomplete until the job is terminal.

## Gaps and decisions before frontend work

- Decide whether the first upload type is PDF only (recommended) or includes plain text. Do not add `.doc/.docx` parsing in the first slice; it increases attack surface and extraction complexity.
- Decide retention: the current hint promises history retention, but there is no user identity or deletion/privacy implementation. For an unauthenticated prototype, state the actual server retention period instead.
- Do not wire follow-up chat until a bounded, evidence-only conversation contract and cost/privacy rules exist.
- The frontend dependency ranges use `latest`; pin tested versions before the first reproducible integration build.
- Add component and API-adapter tests once live responses replace fixtures.
