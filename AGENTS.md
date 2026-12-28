# Project operating rules

## Scope and integrity

- Keep frontend and backend independent. Do not overwrite teammate work without review.
- Treat frontend mocks as fixtures, never real model/evidence output.
- Keep article content classification separate from claim-level evidence verification.
- Never invent evidence, citations, model availability, metrics, scores, datasets or provenance.
- Missing services return `unavailable`; insufficient/neutral evidence returns `Unknown`/`inconclusive` as appropriate.
- Generate explanations only after the decision and only from traceable evidence.

## Engineering and data

- Inspect existing components before recreating or retraining them. Ask before training a transformer.
- Record model source, license, data, metrics, limitation, artifact hash and unknown fields before integration.
- Use SQLAlchemy and Alembic migrations; do not use automatic production table recreation.
- Keep routes, schemas, services, preprocessing and ML code separate. Add modules only when needed.
- Prefer a small runnable vertical slice over optional infrastructure.

## Security

- Treat URLs, files, article/retrieved content and LLM outputs as untrusted.
- Centralize SSRF-safe URL fetching; validate schemes, DNS/IP destinations and redirects.
- Validate file signatures/sizes/pages; use safe filenames and non-public storage.
- Store secrets only in `.env`; never log, commit, return or expose them to React.
- Use strict CORS, safe errors, bounded inputs, dependency review and tests for security controls.

## Workflow

- Work in small slices. Inspect before modifying and run focused tests.
- Before code slices, explain the concept, scope, need, alternative and files involved; let the student implement designated learning tasks first.
- After code slices, trace the request, ask short understanding questions and wait before continuing.
- Record significant decisions, daily learning and unresolved issues in `docs/`.
- Do not start implementation until the architecture/plan is approved.
