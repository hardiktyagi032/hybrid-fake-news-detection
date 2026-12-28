# Part 2F — Missing resources and open decisions

## Verified available versus not available in this checkout

| Resource | Status | Consequence / required action |
| --- | --- | --- |
| React frontend source | Present; uses mock analysis data | Reuse after API integration. |
| Classical ML source, training/evaluation scripts and tests | Present | Inspectable; do not run training as part of backend foundation. |
| Historical dataset/model documentation | Present | Useful provenance context, not a locally reproducible artifact. |
| Raw datasets and processed training data | Not present (`data/` contains only policy/placeholders) | Cannot retrain or independently reproduce reported metrics here. |
| Classical model `pipeline.joblib` files and `benchmark.json` manifest | Not present (`models/` absent) | Classical inference cannot be enabled. Obtain only project-generated trusted artifacts and hashes. |
| Transformer classifier checkpoint | Not found | Do not select/download/train until the model audit and user approval. |
| Claim-extraction implementation/prompt/schema | Not found | Define structured output/validation before any LLM call. |
| Retrieval corpus/index/FAISS store | Not found | Start with external-provider adapters or BM25 only after evidence policy is approved. |
| NLI checkpoint/evaluation data | Not found | No verification verdict can be claimed yet. |
| Production FastAPI/SQLAlchemy/Alembic code | Not implemented | First code slice remains required. |
| Database instance/connection string | Unknown | Confirm local PostgreSQL access and store only in `.env`. |
| Architecture PDF | Reviewed | Directional design reference, not a ready implementation specification. |

## Credentials and external-service requirements

None are available or assumed. Before enabling an external provider, record its account owner, API key storage location, quota/cost limit, terms/licensing, timeout/retry policy, test double and degraded-mode behavior. Candidate credentials are: OpenAI (only if approved for extraction/explanation), Google Fact Check, NewsAPI, and any selected hosted retrieval source. GDELT access/configuration still needs its intended query/rate policy documented.

Never send a key through chat, commit it, place it in a Vite `VITE_*` variable, or return it from a health/status endpoint.

## Confirmed product decisions

- The approved article-level aggregation policy is the one documented in Part 1: central factual claims, evidence quality/independence, coverage and conflict take precedence over a raw claim percentage.
- MVP language is English only. Unsupported language/script input must receive an explicit unsupported-input response rather than a classifier guess.
- Implement text first. URL submission is next only after its SSRF controls and blocking tests pass. PDF remains deferred.
- Use the existing local PostgreSQL 17 installation. Alembic controls schema changes.
- Anonymous persistence is approved for 30 days. Analyses, input text, extracted content, results, claims and evidence records must be deleted after 30 days; the UI/API needs a manual delete operation in a later slice. Retention-job implementation and backup handling remain to be designed and tested.
- Source credibility is a transparent contextual indicator only; it is not proof and must not independently determine a claim verdict.
- Use no paid provider initially. GDELT is the initial candidate; any provider still needs its current terms/quota and failure behavior checked before enablement.

## Teammate interfaces to request

1. Classical artifact bundle: model-set directory, `benchmark.json`, SHA-256 values, compatible Python/package versions, training date, and a short smoke-test input/output example. Transfer only from a trusted teammate-controlled location.
2. Any transformer/NLI component: source repository/commit, checkpoint source/license/hash, input normalization/tokenization, label mapping, expected hardware, evaluation split and metrics, known failures.
3. Any claim/retrieval component: exact input/output schema, provider dependencies, query limits, ranking semantics, source/provenance fields and failure behavior.
4. Product choices: data retention period, allowed input languages, maximum text/PDF size, expected demo accounts/hosting, and whether results may be retained without authentication.

## Model provenance record template

Create one record per integrated model before enabling it: name/version; source/Hugging Face ID; licence; checkpoint path and SHA-256; training dataset/source; training date; evaluation dataset; reported metrics and protocol; compatible dependency versions; intended use; known limitations; owner; and verification date. Mark fields `unknown` rather than inferring them.

## Open technical decisions

- Approve the article-level aggregation policy proposed in Part 1.
- Choose first release inputs: text only, text + URL, or text + PDF. Recommendation: text first, then one of URL/PDF with its security tests.
- Decide whether the MVP needs anonymous persistence and its deletion/retention policy.
- Select PostgreSQL provision method on Windows (local service or existing Docker/WSL setup).
- Define supported language(s). Existing classical audit is not evidence of multilingual performance.
- Define evidence-source eligibility, citation display and whether source credibility is a transparent contextual indicator only (recommended).
- Define classifier model availability: integrate supplied audited artifacts or deliberately demonstrate the unavailable state until they are provided.
- Approve any paid API budget and a hard monthly/project cap before OpenAI/NewsAPI use.
