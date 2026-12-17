# Fake News Detection Hybrid LLM Project — Technical Handoff

> Markdown copy of the project handoff document ("Complete Project Context •
> Architecture • Technical Blueprint • Model Training Handoff"), status snapshot
> 10 December 2026.
>
> **Status note (11 December 2026):** this document is the *planned* baseline.
> Where the repository has already made a decision, the repository wins. In
> particular, the existing leakage-checked splits replace the proposed 70/15/15,
> and the classical models are LR / Linear SVM / RF, with XGBoost reserved for
> fusion. See `docs/decisions/0005-transformer-data-preparation.md`.

**Handoff rule:** treat this document as the consolidated project baseline.
Where a choice is marked open or proposed, ask before locking it. Do not start
model training or overwrite datasets or checkpoints without the owner's explicit
approval.

## 1. Executive summary

The project is a **Hybrid AI-Based Fake News Detection and Evidence-Assisted
Fact Verification System**, not only a binary fake/real classifier. It combines
supervised article classification with external evidence retrieval, claim-level
verification, source and context signals, a decision-fusion layer and an
LLM-generated explanation.

Responsibilities are divided as follows:

1. Classical ML and transformer models detect learned content patterns.
2. The claim/RAG pipeline finds relevant external evidence.
3. An NLI verifier estimates whether the evidence supports or contradicts each claim.
4. Credibility and auxiliary modules add context.
5. A fusion engine produces the system decision.
6. An LLM explains the result using the supplied evidence.

**Primary user experience**

- The user submits an article as pasted text, a URL or a PDF.
- The application extracts and preprocesses the article, keeping useful metadata.
- Analysis branches run in parallel: classical ML, transformer, claim
  extraction and evidence retrieval, source credibility, auxiliary content analysis.
- A fusion layer returns a label, confidence, supporting evidence and limitations.
- The LLM writes a readable, grounded explanation. It must not invent evidence
  or decide truth on its own.

## 2. Goals, scope and principles

**Goals**

- Classify articles as Fake or Real, with calibrated confidence rather than raw softmax.
- Break articles into atomic, verifiable claims and search for external evidence.
- Distinguish relevance from truth: similarity retrieves candidates, and NLI
  judges whether a passage supports, contradicts or does not establish a claim.
- Expose why the system decided as it did: evidence, sources, and module outputs.
- Provide a usable web interface and a modular backend in which models can be
  upgraded independently.

**Non-goals and guardrails**

- No LLM trained from scratch. Fine-tune pretrained encoders, and use an API LLM
  for claim extraction and explanation.
- The LLM must not make unsupported claims or replace the classifier or NLI verifier.
- Emotion, clickbait, bias or writing style are context signals, not proof of falsity.
- High embedding similarity does not mean truth or entailment.
- Publisher credibility comes from documented, inspectable features, not from an
  LLM's opinion.
- The hybrid design is a research hypothesis until end-to-end experiments support it.

**Quality principles:** reproducibility (fixed splits, seeds, recorded
preprocessing and versions), leakage control (deduplication, no cross-split
evidence contamination), modularity, explainability, and graceful degradation
(explicit unknown or partial results instead of fabricated certainty).

## 3. Decisions register (as handed off)

| Decision | Position | Status |
|---|---|---|
| Project form | Hybrid classification + evidence-assisted claim verification | Finalised concept |
| Frontend | React + Tailwind CSS + Vite | Selected |
| Backend | Python + FastAPI + Uvicorn + Pydantic | Selected |
| Database | PostgreSQL (pgAdmin for administration) | Selected |
| Classical representation | TF-IDF | Selected |
| Classical algorithms | LR, RF, XGBoost; Linear SVM optional | Partially locked → *see status note* |
| Transformer candidates | DeBERTa-v3 and ModernBERT, same protocol | Test then lock |
| Dataset | Cleaned dataset exists (cleaned for classical ML) | Inspect before reuse |
| Splits | 70/15/15 proposed | → *existing splits kept (ADR 0005)* |
| Model selection | Macro-F1 plus Fake-class recall | Selected |
| Sequence length | From token-length distribution and compute | Open |
| Training environment | Google Colab GPU | Preferred |
| RAG sources | NewsAPI + Google Fact Check API + GDELT (+ official sources) | Architecture selection |
| Retrieval | BM25 + BGE-M3 dense + FAISS + RRF | Architecture selection |
| Reranking | bge-reranker-v2-m3 | Recommended; validate |
| NLI | DeBERTa-based NLI; Supported / Contradicted / Unknown | Dataset/model open |
| Fusion | Transparent weighted baseline first; then LR / XGBoost meta-models | Design direction |
| LLM | OpenAI API for claim extraction and grounded explanation | Exact model to confirm |
| Deployment | Docker + Docker Compose | Recommended |

## 4. End-to-end workflow

```
User → React (paste text / URL / PDF)
  → FastAPI (validation + orchestration)
  → Input extraction: text direct; URL via Trafilatura (BeautifulSoup fallback);
    PDF via PyMuPDF (Tesseract OCR for scans)
  → NLP preprocessing (spaCy + regex): clean text, sentences, entities, metadata
  → parallel branches:
      Classical ML (TF-IDF + classifiers)
      Transformer (fine-tuned DeBERTa-v3 / ModernBERT)
      Claim extraction (LLM) → evidence sources (NewsAPI / Fact Check / GDELT / official)
        → BM25 + BGE-M3/FAISS → RRF → BGE reranker
        → NLI verifier (Supported / Contradicted / Unknown)
  → Source credibility + auxiliary analysis
    (emotion, clickbait, bias, style, language, entity/date/number consistency)
  → Fusion engine (weighted baseline; compare learned meta-model)
  → Final label + calibrated confidence + evidence
  → Grounded LLM explanation (not a truth authority)
  → React results dashboard → PostgreSQL persistence
```

Dependencies are coordinated by the backend: retrieval needs claims, NLI needs
passages, fusion needs branch outputs, and the explanation needs the final
structured result.

## 5. Technology stack

| Layer | Technology | Guidance |
|---|---|---|
| Frontend | React, Vite, Tailwind | Input, upload, progress, results dashboard, evidence cards |
| Backend | FastAPI, Uvicorn, Pydantic | Orchestration and validation; no model logic in route handlers |
| Extraction | Trafilatura, BeautifulSoup, PyMuPDF, Tesseract | Keep source URL and page metadata |
| Preprocessing | spaCy, regex | Sentences, NER, normalisation |
| Classical ML | scikit-learn, TF-IDF | Persist vectorizer and model together |
| Transformer | PyTorch, Hugging Face | Save tokenizer, config, weights, training metadata |
| Retrieval | BM25, BGE-M3, FAISS, RRF | Keep source IDs, URLs and scores |
| Reranking | bge-reranker-v2-m3 | Rerank claim/passage pairs before NLI |
| NLI | DeBERTa-based NLI | Map labels carefully to Supported / Contradicted / Unknown |
| LLM | OpenAI API | Strict schemas, evidence-only context |
| Database | PostgreSQL + pgAdmin | pgAdmin is a GUI, not the engine |
| Cache (optional) | Redis | Repeated API and evidence lookups |
| Tracking | MLflow | Parameters, metrics, artifacts, versions |
| Testing / deployment | Pytest, Postman, Swagger, Docker Compose | Unit, integration and API tests |

## 6. Classical ML branch

Cleaned text → TF-IDF fitted on train only → each classifier trained on the same
split → tuned on validation → evaluated once on test → vectorizer, classifier,
label map and metrics saved. Handle class imbalance only after inspecting it,
and never oversample before splitting. Compare RF and XGBoost on sparse TF-IDF
empirically. Calibrate before presenting probabilities as confidence. The
outputs feed fusion and are not the final decision.

## 7. Transformer plan: DeBERTa-v3 vs ModernBERT

| Item | Requirement |
|---|---|
| Candidates | DeBERTa-v3-base, ModernBERT-base |
| Task | Binary article classification (Fake / Real) |
| Dataset | Inspect columns, labels, duplicates and cleaning effects before use |
| Split | Stratified, duplicate/group-aware |
| Environment | Colab GPU; record GPU type, memory, runtime, library versions |
| Metrics | Macro-F1 and Fake recall first; also per-class P/R/F1, accuracy, confusion matrix, ROC-AUC, calibration |
| Sequence length | Decided from tokenizer-based token lengths, not words or characters |
| Authorisation | No training until the owner approves dataset, split, max length, hyperparameters and run plan |

**Sequence length** is the maximum number of tokenizer tokens the model reads
for one example. Words can be split into several sub-word tokens. To choose it:
measure the token-length percentiles (median, 75th, 90th, 95th, 99th) with each
model's own tokenizer; check the truncation rate at candidate limits, each
model's context limit and GPU memory; use a common protocol where feasible,
documenting any difference; and decide between truncation, sliding windows or
chunk aggregation.

**Protocol to finalise before approval:** label map and balance, duplicate
checks, token-length report and max length, batch size, gradient accumulation,
learning rate, weight decay, epochs, warmup, scheduler, mixed precision,
early stopping, seeds, checkpoint-selection rule, the same split for both
candidates, and saving the tokenizer, weights, config, arguments, logs,
predictions and report.

## 8. RAG and claim-level verification

- **Claim extraction:** the LLM returns atomic, self-contained, verifiable claims
  in a strict JSON schema, preserving entities, dates, numbers and context. It
  never labels claims true or false.
- **Evidence:** Google Fact Check Tools (existing fact-checks), NewsAPI and
  GDELT (coverage), official and primary sources. Store publisher, URL,
  publication and retrieval times, title and passage provenance.
- **Retrieval:** BM25 (exact names, numbers, phrases) + BGE-M3/FAISS (semantic
  matches) → RRF (merges the two ranked lists without comparing their raw
  scores) → BGE reranker → passage selection with source diversity and
  duplicate control.
- **NLI:** claim/evidence pairs → entailment → Supported; contradiction →
  Contradicted; neutral, weak, missing or conflicting → Unknown. Validate the
  mapping for the chosen model. Similarity means "may be relevant"; NLI means
  "supports or contradicts". Neither proves truth on its own.

## 9. Credibility, auxiliary analysis and fusion

- **Source credibility:** transparent features (domain identity, ownership and
  transparency, editorial and contact information, historical reliability,
  agreement across independent sources). The formula is still to be validated.
- **Auxiliary signals:** emotion, clickbait, political bias, writing style,
  language ID, entity consistency. These are context, never truth labels.
- **Fusion:** start with an interpretable weighted baseline over calibrated
  classifier probabilities, the claim support/contradiction summary, evidence
  quality, credibility and low-weight auxiliary features. Compare LR and XGBoost
  meta-models once enough labelled end-to-end data exists. Version the formula
  or model.
- **LLM explanation:** uses only the structured outputs. It must not invent
  sources, quotes, URLs, scores or evidence, and returns schema-valid JSON.

## 10. Database and backend organisation

Suggested PostgreSQL entities: `articles`, `predictions`, `claims`, `evidence`,
`verification_results`, `source_profiles`, `analysis_results`,
`fusion_results`, `history_feedback_logs`.

Suggested backend modules: API routes, Pydantic schemas, extraction,
preprocessing, ml (classical, transformer), claims, rag, verification,
credibility, analysis, fusion, llm, db, cache, utils, plus models, tests,
migrations and Docker files. *The repository already uses
`backend/{ml,rag,nli,fusion,credibility,auxiliary,llm}`, and that layout is
kept.*

Route handlers validate input, call orchestration services and return
structured responses. They contain no training or retrieval logic.

## 11. API and frontend

Illustrative endpoints (not yet confirmed):

- `POST /api/v1/analyze/text`
- `POST /api/v1/analyze/url`
- `POST /api/v1/analyze/pdf`
- `GET /api/v1/analysis/{id}`
- `GET /api/v1/health`
- `GET /api/v1/models`

Dashboard: an input panel; the main result (Fake / Real / Insufficient Evidence,
separating classifier prediction from verification result); an evidence panel; a
side-by-side model analysis; a context panel with disclaimers; process status;
optional history. Responses use typed fields, explicit nulls and stable enums,
with no hard-coded example outcomes.

## 12. Evaluation

| Component | Metrics |
|---|---|
| Classical / transformer | Accuracy, per-class P/R/F1, Macro-F1, confusion matrix, ROC-AUC; Brier score and calibration for probabilities |
| Claim extraction | P/R/F1 on annotated claims, schema validity, hallucination checks |
| Retrieval | Recall@k, Precision@k, MRR, nDCG, source diversity, duplicate rate |
| NLI | Macro-F1, per-class P/R, confusion matrix |
| Credibility | Agreement with a documented benchmark, calibration, ablation |
| Fusion | End-to-end Macro-F1, Fake recall, calibration, error analysis, ablations |
| LLM explanation | Evidence correctness, groundedness, citation validity, human review |
| System | Latency, throughput, failures, cache hit rate, resource use |

Discipline: keep test untouched until selection is complete; use the same split
for both transformers; deduplicate before splitting; track the dataset hash,
code commit, seed, tokenizer, preprocessing, hyperparameters and checkpoint;
report per-class results; ablate RAG, NLI, credibility and auxiliary signals.

## 13. Roadmap (as handed off)

1. Repository and dataset audit, with a status report
2. Finalise split, token lengths and training configuration; get approval
3. Train and compare DeBERTa-v3 and ModernBERT
4. Consolidate classical baselines and inference loading
5. Claim extraction, evidence ingestion, retrieval, RRF, reranking, NLI as testable modules
6. Credibility and auxiliary signals
7. Transparent fusion, then learned fusion if data allows
8. Grounded LLM explanation and a stable JSON contract
9. Integrate FastAPI, PostgreSQL and React; end-to-end tests
10. Docker Compose and reproducible documentation

## 14. Open questions listed in the handoff

Dataset schema, labels, counts and balance; whether the cleaning harmed
transformer inputs; whether splits exist; token-length percentiles;
hyperparameters and compute limits; exact model IDs and revisions; the NLI
dataset/model and its label mapping; RAG API quotas and costs; which auxiliary
modules go into v1; fusion training data; and auth, data-retention and
deployment requirements.

*Progress:* the first four are answered by `docs/data/dataset_preparation_report.md`,
ADR 0005 and `docs/ml/transformer_data_audit.md`.

## 15. Working instructions

Inspect before writing replacement code. Preserve working code and decisions.
Audit before training, and wait for approval. Work incrementally with clear
interfaces. Define Pydantic contracts before integration. Separate training from
inference. Record every experiment. Be explicit about uncertainty. Never
fabricate results. Explain trade-offs plainly.

## 16. Glossary

| Term | Meaning |
|---|---|
| TF-IDF | Numeric text features weighting how informative each word is |
| Transformer encoder | Pretrained network that builds contextual representations of token sequences |
| Token / sequence length | Tokenizer unit; maximum tokens processed per example |
| Fine-tuning | Continued training of a pretrained model on project labels |
| RAG | Retrieving external information as supporting context |
| BM25 | Keyword-based retrieval ranking |
| Dense retrieval / BGE-M3 | Finds semantically related passages despite different wording |
| FAISS | Fast vector similarity search |
| RRF | Combines several ranked lists |
| Reranker | Re-scores a small candidate set for relevance |
| NLI | Whether a premise supports, contradicts or is neutral to a hypothesis |
| Calibration | Making stated confidence match observed accuracy |
| Macro-F1 | F1 averaged over classes with equal weight |
| Fake recall | Share of truly fake items identified as fake |
| Fusion / meta-model | Final layer combining module outputs |

## 17. Reference documents

*Fake News Detection_Final Tech-Stack and Workflow.pdf* (13-page workflow),
*Fake_News_Detection_Technology_Recommendation.docx* (technology blueprint), and
project discussions on the RAG handoff, frontend dashboard and transformer
training plan. Later decisions take precedence over older drafts.
