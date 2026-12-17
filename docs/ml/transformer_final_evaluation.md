# Transformer final evaluation (notebook 02): results

Date: 13 December 2026 · Notebook: `notebooks/02_transformer_final_eval_kaggle.ipynb`
· Model: W1 (ModernBERT-base, notebook 01w version 1) · Data: `tf-clean-1.1`
· Platform: Kaggle, Tesla T4. No training happens in notebook 02.

## 0. Integrity checks

- **Reproduction:** in-domain validation macro-F1 recomputed in notebook 02 is
  0.9817, identical to notebook 01w. Model, tokenizer and text handling match.
- **Package:** `model/inference.py` (the code the backend would use) reproduces
  the notebook's calibrated probabilities to within 0.003 on the 2026 claims.
- **Test split:** first use. Temperature and threshold were fitted on
  validation only.
- Scoring speed: 12,236 test texts in 64 s on the T4 (about 190 texts/s).

## 1. Calibration (validation only)

| | Value |
|---|---|
| Temperature T | **1.064** |
| NLL | 0.0524 → 0.0522 |
| ECE (validation) | 0.0027 → 0.0022 |
| Decision threshold | **0.40** (mean per-dataset validation F1 0.9697 at 0.5 → 0.9707) |

The model was already well calibrated on content like its training data; the
temperature changes probabilities very little. The threshold gain is marginal
(+0.001), so 0.5 and 0.4 give essentially the same in-domain results.

## 2. Test results

Macro-F1 at the 0.40 threshold with a bootstrap 95% interval (1,000
resamples); AUC, Brier and ECE on calibrated probabilities.

| Test set | n | Fake share | Macro-F1 | 95% CI | AUC | Fake recall | FPR | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| **All trained datasets, without fact-check rows** | 9,546 | 0.33 | **0.980** | 0.977–0.983 | 0.995 | 0.970 | 1.2% | 0.014 | 0.005 |
| ISOT (all rows) | 3,883 | 0.46 | 0.999 | 0.998–1.000 | 1.000 | 0.998 | 0.05% | 0.001 | 0.001 |
| IFND (all rows) | 5,502 | 0.32 | 0.973 | 0.969–0.978 | 0.993 | 0.967 | 1.9% | 0.019 | 0.005 |
| BharatGather (all rows) | 2,645 | 0.42 | 0.941 | 0.931–0.951 | 0.989 | 0.925 | 4.4% | 0.042 | 0.030 |
| **Fact-check slice, all datasets** | 2,567 | 0.64 | **0.918** | 0.907–0.929 | 0.958 | 0.918 | 6.8% | 0.064 | 0.051 |
| · BharatGather fact-checks | 1,396 | 0.35 | 0.917 | 0.901–0.931 | 0.983 | 0.903 | 6.5% | 0.054 | 0.038 |
| · IFND fact-checks | 1,008 | 0.99 | 0.818 | 0.665–0.908 | 0.990 | 0.995 | 33% (4 of 12) | 0.008 | 0.007 |
| Indian Fake News (diagnostic, never trained) | 206 | 0.82 | 0.142 | 0.100–0.179 | 0.089 | 0.000 | 10.5% | 0.829 | 0.832 |

Notes:

- The model never saw fact-check write-ups in training (decision D-series,
  ADR 0005), yet it scores 0.92 on them for BharatGather and IFND. The IFND
  fact-check F1 is driven by only 12 real items; its interval is wide.
- Indian Fake News stays inverted (AUC 0.09), as in every earlier run
  (finding F4: its labels call debunking articles "fake"). It remains a
  diagnostic, not a benchmark.
- LIAR has no rows in the test split.

## 3. Comparison with the classical models (same test datasets)

Classical figures from `docs/ml/classical_three_model_audit.md` (v2 robust;
thresholds LR 0.49, SVM 0.71, RF 0.37).

| Dataset | ModernBERT | Classical LR | Classical SVM | Classical RF |
|---|---|---|---|---|
| ISOT | **0.999** (AUC 1.000, Brier 0.001) | 0.984 (0.999, 0.016) | 0.963 | 0.982 |
| IFND | **0.973** (AUC 0.993, Brier 0.019) | 0.944 (0.983, 0.045) | 0.941 | 0.928 |
| BharatGather | **0.941** (AUC 0.989, Brier 0.042) | 0.905 (0.972, 0.068) | 0.902 | 0.757 |
| Indian Fake News | 0.142 (never trained) | **0.951** (trained) | 0.953 | 0.891 |
| Held-out dataset (macro-F1) | ISOT 0.50, IFND 0.43, BharatGather 0.42 | mean 0.54, worst 0.43 (v1) | mean 0.54, worst 0.43 | – |

Caveats on comparability: the classical models were trained on Indian Fake
News and the transformer was not; the transformer's test split drops 691
non-English rows (12,236 vs 12,357 records); the classical held-out figures
were measured on the held-out dataset's test split, the transformer's on its
train and validation rows (up to 10,000 texts).

**Reading:** on the three datasets both were trained on, ModernBERT is better
on every metric: macro-F1 +1.5 to +3.6 points, lower Brier (better
probabilities). On a dataset neither has seen, both drop to roughly 0.43–0.54;
the transformer is not better there.

## 4. Never-seen datasets: can a threshold fix them?

Using L1/L2 predictions from notebook 01w. Temperature and threshold fitted on
each run's own in-domain validation.

| Never-seen | Raw @0.5 | Calibrated @0.5 | Validation threshold | Best possible threshold (upper bound) | Brier raw → cal |
|---|---|---|---|---|---|
| ISOT (L1) | 0.501 | 0.501 | 0.57 → 0.483 | 0.05 → 0.716 | 0.361 → 0.306 |
| IFND (L2) | 0.426 | 0.426 | 0.29 → 0.321 | 0.95 → 0.602 | 0.484 → 0.426 |

The "best possible threshold" is chosen with the never-seen dataset's own
labels, so it is an upper bound, not an achievable result.

**Reading:** a threshold chosen on known sources makes things slightly
worse. The thresholds that would work are at **opposite extremes** (0.05 for
ISOT, 0.95 for IFND): ISOT articles all look "real" to the model (median
probability 0.05), IFND articles mostly look "fake" (median 0.75). No single
threshold, and no calibration fitted on known sources, can fix a shift whose
direction depends on the unseen source. Calibration does lower the Brier score
somewhat (fewer extreme wrong probabilities).

## 5. Contemporary 2026 claims (20 short items, Hardik's diagnostic)

| Model | Macro-F1 | False claims detected | False alarms |
|---|---|---|---|
| **ModernBERT @0.40** | **0.950** | **9/10** | 0/10 |
| ModernBERT @0.50 | 0.899 | 8/10 | 0/10 |
| Classical LR | 0.733 | 5/10 | 0/10 |
| Classical SVM | 0.670 | 4/10 | 0/10 |
| Classical RF | 0.700 | 7/10 | 3/10 |

All ten official-source (PIB) claims were scored real (probabilities
0.01–0.17). The five Full Fact items scored 0.78–0.996. The AP items were
mixed: 0.96, 0.86, 0.54, 0.44 (caught only at threshold 0.40), and 0.10
(missed: the oil-reserves claim).

**Caution:** 20 items is far too few for a conclusion (one item changes F1 by
about 0.05). The items that score highest describe media ("a video shows…",
"a photograph genuinely shows…"), which is the framing of debunked viral
content in the training data; the real items are Indian official-release
style, close to IFND's real articles. The model is most likely matching these
styles, not checking facts. The one factual-sounding false claim without such
framing (oil reserves) is missed.

## 6. Error examples (`reports/02_top_errors.csv`)

The most confident test errors repeat known patterns:
- **Question headlines** in IFND real news ("…planned to get married in
  November?", "LJP on way to quit Bihar NDA?") are scored fake with
  probability above 0.98, because question-style headlines are typical of
  IFND fake items.
- **Trigger words:** a real IFND headline about seized "fake currency notes"
  is scored fake.
- **Debunk framing:** a BharatGather real fact-check ("No, viral video
  doesn't show…") is scored fake.
- **Opinionated real reporting** (BharatGather) with strong language is
  scored fake.

## 7. Conclusions for the project

1. **Final transformer:** ModernBERT W1 with temperature 1.064 and threshold
   0.40, packaged in the 02 Kaggle output (`model/`: weights, tokenizer,
   `calibration.json`, `inference.py`).
2. **Headline numbers to report:** test macro-F1 **0.980** (95% CI
   0.977–0.983) on the trained datasets, better than the classical models on
   every shared dataset; **0.43–0.50** on never-seen datasets (classical
   about 0.54). Both must be stated together.
3. **Fusion:** use the calibrated probability (`prob_cal`) as an XGBoost
   feature. `scores/transformer_scores_validation.parquet` (fit) and
   `scores/transformer_scores_test.parquet` (evaluate) are ready, keyed by
   `uid`. Validation was also used for checkpoint selection and calibration,
   so fusion results on validation are slightly optimistic; report fusion on
   test.
4. **Verification:** never-seen sources need a different signal; no threshold
   fixes them. Evidence retrieval (RAG) and NLI remain essential, as in
   ADR 0006.
