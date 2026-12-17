# Transformer data audit (`tf-clean-1.0` → `tf-clean-1.1`)

Run: 2026-12-10, notebook `notebooks/00_transformer_data_prep.ipynb`
(Colab, CPU runtime). Environment: Python 3.13.18, transformers 4.57.6,
tokenizers 0.22.2, sentencepiece 0.2.3, scikit-learn 1.6.1. Source: verified
prepared splits from repo commit `13c2b24`. **No model was trained.**

Full machine-readable output is on the project Drive at
`reports/00_audit_report.md` and `reports/00_results.json`.

## 1. Data that went into the transformer dataset

| Dataset | Train | Validation | Test | Fake % | Median words |
|---|---:|---:|---:|---:|---:|
| ISOT | 31,062 | 3,883 | 3,883 | 46.1 | 375 |
| IFND | 44,014 | 5,502 | 5,502 | 32.3 | 12 |
| BharatGather | 7,619 | 848 | 2,749 | 39.7 (test 41.1) | 73 |
| Indian Fake News | 1,783 | 223 | 223 | 83.1 | 420 |
| LIAR (true / false / pants-fire) | 4,483 | — | — | 62.7 | 16 |
| **Total** | **88,961** | **10,456** | **12,357** | | |

One ISOT training document was empty after cleaning and was dropped.

The datasets differ in kind: IFND items are headlines (about 12 words), LIAR
items are one-sentence claims, ISOT and Indian Fake News are full articles,
and BharatGather is in between.

## 2. What the cleaning removed

Share of training documents in which each rule fired, by class:

| Dataset | Class | URL | Wire tag | Image credit | Tweet signature | Outlet name | Framing words* |
|---|---|---:|---:|---:|---:|---:|---:|
| ISOT | real | 0.3 | **99.2** | 0.0 | 0.0 | 23.7 | 1.6 |
| ISOT | fake | **23.7** | 0.2 | **43.8** | 3.9 | 9.3 | 5.1 |
| Indian Fake News | real | 5.3 | 0.0 | 0.0 | 0.0 | 0.7 | 0.7 |
| Indian Fake News | fake | **40.0** | 1.5 | 4.7 | **38.0** | **19.9** | **85.4** |
| IFND | real | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |
| IFND | fake | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | **46.0** |
| BharatGather | real | 0.6 | 0.1 | 0.1 | 0.0 | 5.6 | **30.6** |
| BharatGather | fake | 0.0 | 0.1 | 0.1 | 0.0 | 0.8 | 15.5 |

\*Framing words are removed only in the `text_noframing` variant.

The cleaning did remove real one-class markers. For example, `(Reuters)`
appears in 99.2% of real ISOT documents and 0.2% of fake ones.

## 3. Shortcut probes

These are validation macro-F1 scores, with training capped at 15k per dataset.

- `lead6` is a tiny model that sees only the **first 6 words**.
- `full` is TF-IDF + logistic regression on the whole text.

| Dataset | lead6 raw | lead6 cleaned | lead6 no-framing | full raw | full cleaned | full no-framing |
|---|---:|---:|---:|---:|---:|---:|
| ISOT | 0.982 | 0.981 | 0.981 | 0.986 | 0.980 | 0.980 |
| IFND | 0.945 | 0.945 | 0.927 | 0.953 | 0.953 | 0.931 |
| Indian Fake News | 0.883 | 0.883 | 0.883 | 0.984 | 0.984 | 0.984 |
| BharatGather | 0.700 | 0.700 | 0.695 | 0.921 | 0.917 | 0.918 |

The most predictive words in the cleaned text (full probe) were:

| Dataset | Words pointing to real | Words pointing to fake |
|---|---|---|
| ISOT | said, washington, weekday names, minister, republican | video, via, just, watch, gop, hillary, obama, you |
| IFND | says, sc, centre, covid, court, govt, **`ûa`, `ûas`** | fact, fake, check, did, viral, shared, falsely, photo |
| Indian Fake News | said, saturday, sunday, officials, district | video, boom, viral, fake, claim, facebook, shared, tweet |
| BharatGather | **false, assertion, misleading, debunked, hence** | allegedly, shocking, reportedly, outrage, widely |

## 4. Findings

**F1. Cleaning removes surface markers but not the shortcut itself.**
The scores barely moved after cleaning. In ISOT the first six words still
predict the label with 0.98 macro-F1. Real and fake ISOT articles come from
different outlets with different conventions: headline casing ("CAUGHT ON
VIDEO!"), vocabulary, topics and time periods. A transformer will reach about
99% on ISOT's own test split, and that number does not mean it can verify news.

**F2. A leftover dateline: `tf-clean-1.0` keeps the city.**
In ISOT the title and body are stored together, so the dateline is not at the
start of the text. The tag `(Reuters) -` is removed, but the capitalised city
remains, e.g. "…Hispanics **WASHINGTON** For a Republican…". That is still a
real-only marker. Fix proposed for `tf-clean-1.1`: also remove capitalised
place names directly before a wire tag.

**F3. Encoding damage in IFND real items.**
The tokens `ûa` and `ûas` (garbled curly quotes) are among the strongest
"real" words. Damaged encoding appears mostly in one class, so it is a
shortcut. Fix proposed for `tf-clean-1.1`: repair the encoding damage (or
remove it if it can't be repaired) before training.

**F4. The datasets label fact-check articles in opposite ways (most important).**

- **IFND** and **Indian Fake News**: fact-check write-ups ("Fact check: viral
  video falsely…", BOOM articles) are labelled **fake**. The label describes the
  claim being checked.
- **BharatGather**: debunking write-ups ("the assertion is false… hence
  misleading… debunked") are labelled **real**, and sensational fabricated
  stories are labelled fake. The label describes the article itself.

The same writing style therefore carries opposite labels depending on the
dataset. Trained together, the model either learns which dataset a text came
from, or gets mixed signals that hurt it on all of them.

**F5. Language: effectively English.**
ISOT, IFND, Indian Fake News and LIAR are entirely Latin-script.
BharatGather is 96.0% English, 2.8% Hindi and 0.8% Telugu (about 400
documents). DeBERTa-v3-base and ModernBERT-base are English-only models.

**F6. Token lengths.**
These are DeBERTa-v3 tokens on cleaned train + validation text. ModernBERT
counts are 5–20% higher.

| Dataset | Median | 95th pct | > 256 | > 512 |
|---|---:|---:|---:|---:|
| IFND | 18 | 34 | 0% | 0% |
| LIAR | 21 | 40 | 0% | 0% |
| BharatGather | 92 | 211 | 3.7% | 1.0% |
| ISOT | 446 | 1,068 | 75.8% | 37.3% |
| Indian Fake News | 528 | 1,052 | 92.1% | 53.2% |

Short items (about 55% of training data) fit easily. A 512-token limit still
cuts about 37% of ISOT and 53% of Indian Fake News. Most of the signal is
early in the text (see the lead6 probes), so keeping the start of each document,
or keeping the start plus the end, loses little.

**F7. Class balance differs by dataset.**
The share of fake items ranges from 32% (IFND) to 83% (Indian Fake News).
Training should balance by dataset and by class rather than pool everything
equally.

## 5. Decisions taken after the v1.0 audit

| # | Issue | Decision (11 Dec 2026) |
|---|---|---|
| 1 | Leftover dateline city (F2), garbled characters (F3) | Fixed in `tf-clean-1.1` |
| 2 | Fact-check label conflict (F4) | Fact-check write-ups are removed from train and validation in all datasets and kept in test as a separate `factcheck_slice`. Indian Fake News becomes evaluation-only |
| 3 | Non-English documents (F5) | English, Latin-script documents only (see section 7) |
| 4 | Sequence length (F6) | 512 tokens, keeping the start and end of long documents (training configuration) |
| 5 | Sampling (F1, F7) | Dataset- and class-balanced; a fresh balanced sample each epoch for the full run |
| 6 | Success criteria | Fixed scorecard weighted towards never-seen-dataset results (training configuration) |

## 6. Results of `tf-clean-1.1` (notebook `00b`, 2026-12-11)

Environment: Python 3.13.18, ftfy 6.3.1, scikit-learn 1.6.1. Drive report:
`reports/00b_audit_report.md`.

### Changes

- **Dateline city:** a new `wire_city` rule removes a capitalised place before a
  wire tag (`WASHINGTON (Reuters) -`, `SAN JUAN, Puerto Rico (Reuters) -`). It
  fired on 92.4% of real ISOT training documents and 0.1% of fake ones. Sample
  texts confirm no leftover city.
- **Garbled characters:** `ftfy` repair, then the leftover `Û…` sequences are
  replaced with an apostrophe. Affected IFND real items dropped from 6.5% to 0%.
- **Fact-check flagging:** a rule checks the title and the first 40 words for
  fact-check language ("fact check", "falsely", "debunk", "misleading", "viral
  video/claim", "is false", "no evidence", "the claim", "assertion" …).
- **English only:** 691 documents were dropped: 652 from BharatGather (Hindi,
  Telugu, Kannada, Hinglish, or mixed script), 152 from Indian Fake News (mixed
  script), and 1 from IFND. 415 were labelled real and 276 fake.
- **Separate fields:** title and body are stored separately, alongside the
  combined text, so headline dropout can be applied during training.

### Fact-check flag rates (train split)

| Dataset | Real flagged | Fake flagged |
|---|---:|---:|
| IFND | 0.4% | 55.1% |
| BharatGather | 52.9% | 39.5% |
| Indian Fake News | 1.0% | 44.0% |
| ISOT | 0.6% | 3.3% |
| LIAR | 0.1% | 0.6% |

Manual review of the samples:

- **IFND:** high precision. Flags fall almost only on fact-check headlines.
- **Misses:** some fact-checks are not caught (e.g. "Don't believe this FAKE
  picture … here's the truth"), and IFND's fake class still leans on "fake",
  "viral" and "truth".
- **False alarms:** a small number of ordinary news items are flagged because
  of words like "rumors" and "busted" (about 100–150 ISOT items). This is
  accepted as a known limitation; tuning the rule further was not worth the time.

### Final training pool

| Dataset | Train before | Train after | Validation after | Fake % (train) |
|---|---:|---:|---:|---:|
| ISOT | 31,063 | 30,488 | 3,808 | 45.4 |
| IFND | 44,014 | 36,081 | 4,464 | 17.7 |
| BharatGather | 7,619 | 3,797 | 410 | 46.8 |
| LIAR (endpoints) | 4,483 | 4,464 | — | 62.6 |
| **Total** | **87,179** | **74,830** | **8,682** | |

Indian Fake News is evaluation-only: 1,664 train, 207 validation and 206 test
records, all of which serve as a never-seen dataset. The test split has 12,236
records, of which 2,567 are in the fact-check slice. Removing fact-checks
lowered IFND's fake share from 32% to 18%, and class weights correct for this.

### Shortcut probes after v1.1 (validation macro-F1)

| Dataset | lead6 v1.0 → v1.1 | full v1.0 → v1.1 |
|---|---|---|
| ISOT | 0.981 → 0.983 | 0.980 → 0.979 |
| IFND | 0.945 → 0.911 | 0.953 → 0.907 |
| BharatGather | 0.700 → 0.776 | 0.917 → 0.933 |

IFND became harder to solve from surface cues, as intended. ISOT is unchanged:
its shortcut is writing style (headline casing, vocabulary such as "said" and
weekday names vs "video", "watch", "just"), and cleaning cannot remove style. The
BharatGather real class still uses explanatory wording ("assertion", "hence",
"identified"), because its remaining real items are partly fact-check-like
articles that the rule did not catch. The never-seen-dataset evaluation measures
how much the transformers rely on these residual signals.

## 7. Why the transformers are English-only, and what multilingual support would need

**Why not now**

- DeBERTa-v3-base and ModernBERT-base were pretrained on English. Their
  tokenizers break Hindi, Telugu or Kannada text into fragments, so the model
  cannot use it meaningfully.
- Only 691 non-English documents exist across the usable datasets (under 1%):
  too few to learn from, and enough to add noise or a script-based shortcut.
- The one large multilingual source, BharatFakeNewsKosh, has unverified labels
  and conflicts with IFND.
- No multilingual test set exists, so performance in other languages could not
  be measured. The repository design notes this
  (`docs/architecture/system_design.md`: multilingual performance cannot be
  inferred from English benchmarks).

**What it would take**

1. **Data:** verified, labelled examples in each target language, including
   code-mixed Hinglish and transliterated (Latin-script) Hindi, with the same
   label meaning as the English data.
2. **Model:** a multilingual or Indic encoder, such as mDeBERTa-v3-base,
   XLM-RoBERTa or MuRIL (Indic-focused), fine-tuned and evaluated with the same
   protocol.
3. **Routing:** language identification at input (planned as an auxiliary
   module). English goes to the English classifier, supported languages go to
   the multilingual one, and anything else gets an explicit "unsupported
   language" result instead of a guess.
4. **Evaluation:** separate test sets and reported metrics per language and
   for code-mixed text.

**How it fits later**

It can be added as a separate classifier behind the language router, without
changing the English pipeline. The retrieval side already uses BGE-M3, which
is multilingual, so evidence retrieval can support other languages earlier
than classification can.

## 8. Artifacts on Drive

- `data/transformer/tf-clean-1.1/{train,validation,test}.parquet` and `dataset_config.json` (v1.0 superseded)
- `models/tokenizers/deberta_v3_base/`, `models/tokenizers/modernbert_base/`
- `reports/00_audit_report.md`, `00_results.json`, `00_log.md` (v1.0); `reports/00b_audit_report.md`, `00b_results.json`, `00b_log.md` (v1.1)
