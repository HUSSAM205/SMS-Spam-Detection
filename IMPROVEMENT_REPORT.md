# SMS Spam Detection: Improvement, Repair and Feature Report

Scope: two audited bugs fixed, two approved features added (Prediction Explanation, Text Exploration), and two robustness analyses added (near-duplicates, modern phishing). The models, dataset, split, training pipeline and official results are unchanged. Every status below is backed by an executed test, a measured number or a real-browser run; anything not executed is marked NOT VERIFIED.

## A. Executive summary

| | |
|---|---|
| Original audit score | 8.5 / 10 (READY WITH MINOR FIXES) |
| Updated score | **9.0 / 10** (Section K) |
| Verdict | **READY** (Section L) |
| Tests | 236 pass (106 original + 130 new). The unmodified original files pass 105/106; the only failure is the intended tab-count change (4 → 5) |
| Retraining from scratch | reproduces every official metric exactly (NB acc 0.9910 / spam F1 0.9630; LR 0.9884 / 0.9524; McNemar p = 0.6875) |

## B. Repository understanding

**Execution path of one prediction (app):** `app.py` → `validate_input()` (new) → `SpamPredictor.predict()` → saved `Pipeline[SMSTextNormalizer → TF-IDF (FeatureUnion word (1,2) + char_wb) → classifier]` → P(spam) ≥ 0.5 → verdict. `SpamPredictor.explain()` (new) runs the same cleaning and the same pipeline and returns the additive decomposition.

| Stage | Module |
|---|---|
| Ingestion, validation (SHA-256, counts), de-duplication, stratified 85/15 split | `src/data_loader.py` |
| Normalisation (`<url> <email> <phone> <num>`) | `src/preprocessing.py` |
| 4 TF-IDF configurations, pipeline builder | `src/feature_extraction.py` |
| MultinomialNB / LogisticRegression + grids | `src/models.py` |
| CV grid search, selection, saving | `src/train.py` |
| Controlled identical-feature comparison, paired CV, OOF McNemar | `src/controlled_comparison.py` |
| Test evaluation, baseline, McNemar, figures, LR coefficients | `src/evaluate.py` |
| Genuine test errors (masked) | `src/error_analysis.py` |
| Inference + CLI (+ validation, explanation entry point) | `src/predict.py` |
| **New:** weights and exact explanations | `src/explain.py` |
| **New:** descriptive corpus statistics | `src/text_exploration.py` |
| **New:** near-duplicate robustness analysis | `src/near_duplicates.py` |
| **New:** modern phishing / URL probe | `src/robustness_probe.py` |
| Streamlit UI (5 tabs) | `app.py` |

Dependencies are unchanged (`requirements.txt` untouched). The charts use Altair, which is already a dependency of Streamlit. Verified with the pinned versions (scikit-learn 1.9.1, Streamlit 1.67.0, pandas 3.1.1, NumPy 2.4.6, SciPy 1.17.1) on Python 3.13 in an isolated virtual environment.

## C. Bugs fixed

| Issue | Root cause | Files modified | Solution | Verification |
|---|---|---|---|---|
| Long input silently dropped, old prediction shown | `st.text_area(max_chars=5000)`. Streamlit 1.67's front end (`useUpdateUiValue`) **ignores** any change whose length exceeds `maxChars`, so the box kept the old text and Detect re-classified it. A second path: editing the text after a detection kept showing the old verdict. | `app.py`, `src/predict.py` | Removed `max_chars`; added server-side `validate_input()` (empty → warning; more than 5,000 characters after trimming → error, no prediction); results stored together with the exact input and hidden when the text changes; character counter; the CLI/API truncation behaviour is unchanged | **Real browser (Chromium):** original app, after a 6,000-character paste the box still held the 82-character spam text and showed SPAM; fixed app holds all 6,000 characters, shows "This message is 5,999 characters long; the limit is 5,000…" and no verdict. 33 regression tests (0/1/160/5,000/5,001/20,000/250,000 characters, Unicode, emoji, whitespace, repeated and consecutive inputs). 7 of the new app tests fail on the original `app.py` |
| Performance tab showed LR features for NB | `app.py` always loaded `lr_top_features_word.png` | `app.py`, `src/explain.py` | Top 15 spam/ham features computed from the **selected** model's own pipeline (LR coefficients; NB log P(f\|spam) − log P(f\|ham)); cache key = model name + model-file timestamp; LR figures kept in an LR-only expander | Tests decode the chart data actually sent to the browser and compare it with each model's weights after switching LR → NB → LR → NB; browser run confirmed the headings |

Two smaller defects in new code were found and fixed by the new tests or the browser run: `length_histogram(bin_width=0)` was silently replaced by the default, and the explanation metrics were truncated in the narrow column (moved to full width). Several small charts collapsed under Streamlit's `autosize: fit`; they now use explicit heights.

## D. New features

### D1. Prediction explanation (Detect tab, collapsible)

- **Method:** exact additive decomposition of the log-odds. LR: x·w plus the intercept. NB: x·(log θ_spam − log θ_ham) plus the log prior ratio. The sum is checked against `decision_function` / `predict_joint_log_proba` for every explanation (error < 1e-9 on all 12 saved pipelines, i.e. all 4 feature configurations × 2 models, plus the matched pair).
- **UX:** verdict and probability, constant / spam-side / ham-side / total log-odds, highlighted message (red = spam, green = ham, hover for score), spam-indicator and ham-indicator tables (word, word pair, character n-gram), and a plain-language interpretation without causal claims.
- **Highlighting:** the normaliser is re-applied with character offsets and checked against `normalize_text`; contributions are shared between occurrences; `char_wb` n-grams are assigned to their word. If the mapping cannot be verified (e.g. `İ`), highlighting is switched off and only the tables are shown.
- **Tests (68):** exactness, prediction consistency (the explanation never changes P(spam)), only-active features, NB/LR spam/ham, model switching, empty feature vector (emoji only), unseen words (word vs char model), repeated words, char-only configuration, punctuation offsets, HTML escaping (`<script>` is escaped), invalid input, unsupported classifier, reproducibility, app integration.
- **Limitations:** associations, not causes; word colours are an approximation; NB contributions use TF-IDF values with a multinomial model (exact for the model, but NB was designed for counts).

### D2. Text Exploration tab

- Overview (counts and shares from the data, not hard-coded), word / bigram / trigram frequencies normalised per class (% of messages or per 1,000 tokens), a side-by-side comparison, distinctive terms (smoothed log2 document-frequency ratio, at least 5 messages), length in characters / words / model tokens (summary table and per-class normalised histogram), vocabulary (types, overlap, Jaccard, hapax, size-matched comparison).
- Scope selector: **training split by default**, full corpus or test split on request. Nothing is fitted; the data files are only read; caches are keyed on the file timestamps.
- **Tests (21):** counts against `dataset_stats.json` for all 3 scopes, toy-data frequencies, log-ratio formula, stop-word handling, n-grams, lengths, histogram normalisation, vocabulary identities, empty and invalid data, dataset not modified, chart data equal to the computed values, app controls.
- **Limitations:** word-level only (no word cloud: it would need a new dependency); stop-word list is sklearn's English list; descriptive only.

## E. Dataset and evaluation

- **Official evaluation (unchanged):** test set of 774 messages / 96 spam. NB acc 0.9910, spam P/R/F1 0.9785/0.9479/0.9630; LR 0.9884, 0.9677/0.9375/0.9524; McNemar p = 0.6875 (controlled and independent). Sources: `results/metrics/test_metrics.json`; reproduced by retraining.
- **Near-duplicates (additional):** char_wb (3,5) TF-IDF cosine against the training set at ≥ 0.80 flags 40/96 test spam and 6/678 ham. Both models are 100 % correct on these 46 messages. Without them: NB F1 0.9358 (−2.7 points), LR 0.9174 (−3.5 points). The audit's "31 spam, about −2 points" reproduces at word (1,2) ≥ 0.90 (NB −1.8, LR −2.3). Across the thresholds tested the drop is 1.3–4.7 points. NB stays ahead everywhere; McNemar is unaffected.
- **Limitations:** lexical similarity; the threshold is a judgement call (hence the sensitivity table); the filtered set is small and deliberately harder, so it is not an unbiased deployment estimate; near-duplicates inside the training set also inflate CV (not corrected; a group-aware re-split would change the official methodology).

## F. Test results

| Test category | Previous baseline | New result | Status |
|---|---:|---:|---|
| Original suite (current files) | 106 / 106 | 106 / 106 | PASS |
| Original suite (unmodified files) | 106 / 106 | 105 / 106 (only the intended 4 → 5 tab count fails) | PASS (expected) |
| Input validation + model-specific features | – | 33 / 33 | PASS |
| Prediction explanation | – | 68 / 68 | PASS |
| Near-duplicate analysis | – | 8 / 8 | PASS |
| Text exploration + phishing probe | – | 21 / 21 | PASS |
| **Total** | 106 | **236 / 236** (≈ 2 min) | PASS |
| Integration: artefacts load, both models predict, all 4 feature configurations available (12 pipelines exercised) | – | covered by the tests above | PASS |
| UI (Streamlit AppTest, all 5 tabs, model switch, scopes, controls) | 5 app tests | 25 app tests (5 original + 20 new) | PASS |
| Real browser (Chromium/Playwright): bug reproduction before/after, all tabs, explanation, model switch, no page or console errors | – | executed | PASS |
| Full retraining in an isolated copy | metrics reported | identical metrics, CV tables, selections, error analysis; probabilities ≤ 1e-9 apart | PASS |
| Notebook `notebooks/sms_spam_analysis.ipynb` | executed by the authors | not re-executed, not modified | NOT VERIFIED |
| Windows / other OS | – | only Linux run | NOT VERIFIED |

## G. Files

Modified: `app.py` (bug fixes, explanation, model-specific features, robustness section, Text exploration tab, How it works), `src/predict.py` (`validate_input`, `InputTooLongError`, `SpamPredictor.explain`; `clean_input` behaviour unchanged), `tests/test_prediction.py` (one assertion: tab labels instead of count 4), `README.md` (Sections 1, 5, 8.7–8.10, 11, 12, 14, 16, 18).

New: `src/explain.py`, `src/text_exploration.py`, `src/near_duplicates.py`, `src/robustness_probe.py`; `tests/test_input_validation_and_features.py`, `tests/test_explanations.py`, `tests/test_near_duplicates.py`, `tests/test_text_exploration.py`; `results/metrics/near_duplicate_robustness.json`, `near_duplicate_sensitivity.csv`, `near_duplicate_test_pairs.csv` (masked), `phishing_probe.csv`; `results/figures/near_duplicate_sensitivity.png`; this report.

Untouched: dataset, split, all models, all original result files and figures, training/evaluation code, notebook, `requirements.txt`.

## H. Remaining issues

- **Critical / high:** none known.
- **Medium:** bare short links (`bit.ly/x`) and unlisted TLDs (`.top`, `.ly`) are not mapped to `<url>`; fixing this needs retraining and a fresh evaluation. LR misses most modern phishing without contact cues (probe: 6/17 spam caught vs NB 13/17). Near-duplicates inflate CV as well as test scores.
- **Low:** `use_container_width` is deprecated in Streamlit (it works with the pinned 1.67; the new code follows the existing style for consistency); the notebook does not show the new features; NB probabilities are poorly calibrated.
- **Not verified:** notebook re-execution, Windows run, behaviour under other Streamlit versions.

## I. Feature inventory

| Feature | Original / New | Status | Evidence |
|---|---|---|---|
| Validation, SHA-256, de-duplication, stratified split | Original | PASS | `test_data.py`, retraining identical |
| Normalisation (URL / e-mail / phone / number) | Original | PASS (gap: bare short links) | `test_preprocessing.py`, probe |
| 4 TF-IDF configurations | Original | PASS | 8 training tests, 12 pipelines explained |
| Multinomial NB, Logistic Regression | Original | PASS | retraining, prediction tests |
| CV grid search, selection | Original | PASS | identical CV tables after retraining |
| Controlled comparison, paired CV, McNemar | Original | PASS | identical `matched_comparison.json`, p = 0.6875 |
| Confusion matrices, error analysis, LR coefficients | Original | PASS | tests and retraining |
| Detect tab (input, examples, second opinion, preprocessing view) | Original | PASS (fixed) | AppTest and browser |
| Long-input / stale-result handling | Fix | PASS | browser before/after, 33 tests |
| Model performance tab, model-specific features | Fix | PASS | chart-data tests, browser |
| Model comparison tab | Original | PASS | original app tests, browser |
| How it works tab | Updated | PASS | browser, AppTest |
| Prediction explanation | New | PASS | 68 tests, browser |
| Text exploration tab | New | PASS | 21 tests, browser |
| Near-duplicate robustness analysis | New | PASS | 8 tests |
| Modern phishing probe | New | PASS (qualitative) | reproducibility test |
| CLI `python -m src.predict` | Original | PASS (unchanged; truncates long input) | tests |

## J. Academic readiness

- **Text mining depth:** normalisation, word and character n-grams, TF-IDF, frequency and distinctiveness analysis, vocabulary statistics, near-duplicate detection with TF-IDF cosine.
- **ML methodology:** leakage-safe pipelines, a stratified hold-out, CV-only selection, a controlled comparison with identical features.
- **Statistical evaluation:** McNemar, paired fold analysis with honest caveats, sensitivity analysis for the near-duplicate threshold.
- **Explainability:** mathematically exact, model-specific, and checked against the model output.
- **Presentation:** the app demonstrates every component live.

## K. Scores (out of 10)

| Area | Score | Evidence |
|---|---:|---|
| 1. Technical implementation | 9.0 | modular pipelines, reproducible retraining, real bugs fixed at the root cause |
| 2. Text preprocessing | 8.0 | principled light normaliser kept inside the pipeline; bare short-link gap documented |
| 3. Feature extraction | 9.0 | 4 configurations, placeholder-safe char n-grams, verified identical vocabularies |
| 4. Machine learning | 8.5 | two well-tuned classic models; LR weak on modern phishing (documented) |
| 5. Evaluation methodology | 9.0 | controlled comparison, McNemar, near-duplicate sensitivity; CV near-duplicates and test reuse documented, not corrected |
| 6. Prediction explainability | 9.0 | exact decomposition for both models, tested on 12 pipelines; highlighting is an approximation |
| 7. Text exploration | 8.5 | class-normalised statistics, training-only default, tested against stored stats |
| 8. User interface | 8.5 | consistent design, collapsible extras, verified in a browser; dense on narrow screens |
| 9. Testing and reliability | 9.5 | 236 tests, including chart-data and browser checks |
| 10. Academic quality | 9.0 | unfavourable results reported, limitations explicit |
| **Overall** | **9.0** | |

## L. Final verdict

**READY.** Both mandatory bugs are fixed and verified in a real browser. Both approved features work and are tested. The official results are unchanged and reproducible from scratch. The weaknesses found (near-duplicate optimism, modern phishing, the bare short-link gap) are measured and documented rather than hidden. The remaining items are improvements, not defects that block presentation.

---

## Appendix 1: Suggested division for the five-member team

Adjust names to the actual contributions; this is a split of the material, not a record of who did what.

| # | Area | Owns (files) | Presents |
|---|---|---|---|
| 1 | Dataset, validation, preprocessing | `data_loader.py`, `preprocessing.py`, README §4, §7.1 | UCI data, de-duplication (415 removed), stratified split, placeholder normalisation and its short-link gap |
| 2 | Text mining and feature extraction | `feature_extraction.py`, `text_exploration.py`, Text exploration tab | TF-IDF, word vs char n-grams, frequency and distinctiveness analysis, vocabulary |
| 3 | Models and training | `models.py`, `train.py`, `controlled_comparison.py` | NB vs LR, grids, CV selection, controlled comparison |
| 4 | Evaluation, statistics, explainability | `evaluate.py`, `error_analysis.py`, `explain.py`, `near_duplicates.py` | Metrics, McNemar, error analysis, explanations, near-duplicate robustness |
| 5 | Application, integration, testing | `app.py`, `predict.py`, `robustness_probe.py`, `tests/` | Live demo, the two bug fixes, the phishing probe, 236 tests |

## Appendix 2: Likely instructor questions (with short answers)

1. **Why Naive Bayes?** A fast, strong baseline for sparse text; it learns per-class feature probabilities and works well with little data.
2. **Why Logistic Regression?** A discriminative linear model that handles correlated features (overlapping n-grams) and gives more usable probabilities; `class_weight` handles the imbalance.
3. **Why TF-IDF?** It down-weights words common to all messages and highlights distinctive ones; `sublinear_tf` damps repetition.
4. **Why word n-grams?** Bigrams capture phrases such as "to <num>" and "call <phone>" that single words miss.
5. **Why character n-grams?** They are robust to misspellings and obfuscation ("fr33") and give unseen words partial evidence. The explanation tab shows this with an unseen word.
6. **Why can the two models disagree?** Different inductive biases: LR relies on a few strong contact cues against a large negative intercept; NB adds up many moderate word cues (Section 8.10).
7. **Why is accuracy not enough?** Always-ham reaches 87.6 % accuracy and catches no spam.
8. **False positives vs false negatives?** An FP hides a real message (costly for the user); an FN lets spam through. Precision tracks FPs, recall tracks FNs.
9. **What does cross-validation do?** It estimates generalisation on the training data for model selection, without touching the test set.
10. **What does McNemar test?** Whether the two models' error rates differ on the same messages, using only the discordant pairs. p = 0.69 means no significant difference was detected, which is not proof of equivalence.
11. **What does the explanation show?** The exact share of the model's score from each feature present in this message. It shows association, not cause.
12. **What does Text exploration show?** How the classes differ in vocabulary, length and phrasing, on the training split, without touching the models.
13. **What is the near-duplicate issue?** 40 of 96 test spam are template copies of training spam. Without them F1 drops by about 3 points, so the official scores are optimistic for new campaigns.
14. **Main limitations?** 2011 English data, near-duplicates, modern phishing, text only, calibration (README §16).
15. **Why was the test set not cleaned of near-duplicates?** That would change the official protocol after seeing results. We report it as a separate, transparent analysis instead.
16. **Could you have tuned on the probe messages?** No. They are a qualitative probe; tuning on them would be test-set leakage and overfitting to 24 hand-picked messages.
