# SMS Spam Detection Using Machine Learning

**CMP4507 Text Mining - Term Project**
Team: Ahmed Sulaiman (2358412), Hussam Aburahmah (2357138), Abdalkarim K. A. Alhaddad (2355017), Ibrahim Yousef (2358862), Abdelrahan Dader (2353572)

A reproducible text-classification system that labels English SMS messages as **spam** or **ham** (normal) using TF-IDF features with **Multinomial Naive Bayes** (baseline) and **Logistic Regression**. It includes a tuned and evaluated pipeline, saved models, the error analysis, per-message **prediction explanations**, a descriptive **text exploration** of the corpus, a near-duplicate **robustness check**, automated tests and a **Streamlit** demo app.

---

## 1. Project overview

| | |
|---|---|
| Task | Binary text classification (spam vs ham) |
| Data | UCI SMS Spam Collection, 5,574 messages; 5,159 after de-duplication |
| Features | TF-IDF: word unigrams, word uni+bigrams, character n-grams, word + character |
| Models | Multinomial Naive Bayes (baseline), Logistic Regression |
| Validation | Stratified 15 % hold-out test set + stratified 5-fold CV on the remaining 85 % |
| Selection metric | Cross-validated **spam F1-score** |
| Comparisons | (A) **controlled**: both models on *identical* TF-IDF settings (answers the research question); (B) **independently optimised**: each model's own best settings (deployed models) |
| Explainability | exact per-message feature contributions for both models (Section 8.7) |
| Text exploration | class balance, word / n-gram frequencies, distinctive terms, length and vocabulary (Section 8.8) |
| Robustness | near-duplicate analysis of the test set (Section 8.9) and a modern-phishing probe (Section 8.10) |
| Demo | `streamlit run app.py` |

## 2. Problem statement

Spam SMS messages carry unwanted adverts, scams and misleading offers. They waste users' time and can cause financial harm. Spam is the **minority class** (~13 %), so a useful filter must catch as much spam as possible without flagging normal messages. Accuracy alone is misleading here: a model that never predicts spam already scores about 87 %.

## 3. Research objectives

1. **Primary:** Does Logistic Regression achieve a higher **spam F1-score** and **spam recall** than Multinomial Naive Bayes when both use the **same TF-IDF features** and the same data splits?
2. **Secondary:** Do **character n-grams** improve the detection of unusual spam spellings such as "FR33" or "txt"?

## 4. Dataset and attribution

**SMS Spam Collection v.1**, by Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, https://doi.org/10.24432/C5CC84, licensed under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/). We use the data as supplied and credit its creators. The original `readme` is kept in `data/raw/`.

- Source: `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` (official UCI archive, downloaded by `src/data_loader.py`; provenance and SHA-256 in `data/raw/SOURCE.json`).
- File `SMSSpamCollection`: one message per line, `label<TAB>text`, UTF-8. SHA-256 `7d039a24…c239d`; the hash is checked in the tests.

All statistics below were computed from the downloaded file (`results/metrics/dataset_stats.json`):

| Stage | Messages | Ham | Spam | Spam % |
|---|---:|---:|---:|---:|
| Raw UCI file | 5,574 | 4,827 | 747 | 13.40 |
| After de-duplication | 5,159 | 4,517 | 642 | 12.44 |
| Training / CV (85 %) | 4,385 | 3,839 | 546 | 12.45 |
| Hold-out test (15 %) | 774 | 678 | 96 | 12.40 |

Validation checks: label set = {ham, spam}; 0 missing or empty messages; 0 malformed lines; counts match the published 4,827 / 747.

**Duplicates removed before splitting: 415.** That is 403 exact duplicates plus 12 messages that differ only in capitalisation or whitespace (310 ham, 105 spam). No text occurs with both labels. The final split has **0 overlapping texts** between training and test, which is asserted in code and in the tests.

![Class distribution](results/figures/class_distribution.png)

## 5. Project architecture

```
sms_spam_detection/
├── app.py                       Streamlit application (loads saved models only)
├── README.md / requirements.txt / pytest.ini / .gitignore
├── data/
│   ├── raw/                     official UCI file, readme, SOURCE.json (provenance)
│   └── processed/               train.csv, test.csv (de-duplicated, stratified split)
├── notebooks/
│   └── sms_spam_analysis.ipynb  executed walkthrough of the whole experiment
├── src/
│   ├── config.py                paths, seed (42), constants
│   ├── data_loader.py           download, validation, de-duplication, stratified split
│   ├── preprocessing.py         text normaliser (sklearn transformer)
│   ├── feature_extraction.py    TF-IDF configurations + pipeline builder
│   ├── models.py                classifiers + hyper-parameter grids
│   ├── train.py                 CV grid search, selection, saving (+ runs the controlled comparison,
│   │                            evaluate & error analysis)
│   ├── controlled_comparison.py controlled NB vs LR comparison on IDENTICAL TF-IDF settings (CV only)
│   ├── evaluate.py              test-set evaluation (independent + controlled), baseline, figures, LR coefficients
│   ├── error_analysis.py        genuine test-set errors with masked text and cues
│   ├── predict.py               SpamPredictor class, input validation + command-line interface
│   ├── explain.py               model-specific feature weights + exact per-message explanations
│   ├── text_exploration.py      descriptive corpus statistics for the Text exploration tab
│   ├── near_duplicates.py       ADDITIONAL near-duplicate robustness analysis of the test set
│   └── robustness_probe.py      small hand-written modern-phishing / URL probe
├── models/
│   ├── naive_bayes/             model.joblib + metadata.json (final NB pipeline)
│   ├── logistic_regression/     model.joblib + metadata.json (final LR pipeline)
│   ├── matched/                 controlled-comparison pipelines (identical features for NB and LR)
│   └── cv_best/                 CV-best pipeline for each model x feature configuration
├── results/
│   ├── figures/                 all plots (PNG)
│   ├── metrics/                 CV tables, test metrics, selection, top features, logs
│   ├── error_analysis.csv
│   └── model_comparison.csv
├── docs/
│   └── IMPROVEMENT_REPORT.md    revision report: fixes, new features, verification, team guide
└── tests/                       pytest suite (data, preprocessing, training, prediction, app,
                                 input validation, explanations, near-duplicates, text exploration)
```

## 6. Technologies

Python 3.11, scikit-learn 1.9, pandas 3.1, NumPy 2.4, SciPy 1.17 (McNemar / paired t-test), joblib, matplotlib, Streamlit 1.67, pytest. Exact versions are pinned in `requirements.txt`.

## 7. Methodology

```
raw file ─► validate ─► remove duplicates ─► stratified split (seed 42)
                                               ├─ 85 % training ─► stratified 5-fold CV (same folds everywhere)
                                               │                   Pipeline[normalise ─► TF-IDF ─► classifier]
                                               │   (B) independent: each model tunes features + own params
                                               │   (A) controlled : 8 fixed shared feature settings, each model
                                               │                    tunes only its own params; shared setting
                                               │                    chosen by CV ─► refit on all 85 %
                                               └─ 15 % test ───────► final evaluation of (A) and (B); never used
                                                                     for any selection (history: Section 15)
```

### 7.1 Preprocessing (`src/preprocessing.py`)

The normaliser is intentionally light. It does the following:

- lowercases the text;
- replaces e-mail addresses with `<email>` and URLs (`http…`, `www.…`, bare domains such as `cashbin.co.uk`) with `<url>`;
- replaces phone numbers with `<phone>` (7 or more digits, optionally separated by spaces or hyphens, optional `+`);
- replaces stand-alone numbers (including decimals and times) with `<num>`;
- collapses whitespace and turns missing or non-string input into a safe string.

It deliberately **keeps** punctuation (`!!!`, `...`), currency symbols (`£`), SMS abbreviations (`txt`, `ur`) and letter-digit mixtures (`fr33`, `2nite`, `150p`, `w1n`). Numbers glued to letters are not replaced, so these obfuscation cues survive for the character n-grams. No stop words are removed and no stemming is applied.

The normaliser is stateless. It still runs **inside** the scikit-learn `Pipeline`, so training, cross-validation, test evaluation and the app all apply exactly the same transformation.

### 7.2 Feature extraction (`src/feature_extraction.py`)

All configurations use `TfidfVectorizer(sublinear_tf=True)`. They are fitted inside the pipeline, so the vocabulary and IDF weights come from the **training folds only**.

| Config | Description | Tuned in CV |
|---|---|---|
| `word_unigram` | word unigrams; token pattern keeps placeholders, `£ $ €` and 1-letter SMS words | - |
| `word_bigram` | word unigrams + bigrams (1, 2) | - |
| `char_ngram` | character n-grams within word boundaries (`char_wb`), `min_df=2` | n-gram range ∈ {(2,4), (3,5), (2,5)} |
| `word_char` | `word_bigram` ⊕ `char_ngram` (FeatureUnion) | char range ∈ {(2,4), (3,5), (2,5)} |

For the character vectorizer, each placeholder is collapsed to a single symbol (e.g. `<phone>` → `Ⓟ`). Without this, the letters of the placeholder (`one`, `hone`, `<ph`) would create character n-grams that collide with real words such as "phone" or "someone".

### 7.3 Models (`src/models.py`)

| Model | Grid (selection by CV spam F1) |
|---|---|
| `MultinomialNB` | `alpha` ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0} |
| `LogisticRegression` (liblinear) | `C` ∈ {0.1, 0.3, 1, 3, 10, 30, 100} × `class_weight` ∈ {None, "balanced"} |

### 7.4 Training and validation strategy (`src/train.py`)

1. De-duplicate, then make a stratified 15 % hold-out test set (`random_state=42`).
2. **(B) Independently optimised models.** On the 85 % training part, run `GridSearchCV` with `StratifiedKFold(5, shuffle=True, random_state=42)` for each of the 2 models × 4 feature configurations. Every pair uses the **same folds**. The scorers are spam F1 (refit metric), precision, recall and accuracy. For the character configurations the char n-gram range is tuned **together with** the model's own hyper-parameters.
3. Pick each model's final configuration (features + hyper-parameters) by mean CV spam F1 (ties: higher recall), refit it on all training data and save it with joblib (`models/<model>/`). These are the models used by the app and the CLI.
4. **(A) Controlled comparison** (`src/controlled_comparison.py`, Section 7.5).
5. Evaluate both sets of models on the test set. The test set plays no part in any selection: every feature setting and hyper-parameter was chosen by training-set cross-validation only.

**Important:** independent optimisation lets each model choose its own character n-gram range. In our run both chose the word + char family, but **not the same settings**: Naive Bayes chose char_wb **(2,4)** and Logistic Regression chose char_wb **(2,5)**. All other preprocessing and TF-IDF parameters are the same; this one parameter differs, so the vectorizers are not identical. The independently optimised pair therefore does **not** answer the research question on its own; that is what the controlled comparison is for.

### 7.5 Controlled comparison with identical TF-IDF features (`src/controlled_comparison.py`)

- **Shared feature settings.** Every concrete setting is listed with its n-gram ranges fixed: word (1,1); word (1,2); char_wb (2,4), (3,5), (2,5); word (1,2) + char_wb (2,4), (3,5), (2,5). That makes 8 settings.
- **Same features, own hyper-parameters.** For each setting, both classifiers get *exactly* the same normaliser and vectorizer parameters and the same 5 CV folds. Each tunes only its own hyper-parameters: NB `alpha`; LR `C` and `class_weight`.
- **Choosing one shared setting (training data only).** The rule treats both models symmetrically: the highest **mean of the two models' CV spam F1**, then mean CV recall, then listing order. The test set is not used. **Selected: word (1,2) + char_wb (2,4)** (mean CV F1 0.9617; ranking in `results/metrics/controlled_setting_ranking.csv`).
- **Paired analysis (descriptive).** For every setting we report the mean scores, the fold-by-fold LR − NB differences and how many of the 5 folds each model wins (`results/metrics/cv_paired_lr_vs_nb.csv`; each row compares models that use identical features). The CSV also stores paired t-test p-values, but we treat them only as rough indicators. With 5 folds the test has very little power, and the folds share most of their training data, so the scores are not independent. For the shared setting, pooled out-of-fold predictions on all 4,385 training messages give an exact McNemar test.
- **Verification.** Both refitted pipelines are saved in `models/matched/`. The code compares all 51 preprocessing and TF-IDF parameters, plus the learned vocabulary (62,409 features), and stops with an error if anything differs. The tests and the evaluation step repeat this check.

### 7.6 Evaluation metrics (`src/evaluate.py`)

Accuracy, spam precision, spam recall, spam F1 and the confusion matrix for each model. Also reported: the **always-ham** baseline, an exact **McNemar** test on the paired test predictions, and descriptive paired fold-wise comparisons (mean difference and fold wins) for the CV results. Independently optimised and controlled results are stored separately (`comparison` column in `results/model_comparison.csv`; separate sections in `test_metrics.json`).

## 8. Results

### 8.1 Controlled comparison: cross-validation with identical features (training set only)

Both models use exactly the same TF-IDF setting in every row. Values are the mean over 5 folds. Differences are LR − NB, paired over the same folds. "Fold wins" counts in how many of the 5 folds LR is higher / NB is higher / the two are tied.

| Feature setting (both models) | NB spam F1 | LR spam F1 | LR − NB F1 | F1 fold wins LR / NB / tie | NB recall | LR recall | LR − NB recall | Recall fold wins LR / NB / tie | NB α | LR C, weight |
|---|---:|---:|---:|:---:|---:|---:|---:|:---:|---|---|
| Word (1,1) | 0.9435 | 0.9636 | +0.0201 | 5 / 0 / 0 | 0.9029 | 0.9469 | +0.0440 | 5 / 0 / 0 | 0.03 | 30, balanced |
| Word (1,2) | 0.9565 | 0.9579 | +0.0014 | 2 / 3 / 0 | 0.9285 | 0.9396 | +0.0110 | 3 / 2 / 0 | 0.03 | 100, balanced |
| Char_wb (2,4) | 0.9480 | 0.9616 | +0.0135 | 4 / 1 / 0 | 0.9212 | 0.9414 | +0.0202 | 4 / 1 / 0 | 0.03 | 30, balanced |
| Char_wb (3,5) | 0.9370 | 0.9538 | +0.0168 | 5 / 0 / 0 | 0.9139 | 0.9286 | +0.0146 | 4 / 1 / 0 | 0.01 | 100, balanced |
| Char_wb (2,5) | 0.9447 | 0.9587 | +0.0140 | 5 / 0 / 0 | 0.9231 | 0.9359 | +0.0128 | 3 / 1 / 1 | 0.01 | 100, balanced |
| **Word (1,2) + char_wb (2,4)** ← shared | **0.9599 ± 0.0140** | **0.9635 ± 0.0039** | **+0.0036** | **2 / 3 / 0** | **0.9414** | **0.9432** | **+0.0018** | **1 / 1 / 3** | 0.03 | 30, balanced |
| Word (1,2) + char_wb (3,5) | 0.9526 | 0.9635 | +0.0109 | 4 / 1 / 0 | 0.9377 | 0.9432 | +0.0055 | 2 / 1 / 2 | 0.03 | 30, balanced |
| Word (1,2) + char_wb (2,5) | 0.9563 | 0.9643 | +0.0080 | 2 / 3 / 0 | 0.9395 | 0.9414 | +0.0018 | 1 / 2 / 2 | 0.03 | 100, balanced |

**Fold-level scores on the shared setting** and, for contrast, on word unigrams:

| Setting | Metric | Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---:|---:|---:|---:|---:|
| Word (1,2) + char_wb (2,4) | spam F1 | NB | 0.9674 | 0.9524 | 0.9720 | 0.9358 | 0.9720 |
| | | LR | 0.9630 | 0.9569 | 0.9626 | 0.9674 | 0.9674 |
| | | LR − NB | −0.0045 | +0.0046 | −0.0093 | +0.0317 | −0.0045 |
| | spam recall | NB | 0.9541 | 0.9174 | 0.9541 | 0.9358 | 0.9455 |
| | | LR | 0.9541 | 0.9174 | 0.9450 | 0.9541 | 0.9455 |
| | | LR − NB | 0 | 0 | −0.0092 | +0.0183 | 0 |
| Word (1,1) | spam F1 | NB | 0.9474 | 0.9320 | 0.9519 | 0.9390 | 0.9474 |
| | | LR | 0.9585 | 0.9569 | 0.9671 | 0.9770 | 0.9585 |
| | spam recall | NB | 0.9083 | 0.8807 | 0.9083 | 0.9174 | 0.9000 |
| | | LR | 0.9541 | 0.9174 | 0.9450 | 0.9725 | 0.9455 |

LR's mean advantage on the shared setting (+0.0036 F1) depends on a single fold. LR wins folds 2 and 4 and NB wins folds 1, 3 and 5. Without fold 4 (+0.0317), the mean F1 difference would be −0.0034, in NB's favour. Each validation fold has only about 109 spam messages, so one message moves recall by about 0.009 (differences are computed from unrounded scores).

Pooled **out-of-fold** predictions on all 4,385 training messages give NB spam F1 0.9599 / recall 0.9414 and LR 0.9635 / 0.9432. Only 24 messages are classified differently by the two models: 14 that only LR gets right and 10 that only NB gets right (exact McNemar p = 0.54, so no significant difference was detected).

Paired t-test p-values for every setting are stored in `results/metrics/cv_paired_lr_vs_nb.csv`. We do not base conclusions on them: 5 folds give very little power, and CV folds share most of their training data, which breaks the test's independence assumption.

![Controlled CV comparison](results/figures/controlled_comparison_cv.png)

### 8.2 Controlled comparison: unseen test set (774 messages, 96 spam)

Shared setting **word (1,2) + char_wb (2,4)**. The two saved pipelines have identical preprocessing and TF-IDF parameters (all 51 checked) and the same 62,409-feature vocabulary.

| Model | Tuned hyper-parameters | Accuracy | Spam precision | Spam recall | Spam F1 | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-ham baseline | - | 0.8760 | 0.0000 | 0.0000 | 0.0000 | 678 | 0 | 96 | 0 |
| Multinomial Naive Bayes | α = 0.03 | **0.9910** | **0.9785** | **0.9479** | **0.9630** | 676 | 2 | 5 | 91 |
| Logistic Regression | C = 30, balanced | 0.9884 | 0.9677 | 0.9375 | 0.9524 | 675 | 3 | 6 | 90 |

Exact McNemar test: 2 messages only LR got right and 4 only NB got right, **p = 0.69**. No statistically significant difference was detected. This does not show that the two models are equivalent: 6 discordant messages are too few to detect small differences.

| Naive Bayes (controlled) | Logistic Regression (controlled) |
|---|---|
| ![](results/figures/confusion_matrix_controlled_naive_bayes.png) | ![](results/figures/confusion_matrix_controlled_logistic_regression.png) |

![Controlled test metrics](results/figures/controlled_test_metrics.png)

**Note on identical numbers.** The controlled NB happens to be the same model as the independently optimised NB, because NB's own best setting was the shared one. The controlled LR is a **different** model from the independently optimised LR: char (2,4) with C = 30, instead of char (2,5) with C = 100. Its spam probabilities differ by up to 0.13. Still, on all 774 test messages it predicts the same label as the independent LR. So its test metrics are identical, which we checked message by message (`results/metrics/test_predictions.csv`, columns `pred_*` and `pred_controlled_*`).

### 8.3 Independently optimised models (each with its own feature setting)

These are the models used by the app. They show how good each algorithm can get, but their vectorizers differ (char range), so this is **not** a controlled comparison.

| Model | Features (actual) | Best hyper-parameters | CV spam F1 | CV recall | CV precision |
|---|---|---|---:|---:|---:|
| Naive Bayes | word unigram | α=0.03 | 0.9435 ± 0.0071 | 0.9029 | 0.9882 |
| Logistic Regression | word unigram | C=30, balanced | 0.9636 ± 0.0076 | 0.9469 | 0.9814 |
| Naive Bayes | word uni+bigram | α=0.03 | 0.9565 ± 0.0137 | 0.9285 | 0.9863 |
| Logistic Regression | word uni+bigram | C=100, balanced | 0.9579 ± 0.0057 | 0.9396 | 0.9775 |
| Naive Bayes | char_wb, range tuned → (2,4) | α=0.03 | 0.9480 ± 0.0127 | 0.9212 | 0.9770 |
| Logistic Regression | char_wb, range tuned → (2,4) | C=30, balanced | 0.9616 ± 0.0051 | 0.9414 | 0.9831 |
| **Naive Bayes** | **word (1,2) + char_wb (2,4)** | α=0.03 | **0.9599 ± 0.0140** | 0.9414 | 0.9795 |
| **Logistic Regression** | **word (1,2) + char_wb (2,5)** | C=100, balanced | **0.9643 ± 0.0068** | 0.9414 | 0.9886 |

Test set (final deployed models):

| Model | Features (actual) | Accuracy | Spam precision | Spam recall | Spam F1 | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-ham baseline | - | 0.8760 | 0.0000 | 0.0000 | 0.0000 | 678 | 0 | 96 | 0 |
| Multinomial Naive Bayes | word (1,2) + char_wb (2,4) | **0.9910** | **0.9785** | **0.9479** | **0.9630** | 676 | 2 | 5 | 91 |
| Logistic Regression | word (1,2) + char_wb **(2,5)** | 0.9884 | 0.9677 | 0.9375 | 0.9524 | 675 | 3 | 6 | 90 |

McNemar LR vs NB: 2 vs 4 discordant messages, p = 0.69 (no statistically significant difference detected). The "balanced" class weight was selected for Logistic Regression in every configuration. It trades a little precision for higher spam recall. All tables are also in `results/model_comparison.csv` and `results/metrics/results_table.md`.

| Naive Bayes | Logistic Regression |
|---|---|
| ![](results/figures/confusion_matrix_naive_bayes.png) | ![](results/figures/confusion_matrix_logistic_regression.png) |

![Independent CV comparison](results/figures/model_comparison_cv.png)

**Why the always-ham baseline reaches ~87 % accuracy.** It predicts ham for every message, so it is correct on every ham message and wrong on every spam message. Its accuracy equals the ham share: 86.6 % on the raw file and 87.6 % on our test set. Yet it detects **zero** spam (recall = precision = F1 = 0). Both trained models beat it by only about 11-12 accuracy points, but they go from 0 to roughly 0.95 spam F1. Spam-specific metrics show the real difference.

### 8.4 Answer to the primary research question

**Question:** Does Logistic Regression outperform Naive Bayes in spam F1 and spam recall when both use identical TF-IDF features? The answer below is based on the controlled comparison (8.1, 8.2).

- **Cross-validation, identical features (descriptive):** LR's mean spam F1 **and** mean spam recall are higher than NB's in **all 8** feature settings. The size and consistency of the gap depend on the features:
  - **Word unigrams:** largest gap (F1 +0.020, recall +0.044), and LR is higher in all 5 folds for both metrics.
  - **Character-only settings:** gaps of +0.013 to +0.017 F1; LR is higher in 4-5 of 5 folds.
  - **Word + character settings, including the shared one:** small gaps. On the shared setting the gaps are +0.0036 F1 and +0.0018 recall. NB wins 3 of 5 folds on F1, recall is tied in 3 folds, and the F1 gap depends on a single fold (Section 8.1).
  - Pooled out-of-fold predictions on the shared setting: **no statistically significant difference was detected** (McNemar p = 0.54).
- **Hold-out test set, identical features:** Naive Bayes is marginally ahead: F1 0.963 vs 0.952 and recall 0.948 vs 0.938. That is one more spam caught and one fewer false alarm. **No statistically significant difference was detected** (McNemar p = 0.69; only 6 messages are classified differently).
- **Conclusion:** The hypothesis is **only partly supported**.
  - In cross-validation, LR's advantage points the same way in every setting. It is large and appears in every fold only with simple word-unigram features. We do not claim significance from paired t-tests over 5 CV folds (see 8.1).
  - With the best shared representation (word + character n-grams), no statistically significant difference between the two algorithms was detected, either in CV or on the test set, and on the test set NB is slightly ahead.
  - **Not detecting a difference does not show that the models are equivalent.** With 96 test spam messages and 6 discordant test messages, only large differences could be detected. A real difference of about one percentage point could easily go unnoticed. Showing equivalence would need a pre-defined margin and a formal equivalence test, which we did not do.
  - We therefore do **not** claim that LR outperforms NB on our test data, and we do not claim that the two are equally good.
  - LR's practical advantages are steadier fold-to-fold performance (CV F1 sd 0.0039 vs 0.0140 on the shared setting) and less extreme, more usable probabilities (Section 9).
- The **independently optimised** models (8.3) show the same picture: LR is better in CV (0.9643 vs 0.9599) and NB is better on the test set. They are reported separately because their character ranges differ.

### 8.5 Answer to the secondary research question (character n-grams)

- **Overall CV spam F1:** character n-grams **alone** do not beat the best word representation (LR 0.9616 vs 0.9636 unigram; NB 0.9480 vs 0.9565 bigram). **Adding** them to word uni+bigrams gives each model's best configuration (independent tuning: NB 0.9565 → 0.9599 with char (2,4); LR 0.9579 → 0.9643 with char (2,5)). The controlled table (8.1) shows the gain depends on the range for NB. For LR, all three word + char settings beat word (1,2) (0.9635-0.9643). For NB only char (2,4) does (0.9599 vs 0.9565); (2,5) is equal (0.9563) and (3,5) is worse (0.9526).
- **Unusual spellings:** we used out-of-fold predictions on the training set (`results/metrics/unusual_spelling_oof.csv`), splitting spam into messages with letter-digit tokens such as *fr33, 2nite, 150p* (336 of 546 training spam) and messages without them:

| Model | Features | Spam recall: with unusual spellings | Spam recall: without | All spam |
|---|---|---:|---:|---:|
| Naive Bayes | word uni+bigram | 0.9613 | 0.8762 | 0.9286 |
| Naive Bayes | word (1,2) + char_wb (2,4) | **0.9732** | **0.8905** | **0.9414** |
| Logistic Regression | word uni+bigram | 0.9732 | 0.8857 | 0.9396 |
| Logistic Regression | word (1,2) + char_wb (2,5) | **0.9762** | 0.8857 | 0.9414 |

  Character n-grams help **Naive Bayes** noticeably: 4 fewer missed unusual-spelling spams and 3 fewer others, for +1.3 points of recall overall. They help **Logistic Regression** only marginally (1 more unusual-spelling spam caught). Messages with unusual spellings are actually the *easier* spam (recall ≥ 0.96 for every model). The hard cases are spam messages written in ordinary language (see Section 9). **Conclusion:** character n-grams are a useful complement to word features (best CV F1 for both models, and a clear recall gain for NB), but they are not a large improvement on their own. The out-of-fold analysis reuses the CV folds that selected the hyper-parameters, so absolute values are slightly optimistic; the comparison between configurations is like-for-like.

### 8.6 Model interpretability (Logistic Regression coefficients)

The features come from the **trained** models (`results/metrics/lr_top_features.csv`). Positive coefficients push towards spam, negative ones towards ham.

- **Word-level LR (uni+bigram), top spam features:** `<phone>`, `<url>`, `to <num>` (e.g. "text WIN to 80082"), `£`, `text`, `txt`, `£ <num>`, `call <phone>`, `free`, `reply`, `150p`, `your`, `call`, `stop`.
- **Top ham features:** `i`, `my`, `me`, `your call`, `that`, `gt`, `lt`, `work`, `lt gt`, `ok`, `he`, `then`, `but`, `k`, `its`.
- The final (independently optimised) word + char_wb (2,5) LR ranks the same cues highest (`<phone>`, `<url>`, `to <num>`, `£`, `call <phone>`, `txt`). It adds character n-grams around the placeholders, plus `xt` (from *txt/text*) for spam and `..`, `...`, `:)`, ` i ` for ham.

**What this shows.** Spam is recognised mainly by *calls to action with contact details and prices*: phone numbers, short codes ("to <num>"), links, £ amounts, and the words *txt/text/reply/call/free/stop*. *150p* is a premium-rate price. Ham is recognised by *first-person, conversational language* (*i, me, my, he, ok, k, then, but*), informal punctuation (ellipses, emoticons), and the HTML-escape artefacts `&lt;#&gt;` (`lt`, `gt`) that occur in the NUS ham corpus. That last cue is a dataset artefact, not a general property of ham. It shows the model learns collection-specific signals too.

![Top word features](results/figures/lr_top_features_word.png)

### 8.7 Prediction explanations (per message, `src/explain.py`)

The **Detect** tab has a collapsible *Why this prediction?* section. It explains the prediction of the **selected** model for the **current** message, computed from the same saved pipeline that made the prediction.

Both classifiers are linear in the TF-IDF features on the log-odds scale, so a prediction decomposes **exactly** into one term per active feature plus a constant:

| Model | Contribution of feature *j* | Constant |
|---|---|---|
| Logistic Regression | x_j · w_j (TF-IDF value × coefficient) | intercept |
| Multinomial Naive Bayes | x_j · [log P(j \| spam) − log P(j \| ham)] (from `feature_log_prob_`) | log P(spam) − log P(ham) |

The constant plus all contributions equals the model's own log-odds (`decision_function` for LR, `predict_joint_log_proba` for NB). This is checked for every explanation (error < 1e-9 in the tests on all 12 saved pipelines), so an explanation can never contradict its prediction. Features with x_j = 0 contribute nothing, so the explanation lists only features that occur in the message. It is a per-message decomposition, not a global ranking.

The section shows the predicted class and probability; the constant, spam-side, ham-side and total log-odds; the message with words highlighted (red = towards spam, green = towards ham); tables of the top **spam indicators** and **ham indicators** with feature type (word, word pair, character n-gram), TF-IDF value and contribution; and a short plain-language interpretation.

Implementation details and limits:

- **Highlighting:** the normaliser is re-applied with character offsets, so every normalised word maps back to its span in the original text (punctuation and repeated words included). Each feature's contribution is shared equally between its occurrences: a bigram is split between its two words, and a `char_wb` n-gram belongs to the word it was extracted from (it never crosses whitespace). Word colours are therefore an *approximation*; the tables are exact. If the mapping cannot be verified (e.g. characters whose lowercase form has a different length, such as `İ`), highlighting is switched off and only the tables are shown.
- **Unseen words:** a word-only model gives an unseen word no influence (listed as *not in the vocabulary*); a character-n-gram model can still score it through known sub-word patterns.
- **No known features:** if nothing in the message is in the vocabulary (e.g. only emojis), the app says the prediction rests on the constant term alone.
- Contributions are learned statistical associations from the 2011 training data. They do not prove *why* a message is spam, and two models can weigh the same words differently.

The **Model performance** tab now shows the global top-15 spam and ham features *of the selected model* (LR coefficients or NB log-probability ratios), read from that model's own pipeline. Previously it always showed the Logistic Regression figure (Section 18).

### 8.8 Text exploration (descriptive, `src/text_exploration.py`)

The **Text exploration** tab describes the corpus. It uses the models' own tokenisation (`normalize_text` + the word token pattern), but fits no model vectorizer and never changes the data. By default it analyses the **training split only**; the full de-duplicated corpus or the test split can be selected. Main observations on the training split (4,385 messages, 546 spam):

- **Frequencies are normalised per class** (% of the class's messages containing a term, or occurrences per 1,000 tokens), because spam is only 12.5 % of the messages. The most common spam terms are `<num>` (81 % of spam messages), `<phone>` (57 %), `£` (34 %), `free` (23 %), `<url>` and `txt` (19 % each). Among ham, the most frequent non-stop-words are SMS-speak and contraction fragments (`u`, `s`, `m`, `t`, `ok`, `just`).
- **Most class-distinctive terms** (smoothed log2 ratio of document frequencies, at least 5 messages): spam `claim`, `prize`, `150p`, `<phone>`, `guaranteed`; ham `gt`, `lt`, `lor`, `da`, `ü`, `later`. `lt`/`gt` are HTML-escape artefacts of the ham source.
- **Length:** spam is longer and less variable: median 148 vs 53 characters, 25 vs 11 words. Spam fills the SMS limit with an offer and contact details.
- **Vocabulary:** 7,363 distinct tokens; 974 shared, 1,102 only in spam, 5,287 only in ham (Jaccard 0.13). Ham's larger vocabulary mostly reflects having 7× more messages. With equal numbers of messages (546 each), spam uses 2,076 distinct tokens vs 1,906 for ham.

Results are cached per scope and setting. The cache key includes the data files' modification times, so a regenerated split is never shown stale.

### 8.9 Additional robustness analysis: near-duplicate test messages (`src/near_duplicates.py`)

**The official evaluation above is unchanged.** This is a separate, additional check, written to separate files (`results/metrics/near_duplicate_*.{json,csv}`, `results/figures/near_duplicate_sensitivity.png`).

*Why.* De-duplication removes messages that are identical after case-folding and whitespace normalisation. Spam campaigns, however, reuse **templates**: the same text with a different phone number, short code, amount or claim code. Such near-copies survive de-duplication and can be split between training and test.

*Method.* For each test message we find its most similar **training** message using the cosine similarity of char_wb (3,5)-gram TF-IDF vectors of the normalised text. The similarity vectorizer is fitted on training texts only and has nothing to do with the models. Test messages with similarity ≥ **0.80** are called near-duplicates. The threshold was chosen by reading pairs: from 0.85 upward, nearly all pairs were the same template; between 0.75 and 0.85 the spam pairs were still template variants, and the ham pairs were short stock phrases ("Ok c ü then" / "Ok. C u then"). The metrics are then recomputed from the **saved official test predictions** without these messages. No model is refitted.

*Findings.* **40 of the 96 test spam** and 6 of the 678 test ham have a near-copy in the training set (all 46 neighbours have the same label). Both models classify **all 46 near-duplicates correctly**; every one of their test errors is on a message without a near-copy.

| Model (deployed) | Test subset | Spam | Spam precision | Spam recall | Spam F1 | FN | FP |
|---|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | official full test set | 96 | 0.9785 | 0.9479 | **0.9630** | 5 | 2 |
| Naive Bayes | without near-duplicates | 56 | 0.9623 | 0.9107 | **0.9358** | 5 | 2 |
| Logistic Regression | official full test set | 96 | 0.9677 | 0.9375 | **0.9524** | 6 | 3 |
| Logistic Regression | without near-duplicates | 56 | 0.9434 | 0.8929 | **0.9174** | 6 | 3 |

The controlled-comparison models give the same numbers (identical test predictions; Section 8.2).

*The count depends on the method and threshold* (`results/metrics/near_duplicate_sensitivity.csv`):

| Similarity | Threshold | Test spam flagged | NB spam F1 without them | LR spam F1 without them |
|---|---:|---:|---:|---:|
| char_wb (3,5) | 0.70 | 47 | 0.9263 | 0.9053 |
| char_wb (3,5) | **0.80** (primary) | **40** | **0.9358** | **0.9174** |
| char_wb (3,5) | 0.90 | 34 | 0.9421 | 0.9256 |
| char_wb (3,5) | 0.95 | 24 | 0.9504 | 0.9362 |
| word (1,2) | 0.90 | 31 | 0.9449 | 0.9291 |

The earlier audit's figure of "31 of 96" spam near-copies and a drop of about two F1 points corresponds to the word (1,2) ≥ 0.90 row. There is no single "true" count.

![Near-duplicate sensitivity](results/figures/near_duplicate_sensitivity.png)

*Interpretation.* The official test scores are **optimistic for genuinely new spam**. Without template copies, spam F1 is 2.7 (NB) and 3.5 (LR) points lower at the primary threshold, and between 1.3 and 4.7 points lower across the thresholds tested. The drop does not come from new errors: the same 5-9 errors now sit among fewer, harder messages. The comparison between the models does not change: NB stays ahead at every threshold, and the McNemar test is unaffected because all discordant messages are among the remaining ones.

*Limitations.* (1) Similarity is lexical: paraphrased campaigns are not found, and unrelated short ham phrases can look "near-duplicate". (2) The threshold is a judgement call, hence the sensitivity table. (3) The filtered set is small (56 spam; one message ≈ 1.8 recall points) and deliberately harder, so it is **not** an unbiased estimate of real-world performance. Do not read the drop as the expected deployment gap. (4) The training set also contains near-duplicates, so the cross-validation scores are similarly optimistic; this was not corrected. A group-aware split (templates kept on one side) followed by retraining would address this, but it would change the official methodology and was out of scope.

### 8.10 Modern phishing and URL probe (`src/robustness_probe.py`)

We wrote 24 short messages for this check: 17 spam-like and 7 legitimate controls that share the same surface pattern. They are not taken from the dataset, phone numbers use the Ofcom drama range, and all links are invented. We ran both deployed models on them unchanged (`results/metrics/phishing_probe.csv`). *Uncertain* = P(spam) between 0.35 and 0.65.

| Test category | Naive Bayes | Logistic Regression | Observations |
|---|---|---|---|
| Shortened URL with `https://` (spam; ham control) | spam ✓ 1.00; ham ✓ | spam ✓ 0.90; ham ✓ | `https://bit.ly/…` becomes `<url>`, a strong spam cue |
| Bare `bit.ly/…` (2 spam; ham control) | 2/2 ✓; ham ✓ | 0/2 (0.47 uncertain, 0.10); ham ✓ | **Preprocessing gap:** bare `bit.ly` is not mapped to `<url>` (`.ly` is not in the TLD list). LR's P(spam) for the same text drops from 0.90 to 0.47 |
| Suspicious URL, unlisted TLD `.top` (bare / https) | ✗ 0.04 / ✗ 0.01 | ✗ 0.17 / ✗ 0.31 | Delivery-scam wording is rare in 2011 data; even `<url>` is not enough |
| Suspicious URL, listed TLD `.com` | ✓ 0.99 | ✓ 0.84 | |
| Modern phishing wording (3 spam; ham control) | tax refund ✓; "Hi Mum, new number" ✗ 0.00; OTP scam uncertain ✓ 0.55; ham ✓ | ✓ 0.98; ✗ 0.00; uncertain ✓ 0.61; ham ✓ | The "Hi Mum" scam reads exactly like ham; neither model catches it |
| Unusual spelling / numeric substitution (2 spam) | 2/2 ✓ (0.67, 0.99) | 0/2 (0.15, 0.02) | NB uses char n-grams such as `33`, `ratu`; LR's spam evidence is too small to beat its intercept |
| Currency patterns (2 spam; ham control) | ✓ uncertain 0.62, ✓ 1.00; ham ✓ | ✗ uncertain 0.45, ✓ 0.83; ham ✓ | `$`/`€` amounts are rarer than `£` in the data |
| Urgent language (spam; ham control) | ✓ 0.94; ham ✓ | ✗ uncertain 0.45; ham ✓ | |
| Mixed numbers and words (spam; ham control) | ✓; ham ✓ | ✓; ham ✓ | Classic 2011 style ("Txt WIN… 4 ur chance 2 win") is easy |
| Unseen vocabulary (crypto/NFT, Netflix billing; ham control) | ✗ 0.09, ✓ 0.97; ham ✓ | ✗ uncertain 0.36, ✗ uncertain 0.38; ham ✓ | |
| **Total** | **13/17 spam, 7/7 ham** | **6/17 spam, 7/7 ham** | |

*Why the models differ* (using the explanations of Section 8.7). LR has a large negative intercept (−6.56) and reaches the spam side mainly through a few strong "contact" cues (`<phone>`, `<url>`, `£`, `to <num>`). When those are missing, its many small positive weights do not overcome the intercept. NB starts from a milder prior (−1.95) and adds up many moderately spam-associated words (`alert`, `verify`, `delivered`, `final notice`) and sub-word patterns. This agrees with the earlier audit that LR misses modern phishing and bare bit.ly links that NB catches. It does **not** mean NB detects phishing: NB missed 4 of the 17, including the most realistic ones, and its probabilities are poorly calibrated.

*Limits.* 24 hand-written messages are a qualitative probe, not a sample. They show failure modes but cannot estimate detection rates, and we did not change any model, weight or preprocessing rule because of them. Changing the URL pattern to cover bare short links would change the official models' input, so it needs retraining and a fresh evaluation; we recommend it as future work. The system does no live URL or reputation checks and is not a phishing detector.

## 9. Error analysis

`results/error_analysis.csv` lists **every** test-set error of both final (independently optimised) models. The controlled-comparison models make exactly the same test-set predictions, which we checked message by message (Section 8.2), so the same list applies to them. Only the controlled LR's P(spam) values differ. The list has 16 rows covering 13 distinct messages (NB: 5 FN + 2 FP; LR: 6 FN + 3 FP). Each row has the actual and predicted label, P(spam), the confidence in the prediction, whether the other model also failed, the message (phone numbers and e-mails masked), and a rule-based "possible reason". Below are the 13 distinct errors with our manual interpretation:

| # | Actual → predicted | Model(s), P(spam) | Message (masked, shortened) | Likely cause |
|---|---|---|---|---|
| 1 | spam → ham | NB 0.000, LR 0.012 | "Sorry I missed your call let's talk when you have the time. I'm on [PHONE]" | Written like a personal message; "your call", "I", "sorry" are strong ham cues. Only the number is a spam cue. |
| 2 | spam → ham | NB 0.000, LR 0.039 | "Hi this is Amy, we will be sending you a free phone number in a couple of days…" | Conversational spam, no price, link or short code |
| 3 | spam → ham | NB 0.000, LR 0.141 | "Guess who am I?This is the first time I created a web page WWW.ASJESUS.COM…" | Friendly, first-person wording outweighs the URL |
| 4 | spam → ham | NB 0.002, LR 0.366 | "Babe: U want me dont u baby! Im nasty… Txt XXX SLO(4msgs)" | Adult spam imitating a chat; SMS-speak ("u", "4") is common in ham as well |
| 5 | spam → ham | NB 0.000, LR 0.396 | "thesmszone.com lets you send free anonymous and masked messages..im sending this…" | Ambiguous: reads like a user *talking about* a service; ham-style ".." |
| 6 | spam → ham | LR 0.290 (NB correct) | "Cashbin.co.uk (Get lots of cash this weekend!) … biggest and best EVER cash give away!!" | Promotional, but long, with "Dear Welcome to the weekend" style text; LR is borderline |
| 7 | ham → spam | NB 0.999 | "Unlimited texts. Limited minutes." | Legitimate message about a phone plan; "texts"/"unlimited" are typical tariff-spam words |
| 8 | ham → spam | NB 0.926 | "Dont you have message offer" | Promotional vocabulary ("offer", "message") in a legitimate question |
| 9 | ham → spam | LR 0.755 | "Glad to see your reply." | Very short; "reply" and "your" are spam-weighted words |
| 10 | ham → spam | LR 0.547 | "Please protect yourself from e-threats. SIB never asks for sensitive information like Passwords, ATM/SMS PIN…" | A legitimate bank security notice is impersonal and broadcast-style, like spam |
| 11 | ham → spam | LR 0.544 | "Your daily text from me – a favour this time" | "Your daily text" resembles subscription-service spam |

(LR also missed #1-#5. All 5 NB false negatives are also missed by LR, so these are genuinely hard examples.)

**Patterns:**

- **Spam that resembles ordinary conversation** (#1-#5): no price, short code or "txt/claim" call to action, first-person friendly wording. This is the main failure mode for both models.
- **Promotional or service language in legitimate messages** (#7, #8, #10, #11): words like *texts, offer, reply, your* or a broadcast tone make ham look like marketing.
- **Ambiguous / very short messages** (#8, #9): too few tokens for reliable evidence.
- **Unusual spelling** contributes in #4 (*u, 4, dont, Im*), but here the SMS-speak is shared with ham, so it does not help.
- **Confidence:** NB's errors are made with extreme probabilities (0.000-0.002 for missed spam, 0.93-0.999 for false alarms). Most of LR's errors are closer to the threshold: 5 of its 9 errors have P(spam) between 0.29 and 0.76. NB's probabilities are poorly calibrated, while LR's are more informative for a review queue or a tuned threshold.

## 10. Installation

Requires **Python 3.11+**.

```powershell
cd sms_spam_detection
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 11. Training the models (full reproducible experiment)

```powershell
python -m src.train
```

This command does the following:

1. Downloads and validates the dataset (if `data/raw/SMSSpamCollection` is missing), de-duplicates it and splits it.
2. Runs the independent CV grid searches (about 70 s on a laptop) and the controlled identical-feature comparison (about 75 s).
3. Saves both sets of models.
4. Evaluates them on the test set and writes the figures, tables and error analysis.

Individual steps: `python -m src.data_loader`, `python -m src.evaluate`, `python -m src.error_analysis`. The run log is in `results/metrics/training_log.txt`.

Additional analyses (they read the saved models/predictions and write only their own files):

```powershell
python -m src.near_duplicates      # Section 8.9 -> results/metrics/near_duplicate_*.json/csv + figure
python -m src.robustness_probe     # Section 8.10 -> results/metrics/phishing_probe.csv
```

**Reproducibility checks performed:**
- A second full run with the same seed produced byte-identical CV tables, selections, test predictions, metrics and error analysis.
- **Re-verified in this revision (Section 18):** a full retraining from scratch in a separate copy of the project (Linux, Python 3.13, the pinned package versions) reproduced every CV table, selection, test metric, the McNemar p = 0.6875 and the error analysis exactly. The only differences were floating-point noise in saved probabilities (≤ 1e-9), in LR coefficients (≤ 3e-6) and the display order of two pairs of exactly tied features in `lr_top_features.csv`. The shipped models were not overwritten.
- The full run after adding the controlled comparison reproduced every earlier independently optimised output exactly: CV tables, test predictions and error analysis. Re-running the same code gives identical numbers, so a rerun is not a new evaluation.

Command-line prediction:

```powershell
python -m src.predict "WINNER!! Claim your FREE prize, txt WIN to 80082"
python -m src.predict --model naive_bayes "are we still meeting at 6?"
```

## 12. Running the Streamlit application

```powershell
streamlit run app.py
```

Then open http://localhost:8501 (use `--server.port 8765` if that port is busy). The app:

- loads the **saved** pipelines from `models/` and does no training at start-up, so predictions work offline;
- **Detect** tab: text area with a character counter, Detect button, SPAM/HAM verdict with colour coding, spam probability, a second opinion from the other model, the preprocessed text, example messages, and the collapsible **Why this prediction?** explanation (Section 8.7). Input is validated *before* prediction: empty or whitespace-only input gives a warning; input longer than 5,000 characters (counted after trimming surrounding whitespace) gives an error and **no** prediction. Any earlier verdict is cleared, and a verdict is hidden as soon as the text is edited, so a shown result always belongs to the text in the box;
- **Model performance** tab: test precision, recall, F1 and accuracy for the selected model, its confusion matrix, the most influential features **of the selected model** (LR coefficients or NB log-probability ratios), the saved LR coefficient figures (LR only), and the near-duplicate robustness check (Section 8.9);
- **Model comparison** tab:
  - the primary research question and the difference between the two kinds of comparison;
  - **(A) the controlled comparison:** the feature settings read from the saved `models/matched/` pipelines, side by side with an identical-settings check; CV and paired statistics; test results with McNemar; confusion matrices; an answer text computed from the saved results;
  - **(B) the independently optimised models**, with a warning naming the parameter that differs between them (`char ngram_range`);
  - CV and test figures;
- **Text exploration** tab: class distribution, word / bigram / trigram frequencies, distinctive terms, message length and vocabulary statistics (Section 8.8);
- **How it works** tab: methodology, how the explanations and the text exploration work, limitations, dataset attribution.

The sidebar switches between Logistic Regression (default) and Naive Bayes.

## 13. Example predictions (final saved models)

The example messages were written for the demo and are not from the dataset:

| Message | LR P(spam) | NB P(spam) |
|---|---|---|
| CONGRATULATIONS! You have been selected to receive a £500 shopping voucher. Txt CLAIM to 80082 now… | SPAM (1.000) | SPAM (1.000) |
| FR33 entry!! W1N a brand new mobile 2day. Reply YES to 85023 or visit www.win-prizes-now.com | SPAM (0.999) | SPAM (1.000) |
| Hey, are we still meeting for lunch at 1? I'll be a bit late, sorry! | HAM (0.000) | HAM (0.000) |
| Mum says the shop has a free parking offer this weekend, want to go on Saturday? | HAM (0.099) | HAM (0.001) |
| Ok see you at home later | HAM (0.000) | HAM (0.000) |
| *(empty input)* | "Please enter a message." | same |

Exact probabilities for more messages are printed in Section 7 of the notebook and checked in `tests/test_prediction.py`.

## 14. Testing

```powershell
python -m pytest
```

The suite has **236 tests**: the original 106 (`test_data.py` 8, `test_preprocessing.py` 32, `test_training.py` 34, `test_prediction.py` 32) and 130 added in this revision (`test_input_validation_and_features.py` 33, `test_explanations.py` 68, `test_near_duplicates.py` 8, `test_text_exploration.py` 21). All pass, in about 2 minutes. One original assertion was updated on purpose: the app now has five tabs instead of four, so `test_app_starts_without_errors` checks the exact tab labels instead of the count (Section 18).

The new tests cover input validation at 0, 1, 160, 5,000, 5,001, 20,000 and 250,000 characters, Unicode and emoji input, stale-result prevention, repeated and consecutive predictions, model-specific feature charts (including the data actually sent to the browser, after switching models back and forth), exactness of the explanations on all 12 saved pipelines, unseen words, repeated words, character n-gram configurations, HTML escaping, the near-duplicate method and its separation from the official results, all text-exploration statistics (including empty and invalid data), and the phishing probe's reproducibility.

The controlled-comparison tests check:
- that every one of the 8 shared settings builds identical NB and LR feature pipelines;
- that a char-range mismatch is detected;
- that the shared-setting rule is symmetric and uses CV results only;
- that the saved matched models have identical parameters and vocabulary;
- that every paired CV row compares identical representations;
- that controlled and independent test results are stored separately and match the saved predictions;
- that the app shows both comparisons.

The other tests cover dataset integrity (SHA-256, counts, labels), label mapping, de-duplication, stratified and disjoint reproducible splitting, preprocessing rules, every TF-IDF configuration, training of all 8 pipelines, the CV and grid structure, a vocabulary-leakage check, the selection rule, metric helpers, consistency of saved results, LR feature extraction, genuine error analysis, figures, model loading and serialisation round-trip, probability validity, empty/unexpected/very long input, and the Streamlit app (start-up, spam/ham detection, empty input, example buttons, model switch) via `streamlit.testing`.

## 15. Design decisions and deviations (documented)

- **Duplicate definition:** messages are compared after case-folding and whitespace normalisation. This is stricter than exact matching, so near-identical copies cannot leak across the split. It removes 12 more messages than exact matching.
- **Placeholders:** `<email>` was added next to `<url>`, `<phone>` and `<num>`. Numbers attached to letters are intentionally *not* replaced, to preserve obfuscations for RQ2.
- **Combined word + char configuration** was added to answer RQ2: "do character n-grams *improve* detection" is answered most directly by adding them to the word features.
- **Threshold** is fixed at 0.5 for both models (not tuned), so neither model gets an advantage from threshold tuning.
- **Two kinds of comparison.** Independently optimised models answer "how good can each algorithm get with its own best features?". The controlled comparison answers the research question, "which algorithm is better on the *same* features?". They are kept apart in the code, the results files, the app and this README.

### 15.1 Experiment history and use of the hold-out test set

The test set was **not** evaluated only once over the whole project. In order:

1. **Initial exploratory run.**
   - The complete pipeline (CV selection, then test evaluation) was run with a character-feature implementation that had a bug: character n-grams were built from the *letters of the placeholder tokens* (e.g. `one`, `hone` from `<phone>`), which collide with real words.
   - Test results of that run: NB and LR both F1 0.963, recall 0.948.
   - These results were seen. They are **not** reported as results and were not used for any decision.
2. **Feature implementation correction.**
   - Inspecting that run's LR coefficients showed the bug. We fixed it by collapsing each placeholder into one symbol for the character analyser.
   - The fix was motivated by the coefficient inspection, not by the test score.
3. **Final run with the corrected implementation.**
   - Everything was re-run from scratch: CV selection, then test evaluation.
   - All results in this README come from this corrected implementation.
4. **Controlled comparison (added after an audit).**
   - The audit noted that the two independently optimised models use different character ranges. We then added the identical-feature comparison (Section 7.5) and evaluated its two models on the same test set.
   - At that point the test results of the independently optimised models were already known.
   - The shared feature setting was chosen by a symmetric rule computed **only from training-set cross-validation**. Nothing about the controlled models was tuned or chosen using the test set.

**In every run, each final feature setting and hyper-parameter was selected by training-only cross-validation; no configuration was chosen because of its test score.** Because the test set has been looked at more than once, the test numbers are best read as a check of the CV conclusions rather than as a fully untouched estimate.

## 16. Limitations

- **Data age and domain:** the messages date from around 2011 (UK Grumbletext spam; NUS Singapore and other ham). Modern spam (parcel-delivery phishing, crypto scams, shortened links) and other languages are under-represented.
- **Small test set:** 96 spam messages in the test set, so one message changes recall by about 1 point. No statistically significant difference between the two models was detected (McNemar p = 0.69). The test cannot rule out real differences of about one percentage point, so this is not evidence of equivalence.
- **Repeated test-set use:** see Section 15.1. Selection never used the test set, but the test set has been evaluated in more than one run.
- **Controlled comparison scope:** the controlled comparison fixes one shared feature setting (chosen by CV). Results for the other 7 shared settings are reported for CV only. With 5 folds, the paired t-tests have low power.
- **Feature/model interaction:** the "best" feature setting is not the same for both algorithms (NB prefers char (2,4), LR char (2,5) by a very small CV margin). Any single shared setting slightly favours one of them; we chose it with a symmetric rule (mean of both models' CV F1).
- **Dataset artefacts:** some cues (e.g. `lt`/`gt` HTML escapes in ham) are specific to how the corpus was collected and would not transfer.
- **Text only:** the model cannot check the sender, link reputation or phone-number databases. Adversaries can avoid typical cue words, as the conversational-spam errors show.
- **Calibration:** Naive Bayes probabilities are extreme and should not be read as calibrated confidence.
- **Privacy:** the dataset is public, but messages can contain names and numbers. Exported errors mask phone numbers and e-mails, and the app's examples are synthetic.
- **Near-duplicates:** 40 of the 96 test spam messages (similarity ≥ 0.80) are template copies of training spam. Without them, test spam F1 is about 3 points lower (Section 8.9). Cross-validation is affected in the same way.
- **Modern phishing and links:** in a 24-message hand-written probe, LR missed 11 of 17 modern spam messages and NB 4 of 17, including a "Hi Mum, new number" scam missed by both. Bare short links (`bit.ly/…`) are not normalised to `<url>` (Section 8.10).
- **Language and vocabulary:** English only. Words never seen in training carry no weight in word features and only partial evidence through character n-grams.
- **Explanations:** contributions are exact for the model but show learned associations, not causes. Word highlighting splits feature contributions between occurrences, which is an approximation.

## 17. References

1. Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
2. Almeida, T. A., Gómez Hidalgo, J. M., and Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262. https://doi.org/10.1145/2034691.2034742
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

## 18. Revision log (improvement and repair round)

All changes keep the original models, dataset, split, training pipeline and official results. Details, verification evidence and a presentation guide are in `docs/IMPROVEMENT_REPORT.md`.

| Change | Files | Verification |
|---|---|---|
| **Fix: long input silently ignored.** Streamlit's front end discards any edit or paste that would exceed `max_chars`, so after pasting more than 5,000 characters the box kept the old text and *Detect* classified the old message. `max_chars` was removed; the limit is now checked on the server before prediction (`validate_input`), with a clear error, and stale verdicts are cleared or hidden when the text changes. | `app.py`, `src/predict.py` | Reproduced in a real browser (Chromium/Playwright) with the original app and verified fixed; 33 regression tests |
| **Fix: wrong model's top features.** The Performance tab always showed the Logistic Regression coefficient figure. It now computes the top features from the selected model's own pipeline (NB: log-probability ratios). | `app.py`, `src/explain.py` | Tests decode the chart data sent to the browser for both models and after switching |
| **New: prediction explanations** (Section 8.7) | `src/explain.py`, `app.py` | 68 tests, exactness < 1e-9 on all 12 saved pipelines |
| **New: Text exploration tab** (Section 8.8) | `src/text_exploration.py`, `app.py` | 21 tests (values against `dataset_stats.json`, toy data, empty/invalid data, chart data) |
| **New: near-duplicate robustness analysis** (Section 8.9) | `src/near_duplicates.py` + new result files | 8 tests, incl. that the official metrics are unchanged |
| **New: modern-phishing probe** (Section 8.10) | `src/robustness_probe.py`, `results/metrics/phishing_probe.csv` | reproducibility test |
| Test update: `test_app_starts_without_errors` now checks the five tab labels instead of `len(at.tabs) == 4` | `tests/test_prediction.py` | Unmodified original tests: 105/106 pass; the only failure is this tab count |

