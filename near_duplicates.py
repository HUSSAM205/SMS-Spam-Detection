"""Near-duplicate robustness analysis (ADDITIONAL to the official evaluation).

Why
---
De-duplication (``data_loader.clean_and_deduplicate``) removes messages that
are identical after case-folding and whitespace collapsing. Spam campaigns,
however, send *templates*: the same text with a different phone number, short
code, prize amount or claim code. Such near-copies survive exact
de-duplication and can land on both sides of the train/test split, which makes
test messages easier than genuinely new spam.

What this module does
---------------------
* For every hold-out test message it finds its most similar TRAINING message
  (cosine similarity of character n-gram TF-IDF vectors, see ``METHODS``).
  The similarity vectorizer is fitted on the training texts only and is
  separate from (and never touches) the models.
* Test messages whose nearest training neighbour has similarity >= threshold
  are flagged as near-duplicates.
* Metrics are recomputed on the test subset WITHOUT those messages, using the
  predictions that the official evaluation saved in
  ``results/metrics/test_predictions.csv``. No model is refitted, nothing in
  the official dataset, split, models or results is changed, and the output is
  written to separate files.

Method choice and limitations
-----------------------------
* Primary method: char_wb (3,5)-gram TF-IDF cosine on the project's
  normalised text (``normalize_text``), so that templates that differ only in
  numbers, links or phone numbers are recognised as the same template.
* Primary threshold 0.80, chosen by manual inspection of pairs (see README):
  pairs >= 0.85 were almost all copies of one template; pairs between 0.75
  and 0.85 were still mostly template variants for spam, and short stock
  phrases ("Ok c u then") for ham; below ~0.75 the overlap was mostly shared
  boilerplate. Any single threshold is a judgement call, so a sensitivity
  analysis over several thresholds and a second, word-level method is always
  reported. The audit's figure of "31 of 96 test spam" is one point of this
  range (e.g. word (1,2) cosine >= 0.90).
* Similarity is lexical. Paraphrased spam is not detected, and two unrelated
  short ham messages ("ok", "ok lor") can be "near-duplicates" without any
  leakage. Removing near-duplicates leaves a *smaller* and *harder* test set
  (96 -> ~56 spam), so its metrics have wider uncertainty, and the remaining
  messages are not a random sample of future spam. The filtered result is a
  robustness check, not an unbiased estimate of real-world performance.
* The training set itself contains near-duplicates, so cross-validation
  scores are similarly optimistic; this analysis does not correct them.

Run: ``python -m src.near_duplicates``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .data_loader import load_split
from .preprocessing import normalize_text

PRIMARY_METHOD = "char_wb_3_5"
PRIMARY_THRESHOLD = 0.80
SENSITIVITY_THRESHOLDS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)

RESULT_FILE = config.METRICS_DIR / "near_duplicate_robustness.json"
SENSITIVITY_FILE = config.METRICS_DIR / "near_duplicate_sensitivity.csv"
PAIRS_FILE = config.METRICS_DIR / "near_duplicate_test_pairs.csv"
FIGURE_FILE = config.FIGURES_DIR / "near_duplicate_sensitivity.png"

PRED_SETS = {   # name -> column prefix in test_predictions.csv
    "independently_optimised": "pred_",
    "controlled_matched_features": "pred_controlled_",
}

METHODS = {
    "char_wb_3_5": {
        "description": "cosine similarity of char_wb (3,5)-gram TF-IDF vectors of the normalised text",
        "build": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalize_text),
    },
    "word_1_2": {
        "description": "cosine similarity of word (1,2)-gram TF-IDF vectors of the normalised text",
        "build": lambda: TfidfVectorizer(analyzer="word", ngram_range=(1, 2), preprocessor=normalize_text,
                                         token_pattern=r"<\w+>|\b\w+\b"),
    },
}


def nearest_training_neighbours(train_texts, test_texts, method: str = PRIMARY_METHOD,
                                batch: int = 512) -> pd.DataFrame:
    """For every test text: index, label-independent similarity of its most similar training text."""
    if method not in METHODS:
        raise KeyError(f"Unknown similarity method '{method}'. Options: {list(METHODS)}")
    train_texts, test_texts = list(train_texts), list(test_texts)
    if not train_texts or not test_texts:
        raise ValueError("Both the training and the test texts must be non-empty")
    vec = METHODS[method]["build"]()
    A = vec.fit_transform(train_texts)              # fitted on TRAINING texts only
    B = vec.transform(test_texts)
    sims, idx = np.empty(B.shape[0]), np.empty(B.shape[0], dtype=int)
    for start in range(0, B.shape[0], batch):       # rows are L2-normalised -> dot product = cosine
        S = (B[start:start + batch] @ A.T).toarray()
        idx[start:start + batch] = S.argmax(axis=1)
        sims[start:start + batch] = S.max(axis=1)
    return pd.DataFrame({"nn_similarity": sims, "nn_train_index": idx})


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from .evaluate import spam_metrics
    out = spam_metrics(y_true, y_pred)
    out.update({"n": int(len(y_true)), "n_spam": int(y_true.sum()), "n_ham": int((y_true == 0).sum())})
    return out


def subset_metrics(pred: pd.DataFrame, near: np.ndarray) -> dict:
    """Metrics of every saved prediction column on: all / without near-duplicates / near-duplicates only."""
    near = np.asarray(near, dtype=bool)
    if len(near) != len(pred):
        raise ValueError("Mask and predictions have different lengths")
    y = pred["y_true"].to_numpy()
    subsets = {"full_test_set": np.ones_like(near), "without_near_duplicates": ~near,
               "near_duplicates_only": near}
    out = {}
    for set_name, prefix in PRED_SETS.items():
        out[set_name] = {}
        for model in config.MODEL_NAMES:
            p = pred[f"{prefix}{model}"].to_numpy()
            out[set_name][model] = {s: (_metrics(y[m], p[m]) if m.any() else None) for s, m in subsets.items()}
    return out


def sensitivity_table(pred: pd.DataFrame, sims: dict[str, np.ndarray],
                      thresholds=SENSITIVITY_THRESHOLDS) -> pd.DataFrame:
    y = pred["y_true"].to_numpy()
    rows = []
    for method, s in sims.items():
        for t in thresholds:
            near = s >= t
            for model in config.MODEL_NAMES:
                keep = ~near
                m = _metrics(y[keep], pred[f"pred_{model}"].to_numpy()[keep])
                rows.append({"method": method, "threshold": t, "model": model,
                             "near_dup_spam": int((near & (y == 1)).sum()),
                             "near_dup_ham": int((near & (y == 0)).sum()),
                             "remaining_spam": m["n_spam"], "remaining_ham": m["n_ham"],
                             "spam_f1": m["spam_f1"], "spam_recall": m["spam_recall"],
                             "spam_precision": m["spam_precision"], "accuracy": m["accuracy"],
                             "fn": m["fn"], "fp": m["fp"]})
    return pd.DataFrame(rows)


def plot_sensitivity(table: pd.DataFrame, official: dict) -> None:
    from .evaluate import COLORS, SHORT, _save, plt
    sub = table[table.method == PRIMARY_METHOD]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for model in config.MODEL_NAMES:
        s = sub[sub.model == model]
        ax.plot(s.threshold, s.spam_f1, "o-", color=COLORS[model], label=f"{SHORT[model]} - near-duplicates removed")
        ax.axhline(official[model], color=COLORS[model], ls=":", lw=1.2,
                   label=f"{SHORT[model]} - official full test set")
    for t, n in zip(sub[sub.model == config.MODEL_NAMES[0]].threshold,
                    sub[sub.model == config.MODEL_NAMES[0]].remaining_spam):
        ax.text(t, ax.get_ylim()[0], f"{n} spam\nleft", ha="center", va="bottom", fontsize=7.5, color="#52514e")
    ax.axvline(PRIMARY_THRESHOLD, color="#8f8d87", lw=1, ls="--")
    ax.set_xlabel("Similarity threshold (lower = more test messages counted as near-duplicates and removed)")
    ax.set_ylabel("Test spam F1")
    ax.set_title("Robustness check: test spam F1 after removing near-copies of training messages\n"
                 "(char_wb (3,5) TF-IDF cosine; dashed line = primary threshold 0.80)", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    _save(fig, FIGURE_FILE.name)


def run(verbose: bool = True) -> dict:
    """Compute the analysis and write it to separate result files (official outputs untouched)."""
    from .error_analysis import mask_personal
    train, test = load_split()
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", encoding="utf-8",
                       keep_default_na=False, dtype={"text": str})
    if len(pred) != len(test) or not (pred["text"].to_numpy() == test["text"].to_numpy()).all():
        raise AssertionError("Saved test predictions do not correspond to the saved test split")
    y = pred["y_true"].to_numpy()

    nn = {m: nearest_training_neighbours(train.text, test.text, m) for m in METHODS}
    sims = {m: d.nn_similarity.to_numpy() for m, d in nn.items()}
    primary = nn[PRIMARY_METHOD]
    near = primary.nn_similarity.to_numpy() >= PRIMARY_THRESHOLD
    nn_label = train.y.to_numpy()[primary.nn_train_index.to_numpy()]

    subsets = subset_metrics(pred, near)
    spam_only_near = near & (y == 1)               # variant: remove only near-duplicate SPAM (the audit's view)
    spam_only = subset_metrics(pred, spam_only_near)
    sens = sensitivity_table(pred, sims)
    official = {m: subsets["independently_optimised"][m]["full_test_set"]["spam_f1"] for m in config.MODEL_NAMES}

    result = {
        "purpose": "additional robustness check; the official evaluation (test_metrics.json) is unchanged",
        "primary_method": PRIMARY_METHOD, "method_description": METHODS[PRIMARY_METHOD]["description"],
        "primary_threshold": PRIMARY_THRESHOLD,
        "similarity_fitted_on": "training texts only (separate vectorizer; models are not involved)",
        "test_size": int(len(y)), "test_spam": int(y.sum()),
        "near_duplicates": {
            "spam": int((near & (y == 1)).sum()), "ham": int((near & (y == 0)).sum()),
            "neighbour_has_same_label": int((nn_label[near] == y[near]).sum()),
            "neighbour_has_other_label": int((nn_label[near] != y[near]).sum())},
        "counts_by_method_and_threshold": {
            m: {f"{t:.2f}": {"spam": int(((s >= t) & (y == 1)).sum()), "ham": int(((s >= t) & (y == 0)).sum())}
                for t in SENSITIVITY_THRESHOLDS} for m, s in sims.items()},
        "metrics_remove_all_near_duplicates": subsets,
        "metrics_remove_near_duplicate_spam_only": spam_only,
        "limitations": [
            "lexical similarity only: paraphrases are not detected; short stock ham phrases count as near-duplicates",
            "the threshold is a judgement call; see the sensitivity table",
            "the filtered test set is smaller and harder, not a random sample of future spam",
            "training-set near-duplicates also make cross-validation optimistic; not corrected here",
        ],
    }
    RESULT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sens.to_csv(SENSITIVITY_FILE, index=False)

    pairs = pd.DataFrame({
        "test_label": test.label, "nn_similarity": primary.nn_similarity.round(4),
        "near_duplicate": near, "train_neighbour_label": train.label.to_numpy()[primary.nn_train_index],
        "test_message_masked": test.text.map(mask_personal),
        "train_neighbour_masked": train.text.to_numpy()[primary.nn_train_index],
        **{f"pred_{m}": pred[f"pred_{m}"] for m in config.MODEL_NAMES}})
    pairs["train_neighbour_masked"] = pairs["train_neighbour_masked"].map(mask_personal)
    pairs[pairs.near_duplicate].sort_values("nn_similarity", ascending=False).to_csv(
        PAIRS_FILE, index=False, encoding="utf-8")
    plot_sensitivity(sens, official)

    if verbose:
        nd = result["near_duplicates"]
        print(f"[near-dup] {PRIMARY_METHOD} >= {PRIMARY_THRESHOLD}: {nd['spam']} of {int(y.sum())} test spam and "
              f"{nd['ham']} test ham have a near-copy in the training set")
        for set_name in PRED_SETS:
            for m in config.MODEL_NAMES:
                f, w = (subsets[set_name][m][k] for k in ("full_test_set", "without_near_duplicates"))
                print(f"[near-dup] {set_name:28s} {m:20s} F1 {f['spam_f1']:.4f} -> {w['spam_f1']:.4f} "
                      f"recall {f['spam_recall']:.4f} -> {w['spam_recall']:.4f} (n_spam {w['n_spam']})")
    return result


if __name__ == "__main__":
    run()
