"""Test-set evaluation, figures and interpretation.

``python -m src.evaluate`` (also called by ``python -m src.train``) loads the
serialised pipelines and evaluates them on the unseen 15 % test set:

* the two INDEPENDENTLY OPTIMISED final models (``models/<model>/``), each with
  its own CV-selected feature setting, and
* the CONTROLLED matched-feature pair (``models/matched/``), which use exactly
  the same TF-IDF settings (selected by CV on the training set only).

The two comparisons are stored separately. It also computes the always-ham
baseline, writes the results tables, generates all figures and extracts the
most influential Logistic Regression features. No model is fitted or tuned
here.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score)

from . import config, controlled_comparison  # noqa: E402
from .controlled_comparison import describe_setting, feature_settings  # noqa: E402
from .data_loader import load_split  # noqa: E402
from .feature_extraction import FEATURE_CONFIGS, feature_names  # noqa: E402

# Validated categorical slots (identity) + neutral for the baseline.
COLORS = {"naive_bayes": "#2a78d6", "logistic_regression": "#eb6834", "always_ham": "#8f8d87"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic Regression", "always_ham": "Always-ham"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 11.5, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def spam_metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "spam_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "spam_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "spam_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def spam_probability(pipeline, texts) -> np.ndarray:
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(texts)[:, classes.index(1)]


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the discordant test-set predictions of two models."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b01 = int((a_ok & ~b_ok).sum())   # A right, B wrong
    b10 = int((~a_ok & b_ok).sum())   # A wrong, B right
    n = b01 + b10
    p = float(binomtest(b01, n, 0.5).pvalue) if n else 1.0
    return {"a_correct_b_wrong": b01, "a_wrong_b_correct": b10, "p_value": p}


def load_final_model(model_name: str):
    return joblib.load(config.model_path(model_name))


def load_selection() -> dict:
    return json.loads((config.METRICS_DIR / "selection.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _save(fig, name: str) -> Path:
    path = config.FIGURES_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_class_distribution(stats: dict) -> Path:
    stages = [("Raw UCI file", "raw"), ("After de-duplication", "deduplicated"),
              ("Training (85 %)", "train"), ("Test (15 %)", "test")]
    ham = [stats["split"][k]["ham"] for _, k in stages]
    spam = [stats["split"][k]["spam"] for _, k in stages]
    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, ham, w, color="#2a78d6", label="Ham", zorder=3)
    ax.bar(x + w / 2 + 0.01, spam, w, color="#eb6834", label="Spam", zorder=3)
    for i, (h, s) in enumerate(zip(ham, spam)):
        ax.text(i - w / 2, h, f"{h:,}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.text(i + w / 2, s, f"{s:,}\n({100 * s / (h + s):.1f} %)", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(x, [s for s, _ in stages])
    ax.set_ylabel("Messages")
    ax.set_ylim(0, max(ham) * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_title("Class distribution: spam is the minority class (~12-13 %)", loc="left")
    ax.legend(loc="upper right", ncol=2)
    return _save(fig, "class_distribution.png")


def plot_confusion(model_name: str, m: dict, setting: str, tag: str = "") -> Path:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            color = "white" if row_pct[i, j] > 0.55 else INK
            ax.text(j, i, f"{cm[i, j]}\n{100 * row_pct[i, j]:.1f} %", ha="center", va="center",
                    fontsize=11, color=color, fontweight="bold")
    ax.set_xticks([0, 1], ["Ham", "Spam"])
    ax.set_yticks([0, 1], ["Ham", "Spam"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    for s in ax.spines.values():
        s.set_visible(False)
    kind = "controlled, identical features" if tag else "independently optimised"
    ax.set_title(f"{SHORT[model_name]} - test set ({kind})\n{setting}", fontsize=10)
    return _save(fig, f"confusion_matrix_{tag}{model_name}.png")


def plot_cv_comparison(summary: pd.DataFrame) -> Path:
    feats = list(FEATURE_CONFIGS)
    labels = ["Word\nunigram", "Word\nuni+bigram", "Character\nn-grams", "Word +\ncharacter"]
    x = np.arange(len(feats))
    w = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, metric, title in zip(axes, ("f1", "recall", "precision"),
                                 ("Spam F1", "Spam recall", "Spam precision")):
        for k, model_name in enumerate(config.MODEL_NAMES):
            sub = summary[summary.model == model_name].set_index("features").loc[feats]
            off = (k - 0.5) * (w + 0.02)
            ax.bar(x + off, sub[f"cv_{metric}_mean"], w, yerr=sub[f"cv_{metric}_std"],
                   color=COLORS[model_name], label=SHORT[model_name], zorder=3,
                   error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 2})
            for xi, v in zip(x + off, sub[f"cv_{metric}_mean"]):
                ax.text(xi, 0.705, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="white",
                        rotation=90, fontweight="bold")
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_ylim(0.7, 1.0)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title} (5-fold CV, mean ± sd)", loc="left", fontsize=10.5)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("Independently optimised: each model tunes its own char n-gram range (5-fold CV, identical folds)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, "model_comparison_cv.png")


def plot_test_metrics(rows: list[dict], name: str = "test_metrics_comparison.png",
                      title: str = "Test-set precision, recall and F1 for the spam class") -> Path:
    metrics = [("spam_precision", "Spam precision"), ("spam_recall", "Spam recall"),
               ("spam_f1", "Spam F1"), ("accuracy", "Accuracy")]
    x = np.arange(len(metrics))
    n = len(rows)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for k, r in enumerate(rows):
        vals = [r[m] for m, _ in metrics]
        off = (k - (n - 1) / 2) * w
        ax.bar(x + off, vals, w - 0.02, color=COLORS[r["key"]], label=r["label"], zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, [t for _, t in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score on hold-out test set")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=n, bbox_to_anchor=(0.5, -0.09))
    ax.set_title(title, loc="left", fontsize=10.5)
    return _save(fig, name)


def _setting_label(setting: str) -> str:
    fixed = {"word_unigram": "Word\n(1,1)", "word_bigram": "Word\n(1,2)"}
    if setting in fixed:
        return fixed[setting]
    base, rng = setting.rsplit("_", 1)
    lo, hi = rng.split("-")
    return ("Char\n" if base == "char_ngram" else "Word (1,2)\n+ char ") + f"({lo},{hi})"


def plot_controlled_cv(summary: pd.DataFrame, selected: str) -> Path:
    """Dot plot (mean +/- sd over 5 folds) for every concrete shared feature setting."""
    settings = list(dict.fromkeys(summary.setting))
    labels = [_setting_label(st) + ("\nSHARED" if st == selected else "") for st in settings]
    x = np.arange(len(settings))
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.6), sharex=True)
    for ax, metric, title in zip(axes, ("f1", "recall", "precision"), ("Spam F1", "Spam recall", "Spam precision")):
        lows = []
        for k, model_name in enumerate(config.MODEL_NAMES):
            sub = summary[summary.model == model_name].set_index("setting").loc[settings]
            off = (k - 0.5) * 0.26
            mean, sd = sub[f"cv_{metric}_mean"].to_numpy(), sub[f"cv_{metric}_std"].to_numpy()
            lows.append((mean - sd).min())
            ax.errorbar(x + off, mean, yerr=sd, fmt="o", ms=7, color=COLORS[model_name], ecolor=COLORS[model_name],
                        elinewidth=1.5, capsize=0, label=SHORT[model_name], zorder=3,
                        markeredgecolor="white", markeredgewidth=1.5)
            for xi, v in zip(x + off, mean):
                ax.text(xi + (0.06 if k else -0.06), v, f"{v:.3f}", ha="left" if k else "right", va="center",
                        fontsize=7.5, color=INK2)
        i = settings.index(selected)
        ax.axvspan(i - 0.46, i + 0.46, color="#efeee9", zorder=0)
        ax.set_ylim(np.floor(min(lows) * 50) / 50, 1.0)
        ax.set_ylabel(title)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(x, labels, fontsize=8.5)
    axes[0].legend(loc="lower left", ncol=2)
    fig.suptitle("Controlled comparison: in every column both models use IDENTICAL TF-IDF settings\n"
                 "5-fold CV on the training set, same folds, mean ± sd; each model tunes only its own "
                 "hyper-parameters (shaded = shared setting chosen by CV)",
                 x=0.01, ha="left", fontweight="bold", color=INK, fontsize=10.5)
    fig.tight_layout()
    return _save(fig, "controlled_comparison_cv.png")


def plot_top_features(top: pd.DataFrame, tag: str, title: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, cls, color in ((axes[0], "spam", "#eb6834"), (axes[1], "ham", "#2a78d6")):
        sub = top[top["class"] == cls].sort_values("abs_coefficient")
        ax.barh(sub["feature"].map(lambda s: repr(s)[1:-1] if s.strip() != s else s), sub["coefficient"],
                color=color, zorder=3, height=0.7)
        ax.set_title(f"Top {len(sub)} {cls.upper()} indicators", loc="left", fontsize=10.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Logistic Regression coefficient")
        ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, f"lr_top_features_{tag}.png")


# --------------------------------------------------------------------------- #
# Interpretation
# --------------------------------------------------------------------------- #
def top_lr_features(pipeline, k: int = 20) -> pd.DataFrame:
    names = np.array(feature_names(pipeline))
    coef = pipeline.named_steps["clf"].coef_.ravel()     # > 0 pushes towards spam (class 1)
    order = np.argsort(coef)
    rows = []
    for cls, idx in (("spam", order[::-1][:k]), ("ham", order[:k])):
        for rank, i in enumerate(idx, start=1):
            rows.append({"class": cls, "rank": rank, "feature": names[i],
                         "coefficient": float(coef[i]), "abs_coefficient": float(abs(coef[i]))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(verbose: bool = True) -> dict:
    config.ensure_dirs()
    _, test = load_split()
    X_test, y_test = test["text"], test["y"].to_numpy()
    stats = json.loads(config.DATASET_STATS_FILE.read_text(encoding="utf-8"))
    selection = load_selection()
    summary = pd.read_csv(config.METRICS_DIR / "cv_summary.csv")

    results, preds, probas = {}, {}, {}
    # --- always-ham trivial baseline --------------------------------------- #
    base_pred = np.zeros_like(y_test)
    results["always_ham"] = {"model": "always_ham", "features": "-", "params": "-",
                             **spam_metrics(y_test, base_pred)}

    # --- (A) independently optimised final models ------------------------- #
    for model_name in config.MODEL_NAMES:
        pipe = load_final_model(model_name)
        proba = spam_probability(pipe, X_test)
        pred = (proba >= config.DECISION_THRESHOLD).astype(int)
        assert np.array_equal(pred, pipe.predict(X_test)), "threshold/probability mismatch"
        assert np.all((proba >= 0) & (proba <= 1))
        preds[model_name], probas[model_name] = pred, proba
        sel = selection[model_name]
        cv_row = summary[(summary.model == model_name) & (summary.features == sel["features"])].iloc[0]
        results[model_name] = {"model": model_name, "comparison": "independently_optimised",
                               "features": sel["features"],
                               "feature_setting": describe_setting(sel["features"], sel["params"]),
                               "params": json.dumps(sel["params"]),
                               "cv_f1_mean": float(cv_row.cv_f1_mean), "cv_f1_std": float(cv_row.cv_f1_std),
                               "cv_recall_mean": float(cv_row.cv_recall_mean),
                               **spam_metrics(y_test, pred)}
    independent_identical = (feature_settings(load_final_model("naive_bayes"))
                             == feature_settings(load_final_model("logistic_regression")))
    comparisons = {"independent_lr_vs_nb": mcnemar_exact(y_test, preds["logistic_regression"], preds["naive_bayes"])}

    # --- (B) controlled comparison: identical TF-IDF settings --------------- #
    mc = controlled_comparison.load_result()
    matched = {m: controlled_comparison.load_matched_model(m) for m in config.MODEL_NAMES}
    settings = controlled_comparison.assert_identical_features(matched["naive_bayes"], matched["logistic_regression"])
    assert settings == mc["feature_settings"], "saved matched models differ from the recorded settings"
    controlled, c_preds, c_probas = {}, {}, {}
    for model_name, pipe in matched.items():
        proba = spam_probability(pipe, X_test)
        pred = (proba >= config.DECISION_THRESHOLD).astype(int)
        assert np.array_equal(pred, pipe.predict(X_test))
        c_preds[model_name], c_probas[model_name] = pred, proba
        controlled[model_name] = {"model": model_name, "comparison": "controlled_matched_features",
                                  "features": mc["selected_setting"],
                                  "feature_setting": mc["selected_setting_description"],
                                  "params": json.dumps(mc["classifier_params"][model_name]),
                                  "cv_f1_mean": mc["cv"][model_name]["f1"]["mean"],
                                  "cv_f1_std": mc["cv"][model_name]["f1"]["std"],
                                  "cv_recall_mean": mc["cv"][model_name]["recall"]["mean"],
                                  **spam_metrics(y_test, pred)}
    controlled_mcnemar = mcnemar_exact(y_test, c_preds["logistic_regression"], c_preds["naive_bayes"])

    # --- tables ------------------------------------------------------------- #
    results["always_ham"]["comparison"] = "baseline"
    results["always_ham"]["feature_setting"] = "-"
    rows = [results["always_ham"], results["naive_bayes"], results["logistic_regression"],
            controlled["naive_bayes"], controlled["logistic_regression"]]
    table = pd.DataFrame(rows)
    table.insert(1, "display_name", table["model"].map(SHORT))
    front = ["comparison", "model", "display_name", "feature_setting", "features", "params"]
    table = table[front + [c for c in table.columns if c not in front]]
    table.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)

    md = ["| Comparison | Model | Feature setting (actual) | Accuracy | Spam precision | Spam recall | Spam F1 "
          "| TN | FP | FN | TP | CV spam F1 (mean ± sd) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    label = {"baseline": "Baseline", "independently_optimised": "Independently optimised",
             "controlled_matched_features": "Controlled (identical features)"}
    for _, r in table.iterrows():
        cv = f"{r.cv_f1_mean:.4f} ± {r.cv_f1_std:.4f}" if pd.notna(r.get("cv_f1_mean")) else "-"
        md.append(f"| {label[r.comparison]} | {r.display_name} | {r.feature_setting} | {r.accuracy:.4f} | "
                  f"{r.spam_precision:.4f} | {r.spam_recall:.4f} | {r.spam_f1:.4f} | {r.tn} | {r.fp} | {r.fn} | "
                  f"{r.tp} | {cv} |")
    (config.METRICS_DIR / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    test_metrics = {
        "test_size": int(len(y_test)), "test_spam": int(y_test.sum()),
        "decision_threshold": config.DECISION_THRESHOLD,
        "results": results,
        "independently_optimised": {
            "description": "each model's own CV-best feature setting and hyper-parameters",
            "feature_settings_identical": bool(independent_identical),
            "feature_setting": {m: results[m]["feature_setting"] for m in config.MODEL_NAMES},
            "mcnemar_lr_vs_nb": comparisons["independent_lr_vs_nb"]},
        "controlled_comparison": {
            "description": mc["purpose"], "selection_rule": mc["selection_rule"],
            "selected_setting": mc["selected_setting"],
            "feature_setting": mc["selected_setting_description"],
            "feature_settings_identical": True,
            "results": controlled, "mcnemar_lr_vs_nb": controlled_mcnemar},
        "mcnemar": {**comparisons, "controlled_lr_vs_nb": controlled_mcnemar},
    }
    (config.METRICS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    # --- predictions (used by error analysis) ------------------------------ #
    pred_df = pd.DataFrame({"text": X_test, "y_true": y_test,
                            **{f"pred_{m}": preds[m] for m in config.MODEL_NAMES},
                            **{f"p_spam_{m}": probas[m] for m in config.MODEL_NAMES},
                            **{f"pred_controlled_{m}": c_preds[m] for m in config.MODEL_NAMES},
                            **{f"p_spam_controlled_{m}": c_probas[m] for m in config.MODEL_NAMES}})
    pred_df.to_csv(config.METRICS_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    # --- interpretation ------------------------------------------------------ #
    lr_final = load_final_model("logistic_regression")
    top_final = top_lr_features(lr_final)
    top_final.insert(0, "model", f"final LR ({results['logistic_regression']['feature_setting']})")
    lr_word = joblib.load(config.MODELS_DIR / "cv_best" / "logistic_regression__word_bigram.joblib")
    top_word = top_lr_features(lr_word)
    top_word.insert(0, "model", "LR word uni+bigram (CV-best)")
    pd.concat([top_final, top_word]).to_csv(config.METRICS_DIR / "lr_top_features.csv", index=False, encoding="utf-8")

    # --- figures ------------------------------------------------------------ #
    plot_class_distribution(stats)
    for model_name in config.MODEL_NAMES:
        plot_confusion(model_name, results[model_name], results[model_name]["feature_setting"])
        plot_confusion(model_name, controlled[model_name], mc["selected_setting_description"], tag="controlled_")
    plot_cv_comparison(summary)
    plot_controlled_cv(pd.read_csv(controlled_comparison.SUMMARY_FILE), mc["selected_setting"])
    plot_test_metrics([{"key": k, "label": SHORT[k], **results[k]}
                       for k in ("always_ham", "naive_bayes", "logistic_regression")],
                      title="Test set - independently optimised models (each with its own feature setting)")
    plot_test_metrics([{"key": "always_ham", "label": SHORT["always_ham"], **results["always_ham"]},
                       *({"key": k, "label": SHORT[k], **controlled[k]} for k in config.MODEL_NAMES)],
                      name="controlled_test_metrics.png",
                      title=f"Test set - controlled comparison, identical features: {mc['selected_setting_description']}")
    plot_top_features(top_final, "final", "Most influential features of the final Logistic Regression model "
                      f"({results['logistic_regression']['feature_setting']})")
    plot_top_features(top_word, "word", "Most influential word features (Logistic Regression, word uni+bigram TF-IDF)")

    if verbose:
        print(table[["comparison", "display_name", "feature_setting", "accuracy", "spam_precision", "spam_recall",
                     "spam_f1", "tn", "fp", "fn", "tp"]].to_string(index=False))
        print("[eval] McNemar:", json.dumps(test_metrics["mcnemar"]))
    return test_metrics


if __name__ == "__main__":
    run()
