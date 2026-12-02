"""Model development: stratified 5-fold CV grid search on the 85 % training set.

``python -m src.train`` runs the complete, reproducible experiment:

1. download / validate / de-duplicate / split the dataset (``data_loader``)
2. INDEPENDENTLY OPTIMISED models: for every (model x feature configuration)
   pair, a ``GridSearchCV`` over the model's hyper-parameters and the
   character n-gram range where relevant, using the *same*
   ``StratifiedKFold`` splits for every pair; spam F1 is the selection metric.
   Each model's best configuration is saved as its final model.
3. out-of-fold predictions for the secondary research question (unusual
   spellings)
4. CONTROLLED comparison (``controlled_comparison``): both algorithms on
   exactly the same TF-IDF settings, one shared setting chosen by CV, paired
   fold-by-fold statistics; saved separately in ``models/matched/``
5. evaluation of both sets of models on the hold-out test set
   (``evaluate``) followed by the error analysis (``error_analysis``)

The test set is never touched in steps 1-4.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from . import config
from .data_loader import load_split, prepare_dataset
from .controlled_comparison import describe_setting
from .feature_extraction import FEATURE_CONFIGS, build_pipeline
from .models import PARAM_GRIDS, build_classifier

SCORING = {
    "f1": "f1",                                       # positive class = 1 = spam
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "accuracy": "accuracy",
}

# Letter/digit mixtures such as "fr33", "2nite", "150p", "w1n" (ordinals like
# "2nd"/"21st" are excluded). Used for the secondary research question.
MIXED_TOKEN_RE = re.compile(r"\b(?!\d+(?:st|nd|rd|th)\b)(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{2,}\b")


def has_unusual_spelling(text: str) -> bool:
    return bool(MIXED_TOKEN_RE.search(str(text).lower()))


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)


def _jsonable(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def run_grid_search(model_name: str, feature_name: str, X, y, n_jobs: int = -1) -> GridSearchCV:
    pipe = build_pipeline(feature_name, build_classifier(model_name))
    grid = {**FEATURE_CONFIGS[feature_name]["grid"], **PARAM_GRIDS[model_name]}
    search = GridSearchCV(pipe, grid, scoring=SCORING, refit="f1", cv=make_cv(),
                          n_jobs=n_jobs, error_score="raise", return_train_score=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X, y)
    return search


def summarise_search(model_name: str, feature_name: str, search: GridSearchCV) -> dict:
    res, i = search.cv_results_, search.best_index_
    row = {"model": model_name, "features": feature_name,
           "feature_description": FEATURE_CONFIGS[feature_name]["description"],
           "best_params": json.dumps(_jsonable(search.best_params_)),
           "n_candidates": len(res["params"])}
    for m in SCORING:
        row[f"cv_{m}_mean"] = float(res[f"mean_test_{m}"][i])
        row[f"cv_{m}_std"] = float(res[f"std_test_{m}"][i])
        row[f"cv_{m}_folds"] = json.dumps([float(res[f"split{k}_test_{m}"][i]) for k in range(config.CV_FOLDS)])
    return row


def all_candidates(model_name: str, feature_name: str, search: GridSearchCV) -> pd.DataFrame:
    res = search.cv_results_
    df = pd.DataFrame({"model": model_name, "features": feature_name,
                       "params": [json.dumps(_jsonable(p)) for p in res["params"]]})
    for m in SCORING:
        df[f"cv_{m}_mean"] = res[f"mean_test_{m}"]
        df[f"cv_{m}_std"] = res[f"std_test_{m}"]
    df["rank_f1"] = res["rank_test_f1"]
    return df


def unusual_spelling_analysis(searches: dict, X: pd.Series, y: np.ndarray) -> pd.DataFrame:
    """Out-of-fold spam recall on messages with / without letter-digit mixtures.

    Uses only the training set (out-of-fold predictions from the same CV
    splits, best hyper-parameters per configuration).
    """
    mask = X.map(has_unusual_spelling).to_numpy()
    rows = []
    for (model_name, feat), search in searches.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            oof = cross_val_predict(clone(search.best_estimator_), X, y, cv=make_cv(), n_jobs=-1)
        for subset, sel in (("all", np.ones_like(mask)), ("unusual_spelling", mask), ("no_unusual_spelling", ~mask)):
            sel = sel.astype(bool)
            spam = sel & (y == 1)
            ham = sel & (y == 0)
            rows.append({"model": model_name, "features": feat, "subset": subset,
                         "n_spam": int(spam.sum()), "n_ham": int(ham.sum()),
                         "spam_recall": float((oof[spam] == 1).mean()) if spam.any() else np.nan,
                         "spam_missed": int((oof[spam] == 0).sum()),
                         "ham_false_positive_rate": float((oof[ham] == 1).mean()) if ham.any() else np.nan})
    return pd.DataFrame(rows)


def select_final(summary: pd.DataFrame, model_name: str) -> pd.Series:
    """Best configuration by CV spam F1 (ties -> higher CV recall, then config order)."""
    order = {f: i for i, f in enumerate(FEATURE_CONFIGS)}
    cand = summary[summary.model == model_name].copy()
    cand["_order"] = cand.features.map(order)
    cand = cand.sort_values(["cv_f1_mean", "cv_recall_mean", "_order"], ascending=[False, False, True])
    return cand.iloc[0]


def train_all(n_jobs: int = -1, verbose: bool = True) -> dict:
    config.ensure_dirs()
    train_df, _ = load_split()          # the test split is NOT used here
    X, y = train_df["text"], train_df["y"].to_numpy()

    searches, summary_rows, candidates = {}, [], []
    t0 = time.time()
    for feat in FEATURE_CONFIGS:
        for model_name in config.MODEL_NAMES:
            t = time.time()
            search = run_grid_search(model_name, feat, X, y, n_jobs=n_jobs)
            searches[(model_name, feat)] = search
            summary_rows.append(summarise_search(model_name, feat, search))
            candidates.append(all_candidates(model_name, feat, search))
            if verbose:
                r = summary_rows[-1]
                print(f"[cv] {model_name:20s} {feat:13s} F1={r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.4f} "
                      f"R={r['cv_recall_mean']:.4f} P={r['cv_precision_mean']:.4f} "
                      f"best={r['best_params']} ({time.time() - t:.1f}s)")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(config.METRICS_DIR / "cv_summary.csv", index=False)
    pd.concat(candidates).to_csv(config.METRICS_DIR / "cv_all_candidates.csv", index=False)

    if verbose:
        print("[cv] out-of-fold analysis of unusual spellings ...")
    unusual = unusual_spelling_analysis(searches, X, y)
    unusual.to_csv(config.METRICS_DIR / "unusual_spelling_oof.csv", index=False)

    # ---- final selection (CV only) & serialisation ------------------------ #
    selection = {}
    for model_name in config.MODEL_NAMES:
        best = select_final(summary, model_name)
        pipe = searches[(model_name, best.features)].best_estimator_   # refit on full 85 %
        joblib.dump(pipe, config.model_path(model_name), compress=3)
        meta = {
            "model": model_name, "display_name": config.MODEL_DISPLAY[model_name],
            "features": best.features, "feature_description": best.feature_description,
            "feature_setting_description": describe_setting(best.features, json.loads(best.best_params)),
            "comparison_type": "independently_optimised",
            "best_params": json.loads(best.best_params),
            "cv": {m: {"mean": best[f"cv_{m}_mean"], "std": best[f"cv_{m}_std"]} for m in SCORING},
            "train_size": int(len(X)), "train_spam": int(y.sum()),
            "random_seed": config.RANDOM_SEED, "cv_folds": config.CV_FOLDS,
            "decision_threshold": config.DECISION_THRESHOLD,
            "positive_class": "spam", "classes": {"0": "ham", "1": "spam"},
            "sklearn_version": sklearn.__version__,
            "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        config.model_metadata_path(model_name).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        selection[model_name] = {"features": best.features, "params": json.loads(best.best_params),
                                 "feature_setting_description": meta["feature_setting_description"],
                                 "cv_f1_mean": best.cv_f1_mean, "cv_recall_mean": best.cv_recall_mean}

    # All CV-best pipelines (refit on the training set) are kept for the
    # matched-feature comparison and the readable word-level interpretation.
    cv_best_dir = config.MODELS_DIR / "cv_best"
    cv_best_dir.mkdir(parents=True, exist_ok=True)
    for (model_name, feat), search in searches.items():
        joblib.dump(search.best_estimator_, cv_best_dir / f"{model_name}__{feat}.joblib", compress=3)

    selection["selection_metric"] = "mean cross-validated spam F1 (5-fold stratified, training set only)"
    selection["note"] = ("independently optimised: each model tunes its own feature setting, so the two finals "
                         "may use different vectorizer settings; see matched_comparison.json for the "
                         "controlled comparison with identical features")
    (config.METRICS_DIR / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    if verbose:
        print(f"[select] {json.dumps(selection, indent=1)}")
        print(f"[cv] independent optimisation time {time.time() - t0:.1f}s")

    # ---- controlled comparison with identical features (training set only) - #
    from . import controlled_comparison
    controlled = controlled_comparison.run_cv(X, y, n_jobs=n_jobs, verbose=verbose)
    return {"summary": summary, "unusual": unusual, "selection": selection, "controlled": controlled}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, select, evaluate and analyse SMS spam models.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-eval", action="store_true", help="only run cross-validation and save models")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    prepare_dataset(force_download=args.force_download)
    train_all(n_jobs=args.n_jobs)
    if not args.skip_eval:
        from . import error_analysis, evaluate
        evaluate.run()
        error_analysis.run()


if __name__ == "__main__":
    main()
