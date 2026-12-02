"""Controlled algorithm comparison with IDENTICAL TF-IDF features (primary RQ).

Why this module exists
----------------------
``train.train_all`` optimises each model independently: the character n-gram
range is tuned *together with* the model's own hyper-parameters. That answers
"how good can each algorithm get?", but the two final models can then end up
with different vectorizer settings (in our run: NB char (2,4), LR char (2,5)),
so their comparison is not a controlled comparison of the algorithms.

What this module does (training set only)
-----------------------------------------
1. Every *concrete* feature setting is enumerated: each feature configuration
   with each of its n-gram ranges fixed (8 settings).
2. For every setting, BOTH classifiers are fitted with exactly the same
   normaliser + vectorizer parameters and tune ONLY their own
   hyper-parameters (NB: ``alpha``; LR: ``C``, ``class_weight``) on the same
   ``StratifiedKFold`` splits as the rest of the project.
3. One shared setting is chosen with a rule that treats both models
   symmetrically: the highest mean of the two models' CV spam F1 (ties ->
   mean CV spam recall -> listing order). No test data is used.
4. Paired fold-by-fold statistics and out-of-fold predictions (training set)
   compare the two models on identical representations.
5. Both refitted pipelines for the shared setting are saved to
   ``models/matched/`` and their full feature-extraction parameters and learned
   vocabularies are verified to be identical.

The single test-set evaluation of these two pipelines is done in
``evaluate.run`` and stored separately from the independently optimised
results.
"""
from __future__ import annotations

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_val_predict

from . import config
from .feature_extraction import FEATURE_CONFIGS, build_pipeline, feature_names
from .models import PARAM_GRIDS, build_classifier

MATCHED_DIR = config.MODELS_DIR / "matched"
SUMMARY_FILE = config.METRICS_DIR / "controlled_cv_summary.csv"
PAIRED_FILE = config.METRICS_DIR / "cv_paired_lr_vs_nb.csv"
RESULT_FILE = config.METRICS_DIR / "matched_comparison.json"

SELECTION_RULE = ("highest mean of the two models' 5-fold CV spam F1 on the training set "
                  "(ties: higher mean CV spam recall, then listing order); test set not used")


# --------------------------------------------------------------------------- #
# Concrete feature settings
# --------------------------------------------------------------------------- #
def _range_str(r) -> str:
    return f"({r[0]},{r[1]})"


def describe_setting(family: str, feature_params: dict) -> str:
    """Human-readable description that names the actual n-gram ranges."""
    p = {k: tuple(v) if isinstance(v, list) else v for k, v in feature_params.items()}
    if family == "word_unigram":
        return "Word TF-IDF (1,1)"
    if family == "word_bigram":
        return "Word TF-IDF (1,2)"
    if family == "char_ngram":
        return f"Char TF-IDF char_wb {_range_str(p.get('features__ngram_range', (2, 5)))}"
    if family == "word_char":
        return f"Word (1,2) + char_wb {_range_str(p.get('features__char__ngram_range', (2, 5)))} TF-IDF"
    raise KeyError(family)


def shared_feature_candidates() -> list[dict]:
    """All concrete settings: every feature configuration x every value of its feature grid."""
    out = []
    for family, spec in FEATURE_CONFIGS.items():
        for params in ParameterGrid(spec["grid"]) if spec["grid"] else [{}]:
            suffix = "".join(f"_{v[0]}-{v[1]}" for v in params.values())
            out.append({"id": family + suffix, "family": family, "params": dict(params),
                        "description": describe_setting(family, params)})
    return out


def build_matched_pipeline(candidate: dict, model_name: str):
    pipe = build_pipeline(candidate["family"], build_classifier(model_name))
    pipe.set_params(**candidate["params"])
    return pipe


# --------------------------------------------------------------------------- #
# Verification helpers
# --------------------------------------------------------------------------- #
def _plain(v):
    if isinstance(v, type):
        return v.__name__
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if callable(v):
        return f"{v.__module__}.{v.__qualname__}"
    return repr(v)


def feature_settings(pipeline) -> dict:
    """Every parameter of the normaliser and TF-IDF steps (the classifier is excluded)."""
    out = {}
    for step in ("normalize", "features"):
        est = pipeline.named_steps[step]
        out[f"{step}__class"] = type(est).__name__
        for k, v in sorted(est.get_params(deep=True).items()):
            if k == "transformer_list":
                out[f"{step}__transformer_names"] = [name for name, _ in v]
                continue
            if hasattr(v, "get_params"):          # nested estimator: its params are listed separately
                out[f"{step}__{k}__class"] = type(v).__name__
                continue
            out[f"{step}__{k}"] = _plain(v)
    return out


def assert_identical_features(pipe_a, pipe_b) -> dict:
    """Raise if two pipelines do not share identical feature extraction; return the settings."""
    a, b = feature_settings(pipe_a), feature_settings(pipe_b)
    if a != b:
        diff = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        raise AssertionError(f"Feature settings differ: {diff}")
    try:
        names_a, names_b = feature_names(pipe_a), feature_names(pipe_b)
    except NotFittedError:            # unfitted pipelines: parameter check only
        return a
    if names_a != names_b:
        raise AssertionError("Fitted vocabularies differ")
    return a


# --------------------------------------------------------------------------- #
# Cross-validation (training set only)
# --------------------------------------------------------------------------- #
def _search(candidate: dict, model_name: str, X, y, n_jobs: int) -> GridSearchCV:
    from .train import SCORING, make_cv
    search = GridSearchCV(build_matched_pipeline(candidate, model_name), PARAM_GRIDS[model_name],
                          scoring=SCORING, refit="f1", cv=make_cv(), n_jobs=n_jobs,
                          error_score="raise", return_train_score=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X, y)
    return search


def _summary_row(model_name: str, candidate: dict, search: GridSearchCV) -> dict:
    from .train import SCORING, _jsonable
    res, i = search.cv_results_, search.best_index_
    row = {"model": model_name, "setting": candidate["id"], "family": candidate["family"],
           "setting_description": candidate["description"],
           "feature_params": json.dumps(_jsonable(candidate["params"])),
           "classifier_params": json.dumps(_jsonable(search.best_params_)),
           "n_features": len(feature_names(search.best_estimator_))}
    for m in SCORING:
        row[f"cv_{m}_mean"] = float(res[f"mean_test_{m}"][i])
        row[f"cv_{m}_std"] = float(res[f"std_test_{m}"][i])
        row[f"cv_{m}_folds"] = json.dumps([float(res[f"split{k}_test_{m}"][i]) for k in range(config.CV_FOLDS)])
    return row


def select_shared_setting(summary: pd.DataFrame, order: list[str]) -> tuple[str, pd.DataFrame]:
    """Symmetric, CV-only choice of the shared feature setting."""
    agg = (summary.groupby("setting")
           .agg(mean_cv_f1=("cv_f1_mean", "mean"), mean_cv_recall=("cv_recall_mean", "mean"))
           .reset_index())
    per_model = summary.pivot(index="setting", columns="model", values="cv_f1_mean")
    agg = agg.join(per_model.add_prefix("cv_f1_"), on="setting")
    agg["_order"] = agg.setting.map({s: i for i, s in enumerate(order)})
    agg = agg.sort_values(["mean_cv_f1", "mean_cv_recall", "_order"], ascending=[False, False, True])
    agg.insert(0, "rank", range(1, len(agg) + 1))
    return agg.iloc[0].setting, agg.drop(columns="_order").reset_index(drop=True)


def paired_fold_comparison(summary: pd.DataFrame, candidates: list[dict], identical: dict,
                           selected: str) -> pd.DataFrame:
    """LR minus NB on identical folds AND identical feature settings, per concrete setting."""
    rows = []
    for c in candidates:
        nb = summary[(summary.model == "naive_bayes") & (summary.setting == c["id"])].iloc[0]
        lr = summary[(summary.model == "logistic_regression") & (summary.setting == c["id"])].iloc[0]
        row = {"setting": c["id"], "setting_description": c["description"],
               "selected_shared_setting": c["id"] == selected,
               "identical_feature_settings": identical[c["id"]],
               "nb_params": nb.classifier_params, "lr_params": lr.classifier_params}
        for m in ("f1", "recall", "precision"):
            a = np.array(json.loads(lr[f"cv_{m}_folds"]))
            b = np.array(json.loads(nb[f"cv_{m}_folds"]))
            diff = a - b
            t = stats.ttest_rel(a, b) if np.any(diff != 0) else None
            row.update({f"nb_{m}": b.mean(), f"lr_{m}": a.mean(), f"lr_minus_nb_{m}": diff.mean(),
                        f"lr_wins_folds_{m}": int((diff > 0).sum()),
                        f"nb_wins_folds_{m}": int((diff < 0).sum()),
                        f"paired_t_p_{m}": float(t.pvalue) if t is not None else 1.0})
        rows.append(row)
    return pd.DataFrame(rows)


def out_of_fold_comparison(pipes: dict, X, y) -> dict:
    """Pooled out-of-fold predictions on the 4,385 training messages (same folds)."""
    from .evaluate import mcnemar_exact
    from .train import make_cv
    oof = {}
    for model_name, pipe in pipes.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            oof[model_name] = cross_val_predict(clone(pipe), X, y, cv=make_cv(), n_jobs=-1)
    out = {m: {"spam_f1": float(f1_score(y, p)), "spam_recall": float(recall_score(y, p)),
               "spam_precision": float(precision_score(y, p, zero_division=0)),
               "fn": int(((p == 0) & (y == 1)).sum()), "fp": int(((p == 1) & (y == 0)).sum())}
           for m, p in oof.items()}
    out["mcnemar_lr_vs_nb"] = mcnemar_exact(y, oof["logistic_regression"], oof["naive_bayes"])
    out["note"] = ("pooled out-of-fold predictions on the training set; hyper-parameters were chosen on the "
                   "same folds, so absolute values are slightly optimistic for both models alike")
    return out


def run_cv(X, y, n_jobs: int = -1, verbose: bool = True) -> dict:
    """Run the controlled comparison on the training data and save models + results."""
    MATCHED_DIR.mkdir(parents=True, exist_ok=True)
    candidates = shared_feature_candidates()
    searches, rows, identical = {}, [], {}
    t0 = time.time()
    for c in candidates:
        for model_name in config.MODEL_NAMES:
            searches[(model_name, c["id"])] = _search(c, model_name, X, y, n_jobs)
            rows.append(_summary_row(model_name, c, searches[(model_name, c["id"])]))
        nb_pipe = searches[("naive_bayes", c["id"])].best_estimator_
        lr_pipe = searches[("logistic_regression", c["id"])].best_estimator_
        assert_identical_features(nb_pipe, lr_pipe)        # raises if not identical
        identical[c["id"]] = True
        if verbose:
            nb, lr = rows[-2], rows[-1]
            print(f"[controlled] {c['id']:16s} NB F1={nb['cv_f1_mean']:.4f} R={nb['cv_recall_mean']:.4f} "
                  f"{nb['classifier_params']} | LR F1={lr['cv_f1_mean']:.4f} R={lr['cv_recall_mean']:.4f} "
                  f"{lr['classifier_params']}")

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_FILE, index=False)
    selected, ranking = select_shared_setting(summary, [c["id"] for c in candidates])
    ranking.to_csv(config.METRICS_DIR / "controlled_setting_ranking.csv", index=False)
    paired = paired_fold_comparison(summary, candidates, identical, selected)
    paired.to_csv(PAIRED_FILE, index=False)

    cand = next(c for c in candidates if c["id"] == selected)
    pipes = {m: searches[(m, selected)].best_estimator_ for m in config.MODEL_NAMES}   # refit on all 85 %
    settings = assert_identical_features(pipes["naive_bayes"], pipes["logistic_regression"])
    oof = out_of_fold_comparison(pipes, X, y)

    for model_name, pipe in pipes.items():
        joblib.dump(pipe, MATCHED_DIR / f"{model_name}.joblib", compress=3)

    sel_rows = summary[summary.setting == selected].set_index("model")
    result = {
        "purpose": "controlled comparison: both algorithms use exactly the same preprocessing and TF-IDF "
                   "settings and the same CV folds; each tunes only its own hyper-parameters",
        "selection_rule": SELECTION_RULE,
        "selected_setting": selected,
        "selected_setting_description": cand["description"],
        "feature_params": {k: list(v) if isinstance(v, tuple) else v for k, v in cand["params"].items()},
        "feature_settings_identical": True,
        "feature_settings": settings,
        "n_features": {m: len(feature_names(p)) for m, p in pipes.items()},
        "classifier_params": {m: json.loads(sel_rows.loc[m, "classifier_params"]) for m in config.MODEL_NAMES},
        "cv": {m: {k: {"mean": float(sel_rows.loc[m, f"cv_{k}_mean"]), "std": float(sel_rows.loc[m, f"cv_{k}_std"])}
                   for k in ("f1", "recall", "precision", "accuracy")} for m in config.MODEL_NAMES},
        "paired_cv": {k: (v.item() if hasattr(v, "item") else v)
                      for k, v in paired[paired.setting == selected].iloc[0].to_dict().items()},
        "cv_out_of_fold": oof,
        "train_size": int(len(X)), "train_spam": int(np.sum(y)),
        "random_seed": config.RANDOM_SEED, "cv_folds": config.CV_FOLDS,
        "decision_threshold": config.DECISION_THRESHOLD,
        "model_files": {m: f"models/matched/{m}.joblib" for m in config.MODEL_NAMES},
        "sklearn_version": sklearn.__version__,
    }
    RESULT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if verbose:
        print(f"[controlled] selected shared setting: {selected} ({cand['description']})")
        print(f"[controlled] OOF: {json.dumps(oof)}")
        print(f"[controlled] time {time.time() - t0:.1f}s")
    return {"summary": summary, "ranking": ranking, "paired": paired, "result": result}


def load_result() -> dict:
    return json.loads(RESULT_FILE.read_text(encoding="utf-8"))


def load_matched_model(model_name: str):
    return joblib.load(MATCHED_DIR / f"{model_name}.joblib")
