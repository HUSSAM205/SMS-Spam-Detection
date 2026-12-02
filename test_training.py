"""Model building, CV tuning, leakage checks and saved experiment outputs."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import MultinomialNB

from src import config
from src.data_loader import load_split
from src.evaluate import mcnemar_exact, spam_metrics, top_lr_features
from src.feature_extraction import FEATURE_CONFIGS, build_pipeline
from src.models import PARAM_GRIDS, build_classifier
from src.train import has_unusual_spelling, make_cv, run_grid_search, select_final


@pytest.fixture(scope="module")
def small_train():
    train, _ = load_split()
    # stratified subsample keeps the tests fast
    return pd.concat([train[train.y == 1].sample(120, random_state=0),
                      train[train.y == 0].sample(480, random_state=0)]).reset_index(drop=True)


@pytest.mark.parametrize("model_name", config.MODEL_NAMES)
@pytest.mark.parametrize("feature", list(FEATURE_CONFIGS))
def test_every_pipeline_trains_and_predicts(small_train, model_name, feature):
    pipe = build_pipeline(feature, build_classifier(model_name))
    pipe.fit(small_train.text, small_train.y)
    proba = pipe.predict_proba(small_train.text[:20])
    assert proba.shape == (20, 2)
    assert np.allclose(proba.sum(axis=1), 1) and (proba >= 0).all() and (proba <= 1).all()
    assert list(pipe.classes_) == [0, 1]


def test_grid_search_tunes_expected_parameters(small_train):
    nb = run_grid_search("naive_bayes", "word_unigram", small_train.text, small_train.y.to_numpy(), n_jobs=1)
    assert nb.best_params_["clf__alpha"] in PARAM_GRIDS["naive_bayes"]["clf__alpha"]
    assert nb.n_splits_ == 5 and nb.refit == "f1"
    lr = run_grid_search("logistic_regression", "word_unigram", small_train.text, small_train.y.to_numpy(), n_jobs=1)
    assert {"clf__C", "clf__class_weight"} <= set(lr.best_params_)
    assert set(lr.cv_results_["param_clf__class_weight"]) == {None, "balanced"}


def test_cv_is_stratified_and_deterministic(small_train):
    folds_a = [te.tolist() for _, te in make_cv().split(small_train.text, small_train.y)]
    folds_b = [te.tolist() for _, te in make_cv().split(small_train.text, small_train.y)]
    assert folds_a == folds_b
    for te in folds_a:
        assert abs(small_train.y.iloc[te].mean() - small_train.y.mean()) < 0.02


def test_vectorizer_is_fitted_on_training_data_only():
    """No leakage: a word that only occurs in held-out data must be absent from the vocabulary."""
    train = ["free prize call now", "see you later", "win cash today", "ok lunch at home"]
    pipe = build_pipeline("word_unigram", MultinomialNB()).fit(train, [1, 0, 1, 0])
    vocab = pipe.named_steps["features"].vocabulary_
    assert "zebraword" not in vocab
    pipe.predict(["zebraword appears only in test"])
    assert "zebraword" not in pipe.named_steps["features"].vocabulary_


def test_selection_uses_cv_f1():
    summary = pd.DataFrame({"model": ["naive_bayes"] * 2, "features": ["word_unigram", "char_ngram"],
                            "cv_f1_mean": [0.90, 0.95], "cv_recall_mean": [0.9, 0.8]})
    assert select_final(summary, "naive_bayes").features == "char_ngram"


def test_metric_helpers():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0, 1, 1, 1, 0])
    m = spam_metrics(y, p)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 2)
    assert m["spam_precision"] == pytest.approx(2 / 3) and m["spam_recall"] == pytest.approx(2 / 3)
    assert spam_metrics(y, np.zeros(5, int))["spam_f1"] == 0       # always-ham baseline
    assert mcnemar_exact(y, p, p)["p_value"] == 1.0


def test_unusual_spelling_detector():
    assert has_unusual_spelling("FR33 entry") and has_unusual_spelling("see u 2nite")
    assert not has_unusual_spelling("see you on the 2nd") and not has_unusual_spelling("hello")


# ---------------------------------------------------------------- outputs --- #
def test_saved_experiment_outputs_are_complete():
    summary = pd.read_csv(config.METRICS_DIR / "cv_summary.csv")
    assert len(summary) == len(FEATURE_CONFIGS) * len(config.MODEL_NAMES)
    assert summary[["cv_f1_mean", "cv_recall_mean", "cv_precision_mean"]].apply(lambda s: s.between(0, 1)).all().all()
    selection = json.loads((config.METRICS_DIR / "selection.json").read_text(encoding="utf-8"))
    for m in config.MODEL_NAMES:
        best = summary[summary.model == m].cv_f1_mean.max()
        assert selection[m]["cv_f1_mean"] == pytest.approx(best)
        assert config.model_path(m).exists()


def test_test_metrics_consistent_with_confusion_matrix():
    tm = json.loads((config.METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    for key, r in tm["results"].items():
        assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == tm["test_size"]
        assert r["fn"] + r["tp"] == tm["test_spam"]
        assert r["accuracy"] == pytest.approx((r["tn"] + r["tp"]) / tm["test_size"])
    base = tm["results"]["always_ham"]
    assert base["spam_recall"] == 0 and base["accuracy"] == pytest.approx(1 - tm["test_spam"] / tm["test_size"])


def test_feature_interpretation_from_trained_model():
    import joblib
    lr = joblib.load(config.model_path("logistic_regression"))
    top = top_lr_features(lr, k=10)
    assert (top[top["class"] == "spam"].coefficient > 0).all()
    assert (top[top["class"] == "ham"].coefficient < 0).all()
    assert len(top) == 20


def test_error_analysis_has_genuine_errors():
    errors = pd.read_csv(config.RESULTS_DIR / "error_analysis.csv")
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", keep_default_na=False)
    assert len(errors) >= 10
    assert {"false_positive", "false_negative"} <= set(errors.error_type)
    for m in config.MODEL_NAMES:
        n_wrong = int((pred[f"pred_{m}"] != pred.y_true).sum())
        assert (errors.model == m).sum() == n_wrong
    assert ((errors.actual == "ham") == (errors.error_type == "false_positive")).all()
    assert (errors.actual != errors.predicted).all()


def test_figures_exist():
    for name in ["class_distribution.png", "confusion_matrix_naive_bayes.png",
                 "confusion_matrix_logistic_regression.png", "model_comparison_cv.png",
                 "test_metrics_comparison.png", "lr_top_features_final.png", "lr_top_features_word.png",
                 "controlled_comparison_cv.png", "controlled_test_metrics.png",
                 "confusion_matrix_controlled_naive_bayes.png", "confusion_matrix_controlled_logistic_regression.png"]:
        assert (config.FIGURES_DIR / name).stat().st_size > 10_000


# ------------------------------------------------- controlled comparison --- #
from src import controlled_comparison as cc  # noqa: E402


def test_shared_candidates_enumerate_every_concrete_setting():
    cands = cc.shared_feature_candidates()
    expected = sum(max(1, len(list(__import__("sklearn.model_selection", fromlist=["ParameterGrid"])
                                    .ParameterGrid(spec["grid"])))) for spec in FEATURE_CONFIGS.values())
    assert len(cands) == expected == 8
    assert len({c["id"] for c in cands}) == len(cands)


@pytest.mark.parametrize("cand", cc.shared_feature_candidates(), ids=lambda c: c["id"])
def test_matched_pipelines_have_identical_feature_settings(cand):
    nb = cc.build_matched_pipeline(cand, "naive_bayes")
    lr = cc.build_matched_pipeline(cand, "logistic_regression")
    settings = cc.assert_identical_features(nb, lr)
    for key, value in cand["params"].items():
        assert settings[key] == list(value)


def test_different_char_ranges_are_detected():
    cands = {c["id"]: c for c in cc.shared_feature_candidates()}
    nb = cc.build_matched_pipeline(cands["word_char_2-4"], "naive_bayes")
    lr = cc.build_matched_pipeline(cands["word_char_2-5"], "logistic_regression")
    with pytest.raises(AssertionError, match="ngram_range"):
        cc.assert_identical_features(nb, lr)


def test_shared_setting_rule_is_symmetric_and_cv_only():
    summary = pd.DataFrame({
        "setting": ["a", "a", "b", "b"], "model": ["naive_bayes", "logistic_regression"] * 2,
        "cv_f1_mean": [0.90, 0.99, 0.95, 0.95], "cv_recall_mean": [0.9, 0.9, 0.9, 0.9]})
    selected, ranking = cc.select_shared_setting(summary, ["a", "b"])
    assert selected == "b"                    # best mean of both models, not the best single model
    assert ranking.iloc[0].mean_cv_f1 == pytest.approx(0.95)


def test_saved_matched_models_use_identical_features():
    result = cc.load_result()
    nb, lr = cc.load_matched_model("naive_bayes"), cc.load_matched_model("logistic_regression")
    settings = cc.assert_identical_features(nb, lr)          # parameters AND fitted vocabulary
    assert settings == result["feature_settings"] and result["feature_settings_identical"] is True
    assert result["n_features"]["naive_bayes"] == result["n_features"]["logistic_regression"] == len(
        nb.named_steps["features"].get_feature_names_out())
    assert {k: v for k, v in nb.get_params().items() if k.startswith("clf__alpha")} ==         {"clf__alpha": result["classifier_params"]["naive_bayes"]["clf__alpha"]}
    assert lr.named_steps["clf"].C == result["classifier_params"]["logistic_regression"]["clf__C"]


def test_selected_shared_setting_matches_training_cv_ranking():
    summary = pd.read_csv(cc.SUMMARY_FILE)
    order = [c["id"] for c in cc.shared_feature_candidates()]
    selected, _ = cc.select_shared_setting(summary, order)
    assert selected == cc.load_result()["selected_setting"]
    assert len(summary) == len(order) * len(config.MODEL_NAMES)


def test_paired_cv_compares_identical_representations():
    paired = pd.read_csv(cc.PAIRED_FILE)
    assert len(paired) == len(cc.shared_feature_candidates())
    assert paired.identical_feature_settings.all()
    assert paired.selected_shared_setting.sum() == 1
    assert paired.loc[paired.selected_shared_setting, "setting"].item() == cc.load_result()["selected_setting"]
    summary = pd.read_csv(cc.SUMMARY_FILE)
    for _, r in paired.iterrows():
        nb = summary[(summary.setting == r.setting) & (summary.model == "naive_bayes")].iloc[0]
        lr = summary[(summary.setting == r.setting) & (summary.model == "logistic_regression")].iloc[0]
        assert nb.feature_params == lr.feature_params and nb.n_features == lr.n_features
        assert r.lr_minus_nb_f1 == pytest.approx(lr.cv_f1_mean - nb.cv_f1_mean)


def test_controlled_test_results_are_stored_separately_and_consistent():
    tm = json.loads((config.METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    ctrl = tm["controlled_comparison"]
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", keep_default_na=False)
    assert ctrl["feature_settings_identical"] is True
    assert ctrl["selected_setting"] == cc.load_result()["selected_setting"]
    for m, r in ctrl["results"].items():
        assert r["comparison"] == "controlled_matched_features"
        assert r["feature_setting"] == ctrl["feature_setting"]
        assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == tm["test_size"]
        assert int(((pred[f"pred_controlled_{m}"] == 1) & (pred.y_true == 1)).sum()) == r["tp"]
        assert int(((pred[f"pred_controlled_{m}"] == 1) & (pred.y_true == 0)).sum()) == r["fp"]
    # the independently optimised results really do use the settings recorded for them
    import joblib
    ind = [cc.feature_settings(joblib.load(config.model_path(m))) for m in config.MODEL_NAMES]
    assert tm["independently_optimised"]["feature_settings_identical"] == (ind[0] == ind[1])
    table = pd.read_csv(config.RESULTS_DIR / "model_comparison.csv")
    assert set(table.comparison) == {"baseline", "independently_optimised", "controlled_matched_features"}
