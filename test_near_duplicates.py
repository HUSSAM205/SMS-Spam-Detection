"""Near-duplicate robustness analysis: method, separation from the official evaluation, saved outputs."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src import near_duplicates as nd
from src.data_loader import load_split


def test_nearest_neighbour_similarity_on_toy_data():
    train = ["WIN a £500 prize call 09061701461 now", "see you at lunch tomorrow", "ok lor"]
    test = ["WIN a £500 prize call 09061709999 now",      # same template, different number
            "completely unrelated words here", "see you at lunch tomorrow"]
    out = nd.nearest_training_neighbours(train, test)
    assert out.nn_train_index.tolist()[0] == 0 and out.nn_similarity[0] > 0.95   # number normalised away
    assert out.nn_similarity[2] == pytest.approx(1.0)
    assert out.nn_similarity[1] < nd.PRIMARY_THRESHOLD
    assert ((out.nn_similarity >= 0) & (out.nn_similarity <= 1 + 1e-9)).all()


def test_invalid_inputs():
    with pytest.raises(KeyError):
        nd.nearest_training_neighbours(["a b"], ["a b"], method="nope")
    with pytest.raises(ValueError):
        nd.nearest_training_neighbours([], ["a"])
    pred = pd.DataFrame({"y_true": [1, 0], **{f"pred_{m}": [1, 0] for m in config.MODEL_NAMES},
                         **{f"pred_controlled_{m}": [1, 0] for m in config.MODEL_NAMES}})
    with pytest.raises(ValueError):
        nd.subset_metrics(pred, np.array([True]))


def test_subsets_partition_the_full_test_set():
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", keep_default_na=False)
    rng = np.random.default_rng(0)
    mask = rng.random(len(pred)) < 0.1
    res = nd.subset_metrics(pred, mask)
    for set_name in nd.PRED_SETS:
        for m in config.MODEL_NAMES:
            full, a, b = (res[set_name][m][k] for k in ("full_test_set", "without_near_duplicates",
                                                        "near_duplicates_only"))
            for k in ("tn", "fp", "fn", "tp", "n", "n_spam"):
                assert full[k] == a[k] + b[k]


def test_full_test_set_metrics_equal_official_results():
    """The robustness module reads the official predictions; on the full set it must reproduce test_metrics.json."""
    tm = json.loads((config.METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", keep_default_na=False)
    res = nd.subset_metrics(pred, np.zeros(len(pred), bool))
    for m in config.MODEL_NAMES:
        full = res["independently_optimised"][m]["full_test_set"]
        for k in ("accuracy", "spam_precision", "spam_recall", "spam_f1", "tn", "fp", "fn", "tp"):
            assert full[k] == pytest.approx(tm["results"][m][k])
        ctrl = res["controlled_matched_features"][m]["full_test_set"]
        assert ctrl["spam_f1"] == pytest.approx(tm["controlled_comparison"]["results"][m]["spam_f1"])


def test_saved_robustness_results_are_reproducible_and_separate():
    saved = json.loads(nd.RESULT_FILE.read_text(encoding="utf-8"))
    assert saved["primary_threshold"] == nd.PRIMARY_THRESHOLD and saved["primary_method"] == nd.PRIMARY_METHOD
    assert "official evaluation" in saved["purpose"] and saved["limitations"]
    train, test = load_split()
    sims = nd.nearest_training_neighbours(train.text, test.text).nn_similarity.to_numpy()
    near = sims >= nd.PRIMARY_THRESHOLD
    y = test.y.to_numpy()
    assert saved["near_duplicates"]["spam"] == int((near & (y == 1)).sum())
    assert saved["near_duplicates"]["ham"] == int((near & (y == 0)).sum())
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", keep_default_na=False)
    again = nd.subset_metrics(pred, near)
    assert json.loads(json.dumps(again)) == saved["metrics_remove_all_near_duplicates"]
    # the official numbers are still the reported ones (not replaced by the filtered ones)
    tm = json.loads((config.METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    assert tm["results"]["naive_bayes"]["spam_f1"] == pytest.approx(0.962962962962963)
    assert tm["results"]["logistic_regression"]["spam_f1"] == pytest.approx(0.9523809523809523)


def test_sensitivity_table_is_monotone_in_threshold():
    sens = pd.read_csv(nd.SENSITIVITY_FILE)
    for (method, model), g in sens.groupby(["method", "model"]):
        g = g.sort_values("threshold")
        assert g.near_dup_spam.is_monotonic_decreasing          # higher threshold -> fewer flagged
        assert (g.remaining_spam + g.near_dup_spam == 96).all()
    assert set(sens.method) == set(nd.METHODS)


def test_pairs_file_masks_personal_data():
    pairs = pd.read_csv(nd.PAIRS_FILE, keep_default_na=False)
    assert pairs.near_duplicate.all() and (pairs.nn_similarity >= nd.PRIMARY_THRESHOLD).all()
    import re
    phone = re.compile(r"\d(?:[ -]?\d){6,}")
    assert not pairs.test_message_masked.str.contains(phone).any()
    assert not pairs.train_neighbour_masked.str.contains(phone).any()


def test_figure_exists():
    assert nd.FIGURE_FILE.stat().st_size > 10_000
