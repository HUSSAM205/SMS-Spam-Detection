"""Regression tests for the two audited bugs.

1. Long input: the app must never silently drop input or show an old
   prediction for new text (validation happens before prediction).
2. Model Performance tab: the top features must come from the selected model.
"""
import joblib
import numpy as np
import pytest

from src import config
from src.explain import feature_table, model_weights, top_features
from src.predict import MAX_CHARS, InputTooLongError, SpamPredictor, validate_input

SPAM = "URGENT! You have won a £1000 cash prize. Call 09061701461 now to claim. T&Cs apply"
HAM = "Hey, are we still on for dinner tonight?"


# ------------------------------------------------------------ validation --- #
@pytest.mark.parametrize("bad", ["", " ", "   \n\t ", None, "\x00\x00"])
def test_validate_rejects_empty_and_whitespace(bad):
    with pytest.raises(ValueError, match="Please enter a message"):
        validate_input(bad)


@pytest.mark.parametrize("n", [1, 160, MAX_CHARS])
def test_validate_accepts_up_to_the_limit(n):
    text = "a" * n
    assert validate_input(text) == text


@pytest.mark.parametrize("n", [MAX_CHARS + 1, 20_000, 250_000])
def test_validate_rejects_over_the_limit_with_clear_message(n):
    with pytest.raises(InputTooLongError) as exc:
        validate_input("b" * n)
    assert f"{n:,}" in str(exc.value) and f"{MAX_CHARS:,}" in str(exc.value)
    assert "No prediction was made" in str(exc.value)
    assert isinstance(exc.value, ValueError)          # existing `except ValueError` handlers still catch it


def test_validate_counts_after_stripping_and_keeps_unicode():
    assert validate_input("  " + "x" * MAX_CHARS + "  \n") == "x" * MAX_CHARS
    emoji = "😀🎉 ¿qué tal? ✓ café"
    assert validate_input(emoji) == emoji


def test_predictor_api_truncation_behaviour_unchanged():
    """The CLI/API keep truncating (documented) - only the app rejects."""
    p = SpamPredictor("naive_bayes").predict("hello " * 2000)
    assert p.truncated


# ---------------------------------------------------- model-specific features --- #
@pytest.mark.parametrize("model_name", config.MODEL_NAMES)
def test_top_features_come_from_the_selected_model(model_name):
    pipe = joblib.load(config.model_path(model_name))
    top = top_features(pipe, k=10)
    assert set(top.model) == {model_name}
    weights, _, _ = model_weights(pipe)
    table = feature_table(pipe)
    assert len(table) == len(weights) == pipe.named_steps["clf"].n_features_in_
    lookup = dict(zip(table.feature + "|" + table.feature_type, weights))
    for r in top.itertuples():                       # every displayed feature exists in THIS model's vocabulary
        assert lookup[f"{r.feature}|{r.feature_type}"] == pytest.approx(r.weight)
    assert (top[top["class"] == "spam"].weight > 0).all() and (top[top["class"] == "ham"].weight < 0).all()


def test_nb_and_lr_top_features_differ_and_use_correct_weights():
    nb = joblib.load(config.model_path("naive_bayes"))
    lr = joblib.load(config.model_path("logistic_regression"))
    w_nb, b_nb, _ = model_weights(nb)
    w_lr, b_lr, _ = model_weights(lr)
    clf_nb, clf_lr = nb.named_steps["clf"], lr.named_steps["clf"]
    assert np.allclose(w_nb, clf_nb.feature_log_prob_[1] - clf_nb.feature_log_prob_[0])
    assert np.allclose(w_lr, clf_lr.coef_.ravel()) and b_lr == pytest.approx(clf_lr.intercept_[0])
    # the final models use different char ranges, hence different vocabularies
    assert len(w_nb) != len(w_lr)
    assert top_features(nb, 15).feature.tolist() != top_features(lr, 15).feature.tolist()


def test_top_features_reject_unsupported_or_invalid():
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    from src.feature_extraction import build_pipeline
    pipe = build_pipeline("word_unigram", LinearSVC()).fit(["free prize now", "see you later"], [1, 0])
    with pytest.raises(TypeError, match="No explanation method"):
        top_features(pipe)
    with pytest.raises(ValueError):
        top_features(joblib.load(config.model_path("naive_bayes")), k=0)
    assert isinstance(pipe, Pipeline)


@pytest.mark.parametrize("feature", ["word_unigram", "word_bigram", "char_ngram", "word_char"])
def test_top_features_work_for_every_feature_configuration(feature):
    for model_name in config.MODEL_NAMES:
        pipe = joblib.load(config.MODELS_DIR / "cv_best" / f"{model_name}__{feature}.joblib")
        top = top_features(pipe, k=5)
        assert len(top) == 10
        if feature == "char_ngram":
            assert set(top.feature_type) == {"char_ngram"}
        if feature in ("word_unigram", "word_bigram"):
            assert "char_ngram" not in set(top.feature_type)


# ------------------------------------------------------------------- app --- #
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)


def _verdicts(at):
    return [m.value for m in at.markdown if "<div class='result-card" in m.value]


def test_app_text_area_has_no_frontend_char_limit():
    """Streamlit's front end silently ignores edits beyond max_chars - so it must not be set."""
    at = _app().run()
    assert at.text_area(key="message").max_chars in (None, 0)


@pytest.mark.parametrize("n", [MAX_CHARS + 1, 60_000])
def test_app_rejects_long_input_and_clears_previous_result(n):
    at = _app().run()
    at.text_area(key="message").input(SPAM).run()
    at.button[0].click().run()
    assert any(">SPAM<" in v for v in _verdicts(at))
    at.text_area(key="message").input("hello friend " * (n // 13 + 1)).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("limit is 5,000 characters" in e.value for e in at.error)
    assert _verdicts(at) == []                        # the old SPAM verdict is gone
    assert "last_result" not in at.session_state


def test_app_accepts_exactly_the_limit():
    at = _app().run()
    at.text_area(key="message").input(("see you later " * 400)[:MAX_CHARS]).run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any(">HAM<" in v for v in _verdicts(at))


def test_app_never_shows_old_prediction_for_edited_text():
    at = _app().run()
    at.text_area(key="message").input(SPAM).run()
    at.button[0].click().run()
    assert any(">SPAM<" in v for v in _verdicts(at))
    at.text_area(key="message").input(HAM).run()       # edited, Detect NOT pressed
    assert _verdicts(at) == []
    assert any("changed after the last detection" in i.value for i in at.info)
    at.button[0].click().run()
    assert any(">HAM<" in v for v in _verdicts(at))


def test_app_consecutive_and_repeated_predictions_follow_current_text():
    at = _app().run()
    for text, verdict in ((SPAM, ">SPAM<"), (HAM, ">HAM<"), (SPAM, ">SPAM<"), (SPAM, ">SPAM<")):
        at.text_area(key="message").input(text).run()
        at.button[0].click().run()
        verdicts = _verdicts(at)
        assert len(verdicts) == 1 and verdict in verdicts[0]
        assert at.session_state["last_result"]["text"] == text


@pytest.mark.parametrize("text", ["😀🎉🎉", "a", "¿Nos vemos mañana en el café? ✓"])
def test_app_handles_unicode_short_and_emoji_input(text):
    at = _app().run()
    at.text_area(key="message").input(text).run()
    at.button[0].click().run()
    assert not at.exception
    assert len(_verdicts(at)) == 1


def test_app_whitespace_only_input_warns_and_clears():
    at = _app().run()
    at.text_area(key="message").input(SPAM).run()
    at.button[0].click().run()
    at.text_area(key="message").input("   \n  ").run()
    at.button[0].click().run()
    assert any("Please enter a message" in w.value for w in at.warning)
    assert _verdicts(at) == []


def _perf_texts(at):
    return [m.value for m in at.tabs[1].markdown] + [c.value for c in at.tabs[1].caption]


def test_app_performance_tab_features_follow_model_selection():
    at = _app().run()                                   # default: Logistic Regression
    texts = " ".join(_perf_texts(at))
    assert "Most influential features - Logistic Regression" in texts
    assert "Saved evaluation figures: Logistic Regression coefficients" in [e.label for e in at.tabs[1].expander]
    at.sidebar.radio[0].set_value("naive_bayes").run()
    assert not at.exception
    texts = " ".join(_perf_texts(at))
    assert "Most influential features - Multinomial Naive Bayes" in texts
    assert "Naive Bayes weight" in texts and "Logistic Regression weight" not in texts
    assert not any("Logistic Regression coefficients" in e.label for e in at.tabs[1].expander)
    at.sidebar.radio[0].set_value("logistic_regression").run()     # and back again
    assert "Most influential features - Logistic Regression" in " ".join(_perf_texts(at))


def _chart_data(at):
    """Decode the data actually sent to the browser for the Performance-tab feature chart."""
    import pyarrow as pa
    charts = at.tabs[1].get("vega_lite_chart")
    assert len(charts) == 1
    (ds,) = charts[0].proto.datasets
    return pa.ipc.open_stream(ds.data.data).read_all().to_pandas()


def test_app_feature_chart_data_matches_selected_model_after_switching():
    """The rendered chart must equal the selected model's own top features - also after switching back and forth
    (guards against cached values surviving a model switch)."""
    expected = {m: top_features(joblib.load(config.model_path(m)), 15) for m in config.MODEL_NAMES}
    assert not expected["naive_bayes"].feature.equals(expected["logistic_regression"].feature)
    at = _app().run()
    for model_name in ("logistic_regression", "naive_bayes", "logistic_regression", "naive_bayes"):
        at.sidebar.radio[0].set_value(model_name).run()
        assert not at.exception
        shown = _chart_data(at)
        assert set(shown.model) == {model_name}
        assert shown.feature.tolist() == expected[model_name].feature.tolist()
        assert np.allclose(shown.weight, expected[model_name].weight)
