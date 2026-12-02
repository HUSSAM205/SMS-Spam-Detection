"""Saved-model loading, real-time prediction and the Streamlit app."""
import joblib
import numpy as np
import pytest

from src import config
from src.data_loader import load_split
from src.predict import MAX_CHARS, SpamPredictor

SPAM = [
    "URGENT! You have won a £1000 cash prize. Call 09061701461 now to claim. T&Cs apply",
    "FREE entry into our weekly competition! Txt WIN to 80086 to receive your prize",
    "Congratulations, you have been selected for a free holiday. Reply YES to 85233 now",
]
HAM = [
    "Hey, are we still on for dinner tonight?",
    "I'll be home late, can you feed the cat?",
    "Ok see you at the station in 10 mins",
]


@pytest.fixture(scope="module", params=config.MODEL_NAMES)
def predictor(request):
    return SpamPredictor(request.param)


def test_model_files_and_metadata(predictor):
    assert predictor.metadata["features"] and predictor.metadata["best_params"]
    assert predictor.metadata["positive_class"] == "spam"
    assert list(predictor.pipeline.classes_) == [0, 1]


@pytest.mark.parametrize("text", SPAM)
def test_spam_examples(predictor, text):
    p = predictor.predict(text)
    assert p.label == "spam" and p.spam_probability >= 0.5


@pytest.mark.parametrize("text", HAM)
def test_ham_examples(predictor, text):
    p = predictor.predict(text)
    assert p.label == "ham" and p.spam_probability < 0.5


def test_probabilities_are_valid(predictor):
    for p in predictor.predict_many(SPAM + HAM):
        assert 0.0 <= p.spam_probability <= 1.0
        assert p.spam_probability + p.ham_probability == pytest.approx(1.0)
        assert p.confidence >= 0.5


@pytest.mark.parametrize("bad", ["", "   ", None, "\n\t"])
def test_empty_input_rejected(predictor, bad):
    with pytest.raises(ValueError):
        predictor.predict(bad)


def test_unexpected_input_handled(predictor):
    assert predictor.predict(12345).label in {"spam", "ham"}
    assert predictor.predict("😀🎉 ¿qué? ✓✓✓").label in {"spam", "ham"}
    long = predictor.predict("hello " * 5000)
    assert long.truncated and len("hello " * 5000) > MAX_CHARS


def test_serialization_roundtrip_reproduces_test_predictions(tmp_path):
    """Loaded model == saved predictions on the test set (no serialisation drift)."""
    import pandas as pd
    _, test = load_split()
    saved = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", keep_default_na=False)
    for m in config.MODEL_NAMES:
        pipe = joblib.load(config.model_path(m))
        joblib.dump(pipe, tmp_path / "copy.joblib")
        again = joblib.load(tmp_path / "copy.joblib")
        assert np.array_equal(again.predict(test.text), saved[f"pred_{m}"].to_numpy())
        assert np.allclose(again.predict_proba(test.text)[:, 1], saved[f"p_spam_{m}"].to_numpy(), atol=1e-9)


# ------------------------------------------------------------------- app --- #
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)


def test_app_starts_without_errors():
    at = _app().run()
    assert not at.exception
    assert at.title[0].value == "SMS Spam Detection"
    # Was `len(at.tabs) == 4`; the approved Text exploration feature adds a fifth tab. Checking the exact
    # labels keeps every original tab verified by name (stricter than a count).
    assert [t.label for t in at.tabs] == ["Detect", "Model performance", "Model comparison",
                                          "Text exploration", "How it works"]


def test_app_detects_spam_and_ham():
    at = _app().run()
    at.text_area(key="message").input(SPAM[0]).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("SPAM" in m.value for m in at.markdown)
    at.text_area(key="message").input(HAM[0]).run()
    at.button[0].click().run()
    assert any(">HAM<" in m.value for m in at.markdown)


def test_app_handles_empty_input():
    at = _app().run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Please enter a message" in w.value for w in at.warning)


def test_app_example_button_and_model_switch():
    at = _app().run()
    at.button[1].click().run()                     # first example button
    assert "CONGRATULATIONS" in at.text_area(key="message").value
    at.sidebar.radio[0].set_value("naive_bayes").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("SPAM" in m.value for m in at.markdown)


def test_app_comparison_tab_separates_controlled_and_independent():
    at = _app().run()
    assert not at.exception
    headers = [h.value for h in at.subheader]
    assert any("Controlled comparison" in h for h in headers)
    assert any("Independently optimised" in h for h in headers)
    assert any("parameters are identical for both models" in s.value for s in at.success)
    assert any("do **not** use identical features" in w.value for w in at.warning)
    assert any("Answer (computed from the saved results)" in i.value for i in at.info)
