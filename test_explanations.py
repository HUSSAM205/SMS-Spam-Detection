"""Per-message prediction explanations (src/explain.py) and their app integration."""
import glob
import math

import joblib
import numpy as np
import pytest

from src import config
from src.explain import (Explanation, explain_text, highlight_html, normalize_with_offsets, top_features,
                         words_without_features)
from src.predict import SpamPredictor
from src.preprocessing import normalize_text

SPAM = "FR33 entry!! W1N a brand new mobile 2day. Reply YES to 85023 or visit www.win-prizes-now.com"
HAM = "Hey, are we still meeting for lunch at 1? I'll be a bit late, sorry!"
MESSAGES = [SPAM, HAM, "Ok see you at home later", "win win win WIN!! free free", "Call +44 7808 726 822 now",
            "😀🎉", "zzqxv blorpt", "mail me at a.b@example.com or http://x.co.uk/a?b=1 :)", "£1.50 per msg, 150p"]
ALL_PIPELINES = sorted({*map(str, (config.model_path(m) for m in config.MODEL_NAMES)),
                        *glob.glob(str(config.MODELS_DIR / "cv_best" / "*.joblib")),
                        *glob.glob(str(config.MODELS_DIR / "matched" / "*.joblib"))})


@pytest.fixture(scope="module", params=ALL_PIPELINES, ids=lambda p: p.split("models")[-1])
def pipe(request):
    return joblib.load(request.param)


@pytest.fixture(scope="module", params=config.MODEL_NAMES)
def predictor(request):
    return SpamPredictor(request.param)


def test_explanation_reproduces_model_output_exactly(pipe):
    """bias + sum(contributions) == the model's own log-odds, for every config incl. char n-grams."""
    for text in MESSAGES:
        exp = explain_text(pipe, text)
        assert exp.check_error < 1e-9
        clf = pipe.named_steps["clf"]
        X = pipe[:-1].transform([text])
        if hasattr(clf, "decision_function"):
            expected = clf.decision_function(X)[0]
        else:
            jll = clf.predict_joint_log_proba(X)[0]
            expected = jll[1] - jll[0]
        assert exp.bias + exp.contributions.contribution.sum() == pytest.approx(expected, abs=1e-9)


def test_explanation_matches_prediction_and_does_not_change_it(pipe):
    for text in MESSAGES:
        before = pipe.predict_proba([text])[0, 1]
        exp = explain_text(pipe, text)
        after = pipe.predict_proba([text])[0, 1]
        assert before == after == exp.spam_probability
        assert (exp.label == "spam") == (pipe.predict([text])[0] == 1)
        if exp.label == "spam":                         # sign of the log-odds agrees with the 0.5 threshold
            assert exp.log_odds >= 0
        else:
            assert exp.log_odds < 0


def test_contributions_are_value_times_weight_of_active_features_only(pipe):
    exp = explain_text(pipe, SPAM)
    c = exp.contributions
    assert (c.value > 0).all()
    assert np.allclose(c.contribution, c.value * c.weight)
    assert len(c) == pipe[:-1].transform([SPAM]).nnz


def test_predictor_explain_spam_and_ham(predictor):
    spam, ham = predictor.explain(SPAM), predictor.explain(HAM)
    assert spam.label == predictor.predict(SPAM).label == "spam"
    assert ham.label == predictor.predict(HAM).label == "ham"
    assert spam.spam_total > abs(spam.ham_total)                 # spam side dominates a spam verdict
    assert (spam.indicators("spam").contribution > 0).all()
    assert (ham.indicators("ham").contribution < 0).all()
    assert spam.model == predictor.model_name
    assert spam.threshold == predictor.threshold


def test_model_switching_gives_model_specific_explanations():
    nb, lr = SpamPredictor("naive_bayes").explain(SPAM), SpamPredictor("logistic_regression").explain(SPAM)
    assert nb.model == "naive_bayes" and lr.model == "logistic_regression"
    assert nb.bias != lr.bias
    assert not np.allclose(nb.contributions.sort_values("feature").contribution.head(5),
                           lr.contributions.sort_values("feature").contribution.head(5))


def test_empty_feature_vector_and_unseen_words(predictor):
    exp = predictor.explain("😀🎉")
    assert exp.contributions.empty
    assert exp.log_odds == pytest.approx(exp.bias)              # only the constant term remains
    assert any("vocabulary" in n for n in exp.notes)

def test_unseen_word_word_model_vs_char_model():
    """An out-of-vocabulary word has no influence on a word-only model, but a character-n-gram model can
    still score it through known sub-word patterns (this is the point of char n-grams)."""
    word = explain_text(joblib.load(config.MODELS_DIR / "cv_best" / "naive_bayes__word_unigram.joblib"),
                        "hello zzqxvblorp")
    assert words_without_features(word) == ["zzqxvblorp"]
    assert "zzqxvblorp" not in set(word.contributions.feature)
    char = explain_text(joblib.load(config.model_path("naive_bayes")), "hello zzqxvblorp")
    w = next(x for x in char.words if x["text"] == "zzqxvblorp")
    assert w["n_features"] > 0 and set(char.contributions.feature_type) >= {"char_ngram"}
    assert "zzqxvblorp" not in set(char.contributions.feature)          # the whole word itself is unknown


def test_repeated_words_share_their_contribution():
    pipe = joblib.load(config.MODELS_DIR / "cv_best" / "logistic_regression__word_unigram.joblib")
    exp = explain_text(pipe, "free free free")
    assert len(exp.contributions) == 1                         # one feature, counted via sublinear TF
    scores = [w["score"] for w in exp.words]
    assert len(scores) == 3 and np.allclose(scores, scores[0])
    assert sum(scores) == pytest.approx(exp.contributions.contribution.iat[0])


def test_word_scores_add_up_to_feature_contributions(pipe):
    for text in MESSAGES:
        exp = explain_text(pipe, text)
        if exp.highlight_available:
            assert math.isclose(sum(w["score"] for w in exp.words), exp.contributions.contribution.sum(),
                                rel_tol=1e-6, abs_tol=1e-9)


def test_char_ngram_configuration_reports_char_features_only():
    pipe = joblib.load(config.MODELS_DIR / "cv_best" / "naive_bayes__char_ngram.joblib")
    exp = explain_text(pipe, SPAM)
    assert set(exp.contributions.feature_type) == {"char_ngram"}
    assert exp.highlight_available
    assert "<url>" in "".join(exp.contributions.feature)       # placeholder symbols are shown readably


def test_offsets_map_back_to_original_text_and_punctuation():
    text = "WIN £100!! Call 0871-872-9758 or visit www.x.com, ok?"
    words = normalize_with_offsets(text)
    assert " ".join(w for w, _, _ in words) == normalize_text(text)
    spans = [(a, b) for _, a, b in words]
    assert all(a < b for a, b in spans) and all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    assert text[spans[[w for w, _, _ in words].index("<phone>")][0]:].startswith("0871-872-9758")
    assert normalize_with_offsets("İstanbul") is None           # lowercasing changes length -> no highlight


def test_highlight_html_escapes_user_text_and_never_nests():
    text = "<script>alert(1)</script> & win"
    exp = explain_text(joblib.load(config.model_path("logistic_regression")), text)
    html = highlight_html(text, exp.words)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert html.count("<span") == html.count("</span>") == len(exp.words)


def test_invalid_inputs_and_missing_model_information():
    pipe = joblib.load(config.model_path("naive_bayes"))
    for bad in ["", "   ", None, 5]:
        with pytest.raises(ValueError):
            explain_text(pipe, bad)
    with pytest.raises(ValueError):
        explain_text(pipe, "hi", threshold=1.5)
    from sklearn.svm import LinearSVC
    from src.feature_extraction import build_pipeline
    svc = build_pipeline("word_unigram", LinearSVC()).fit(["free prize now", "see you later"], [1, 0])
    with pytest.raises(TypeError):
        explain_text(svc, "free prize")


def test_explanation_is_reproducible(predictor):
    a, b = predictor.explain(SPAM), predictor.explain(SPAM)
    assert a.contributions.equals(b.contributions) and a.words == b.words


def test_explanation_uses_same_cleaning_as_prediction(predictor):
    padded = "\x00  " + SPAM + "  \n"
    assert predictor.explain(padded).spam_probability == predictor.predict(padded).spam_probability


def test_explanation_dataclass_totals():
    import pandas as pd
    c = pd.DataFrame({"feature": ["a", "b"], "contribution": [1.5, -0.5]})
    e = Explanation(model="m", label="spam", spam_probability=.7, threshold=.5, log_odds=1.0, bias=0.0,
                    contributions=c, check_error=0.0)
    assert e.spam_total == 1.5 and e.ham_total == -0.5
    assert e.indicators("ham").feature.tolist() == ["b"]


# ------------------------------------------------------------------- app --- #
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)


def test_app_shows_explanation_consistent_with_verdict():
    at = _app().run()
    at.text_area(key="message").input(SPAM).run()
    at.button[0].click().run()
    assert not at.exception
    labels = [e.label for e in at.tabs[0].expander]
    assert "Why this prediction? (explanation)" in labels
    texts = " ".join(m.value for m in at.tabs[0].markdown)
    assert "Logistic Regression predicted SPAM" in texts
    assert "Spam indicators" in texts and "Ham indicators" in texts
    exp = SpamPredictor("logistic_regression").explain(SPAM)
    assert [m.value for m in at.tabs[0].metric if m.label == "Total log-odds"] == [f"{exp.log_odds:+.2f}"]


def test_app_explanation_follows_model_switch():
    at = _app().run()
    at.text_area(key="message").input(HAM).run()
    at.button[0].click().run()
    at.sidebar.radio[0].set_value("naive_bayes").run()
    assert not at.exception
    texts = " ".join(m.value for m in at.tabs[0].markdown)
    assert "Multinomial Naive Bayes predicted HAM" in texts
    exp = SpamPredictor("naive_bayes").explain(HAM)
    assert [m.value for m in at.tabs[0].metric if m.label == "Total log-odds"] == [f"{exp.log_odds:+.2f}"]


def test_app_explanation_for_text_without_known_features():
    at = _app().run()
    at.text_area(key="message").input("😀🎉").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("only on the model's constant term" in i.value for i in at.tabs[0].info)


def test_local_explanation_lists_only_features_present_in_the_message():
    """Per-message explanations are not global rankings: every listed feature occurs in THIS message,
    while the global top features of the same model include features that do not."""
    pipe = joblib.load(config.model_path("logistic_regression"))
    local = explain_text(pipe, HAM)
    norm = normalize_text(HAM)
    present = set()
    for name, vec in pipe.named_steps["features"].transformer_list:
        present |= {(name, g) for g in vec.build_analyzer()(norm)}
    assert {(r.block, r.raw) for r in local.contributions.itertuples()} <= present
    global_top = top_features(pipe, 15)
    assert not set(global_top.feature) <= set(local.contributions.feature)
