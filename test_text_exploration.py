"""Text exploration (descriptive analysis) and the phishing probe."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import config
from src import text_exploration as te
from src.data_loader import load_split

TOY = pd.DataFrame({
    "label": ["spam", "spam", "ham", "ham", "ham", "ham"],
    "text": ["WIN a FREE prize! Call 09061701461 now", "Free entry: txt WIN to 80086, £1.50",
             "ok see you at home", "are you at home? ok", "I will call you later", "ok ok ok"],
})


@pytest.fixture(scope="module")
def train():
    return te.load_scope("train")


# --------------------------------------------------------------- loading --- #
def test_scopes_match_saved_split_and_stats():
    stats = json.loads(config.DATASET_STATS_FILE.read_text(encoding="utf-8"))["split"]
    for scope, key in (("train", "train"), ("test", "test"), ("all", "deduplicated")):
        s = te.class_summary(te.load_scope(scope))
        assert (s["total"], s["spam"], s["ham"]) == (stats[key]["n"], stats[key]["spam"], stats[key]["ham"])
        assert s["spam_pct"] == pytest.approx(100 * stats[key]["spam"] / stats[key]["n"])
        assert s["spam_pct"] + s["ham_pct"] == pytest.approx(100)
    with pytest.raises(ValueError):
        te.load_scope("validation")


def test_exploration_does_not_modify_the_dataset(train):
    before = load_split()[0].copy()
    te.term_frequencies(train, 2)
    te.vocabulary_stats(train)
    te.message_lengths(train)
    after = load_split()[0]
    assert before.equals(after)


def test_validate_frame_handles_missing_and_invalid_data():
    df = pd.DataFrame({"label": ["spam", "HAM ", "ham", "spam"], "text": ["win", None, "  ", "free"]})
    clean = te.validate_frame(df)
    assert clean.label.tolist() == ["spam", "spam"] and clean.attrs["dropped_missing"] == 2
    with pytest.raises(ValueError, match="Unexpected labels"):
        te.validate_frame(pd.DataFrame({"label": ["spam", "junk"], "text": ["a", "b"]}))
    with pytest.raises(ValueError, match="Missing column"):
        te.validate_frame(pd.DataFrame({"text": ["a"]}))
    with pytest.raises(ValueError, match="Missing label"):
        te.validate_frame(pd.DataFrame({"label": [None], "text": ["a"]}))
    with pytest.raises(TypeError):
        te.validate_frame(["not", "a", "frame"])


def test_empty_dataset_is_handled():
    empty = pd.DataFrame({"label": pd.Series([], dtype=str), "text": pd.Series([], dtype=str)})
    s = te.class_summary(empty)
    assert s == {"total": 0, "spam": 0, "ham": 0, "spam_pct": 0.0, "ham_pct": 0.0, "dropped_missing": 0}
    assert te.term_frequencies(empty).empty
    assert te.top_terms(te.term_frequencies(empty), "spam").empty
    assert te.distinctive_terms(te.term_frequencies(empty), "ham").empty
    ls = te.length_summary(te.message_lengths(empty))
    assert ls.messages.tolist() == [0, 0] and ls["mean"].isna().all()
    assert te.length_histogram(te.message_lengths(empty)).empty
    v = te.vocabulary_stats(empty)
    assert v["vocabulary_total"] == 0 and v["jaccard"] == 0.0 and v["size_matched"] is None


# -------------------------------------------------------------- counting --- #
def test_tokenizer_matches_model_tokenisation():
    assert te.tokenize("WIN £500! Call 09061701461 or visit www.x.com") == \
        ["win", "£", "<num>", "call", "<phone>", "or", "visit", "<url>"]


def test_word_frequencies_on_toy_data():
    f = te.term_frequencies(TOY, 1, remove_stopwords=False).set_index("term")
    assert f.loc["ok", "ham_count"] == 5 and f.loc["ok", "ham_doc_count"] == 3
    assert f.loc["ok", "ham_doc_pct"] == pytest.approx(75.0)
    assert f.loc["win", "spam_count"] == 2 and f.loc["win", "spam_doc_pct"] == pytest.approx(100.0)
    assert f.loc["win", "ham_count"] == 0
    n_ham_tokens = sum(len(te.tokenize(t)) for t in TOY.text[TOY.label == "ham"])
    assert f.loc["ok", "ham_per_1k"] == pytest.approx(1000 * 5 / n_ham_tokens)
    assert f.loc["<phone>", "spam_count"] == 1                    # placeholders are counted as terms


def test_log_ratio_sign_and_formula():
    f = te.term_frequencies(TOY, 1, remove_stopwords=False).set_index("term")
    assert f.loc["win", "log2_ratio"] > 0 > f.loc["ok", "log2_ratio"]
    expected = math.log2(((2 + .5) / (2 + 1)) / ((0 + .5) / (4 + 1)))
    assert f.loc["win", "log2_ratio"] == pytest.approx(expected)


def test_stop_word_removal_keeps_placeholders_and_currency():
    f = te.term_frequencies(TOY, 1, remove_stopwords=True)
    assert not {"a", "at", "you", "are", "i", "to"} & set(f.term)
    assert {"<phone>", "£", "<num>"} <= set(f.term)


def test_single_letter_filter_keeps_currency():
    df = pd.DataFrame({"label": ["ham", "spam"], "text": ["it's ok u know", "win £5 now"]})
    f = te.term_frequencies(df, 1, remove_stopwords=False, hide_single_letters=True)
    assert "s" not in set(f.term) and "u" not in set(f.term) and "£" in set(f.term)


def test_ngram_extraction():
    bi = te.term_frequencies(TOY, 2, remove_stopwords=False).set_index("term")
    assert bi.loc["at home", "ham_count"] == 2
    assert bi.loc["to <num>", "spam_count"] == 1
    tri = te.term_frequencies(TOY, 3, remove_stopwords=False)
    assert "see you at" in set(tri.term)
    bi_stop = te.term_frequencies(TOY, 2, remove_stopwords=True)
    assert "are you" not in set(bi_stop.term)        # all-stop-word bigram removed
    assert "to <num>" in set(bi_stop.term)           # mixed bigram kept
    with pytest.raises(ValueError):
        te.term_frequencies(TOY, 4)


def test_top_and_distinctive_terms(train):
    f = te.term_frequencies(train, 1)
    top_spam = te.top_terms(f, "spam", 10)
    assert len(top_spam) == 10 and top_spam.spam_doc_pct.is_monotonic_decreasing
    d_spam = te.distinctive_terms(f, "spam", 10)
    d_ham = te.distinctive_terms(f, "ham", 10)
    assert (d_spam.log2_ratio > 0).all() and (d_ham.log2_ratio < 0).all()
    assert (d_spam.spam_doc_count >= 5).all() and (d_ham.ham_doc_count >= 5).all()
    assert "<phone>" in set(te.top_terms(f, "spam", 5).term)
    with pytest.raises(ValueError):
        te.top_terms(f, "junk")
    with pytest.raises(ValueError):
        te.top_terms(f, "spam", by="weird")


def test_frequency_totals_are_consistent_with_data(train):
    f = te.term_frequencies(train, 1, remove_stopwords=False)
    for c in te.LABELS:
        tokens = sum(len(te.tokenize(t)) for t in train.text[train.label == c])
        assert int(f[f"{c}_count"].sum()) == tokens == f.attrs["n_tokens"][c]
        assert (f[f"{c}_doc_count"] <= f.attrs["n_docs"][c]).all()


# ---------------------------------------------------------------- lengths --- #
def test_message_lengths_and_summary():
    lengths = te.message_lengths(TOY)
    assert lengths.characters.tolist() == TOY.text.str.len().tolist()
    assert lengths.words.tolist()[-1] == 3
    s = te.length_summary(lengths, "words").set_index("class")
    ham_words = [len(t.split()) for t in TOY.text[TOY.label == "ham"]]
    assert s.loc["ham", "mean"] == pytest.approx(np.mean(ham_words))
    assert s.loc["ham", "median"] == pytest.approx(np.median(ham_words))
    assert (s.loc["ham", "min"], s.loc["ham", "max"]) == (min(ham_words), max(ham_words))
    with pytest.raises(ValueError):
        te.length_summary(lengths, "bytes")


def test_length_histogram_is_normalised_within_class(train):
    hist = te.length_histogram(te.message_lengths(train), "characters")
    for c in te.LABELS:
        assert hist[hist["class"] == c].pct_of_class.sum() == pytest.approx(100)
    assert hist.bin_start.max() <= 300
    with pytest.raises(ValueError):
        te.length_histogram(te.message_lengths(train), "characters", bin_width=0)


# ------------------------------------------------------------- vocabulary --- #
def test_vocabulary_statistics(train):
    v = te.vocabulary_stats(train)
    assert v["shared"] + v["only_spam"] + v["only_ham"] == v["vocabulary_total"]
    assert v["vocabulary"]["spam"] == v["shared"] + v["only_spam"]
    assert 0 < v["jaccard"] < 1
    assert v["messages"]["spam"] == 546 and v["messages"]["ham"] == 3839
    assert v["vocabulary_total"] < v["tokens"]["spam"] + v["tokens"]["ham"]   # types < tokens
    sm = v["size_matched"]
    assert sm["messages_each"] == 546 and sm["ham_vocabulary"] < v["vocabulary"]["ham"]
    assert te.vocabulary_stats(train) == v                                   # reproducible (fixed seed)


# -------------------------------------------------------------------- app --- #
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=120)


def _chart_frames(tab):
    import pyarrow as pa
    frames = []
    for chart in tab.get("vega_lite_chart"):
        for ds in chart.proto.datasets:
            frames.append(pa.ipc.open_stream(ds.data.data).read_all().to_pandas())
    return frames


def test_app_text_exploration_tab_shows_actual_data():
    at = _app().run()
    assert not at.exception
    tab = at.tabs[3]
    assert tab.label == "Text exploration"
    metrics = {m.label: m.value for m in tab.metric}
    s = te.class_summary(te.load_scope("train"))
    assert metrics["Messages"] == f"{s['total']:,}" and metrics["Spam"] == f"{s['spam']:,}"
    assert metrics["Spam share"] == f"{s['spam_pct']:.1f}%"
    frames = _chart_frames(tab)
    assert len(frames) >= 6
    # the spam frequency chart shows exactly the computed top terms
    f = te.term_frequencies(te.load_scope("train"), 1, True, False)
    expected = te.top_terms(f, "spam", 15).term.tolist()
    assert any(fr.get("term") is not None and fr.term.tolist() == expected for fr in frames)


@pytest.mark.parametrize("scope", ["all", "test"])
def test_app_text_exploration_scope_switch(scope):
    at = _app().run()
    at.radio(key="explore_scope").set_value(scope).run()
    assert not at.exception
    s = te.class_summary(te.load_scope(scope))
    assert {m.label: m.value for m in at.tabs[3].metric}["Messages"] == f"{s['total']:,}"


def test_app_text_exploration_controls():
    at = _app().run()
    at.selectbox(key="explore_n").set_value(2).run()
    at.selectbox(key="explore_measure").set_value("per_1k").run()
    at.toggle(key="explore_stop").set_value(False).run()
    at.toggle(key="explore_hide1").set_value(True).run()
    at.radio(key="explore_unit").set_value("tokens").run()
    at.slider(key="explore_k").set_value(5).run()
    assert not at.exception
    frames = _chart_frames(at.tabs[3])
    f = te.term_frequencies(te.load_scope("train"), 2, False, True)
    expected = te.top_terms(f, "ham", 5, by="per_1k").term.tolist()
    assert any(fr.get("term") is not None and fr.term.tolist() == expected for fr in frames)


def test_app_has_all_original_tabs_plus_text_exploration():
    at = _app().run()
    assert [t.label for t in at.tabs] == ["Detect", "Model performance", "Model comparison", "Text exploration",
                                          "How it works"]


# --------------------------------------------------------- phishing probe --- #
def test_phishing_probe_is_reproducible_and_valid():
    from src import robustness_probe as rp
    saved = pd.read_csv(rp.OUTPUT_FILE, keep_default_na=False)
    fresh = rp.run_probe()
    assert len(saved) == len(fresh) == len(rp.PROBES)
    for m in config.MODEL_NAMES:
        assert np.allclose(saved[f"p_spam_{m}"], fresh[f"p_spam_{m}"], atol=1e-4)
        assert saved[f"outcome_{m}"].tolist() == fresh[f"outcome_{m}"].tolist()
        assert fresh[f"p_spam_{m}"].between(0, 1).all()
    assert set(fresh.intended_label) == {"spam", "ham"}            # ham controls are included
    assert rp.outcome("spam", 0.9) == "correct" and rp.outcome("ham", 0.9) == "wrong"
    assert rp.outcome("spam", 0.5) == "uncertain (correct)" and rp.outcome("ham", 0.5) == "uncertain (wrong)"
