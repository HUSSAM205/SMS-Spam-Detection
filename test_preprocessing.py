import math

import pytest

from src.feature_extraction import WORD_TOKEN_PATTERN, build_features, char_preprocessor, feature_names
from src.preprocessing import SMSTextNormalizer, normalize_text


@pytest.mark.parametrize("raw, expected", [
    ("Hello THERE", "hello there"),
    ("visit http://example.com/win now", "visit <url> now"),
    ("go to www.prize-zone.co.uk/claim", "go to <url>"),
    ("mail me at john.doe@example.com", "mail me at <email>"),
    ("Call 08452810075 today", "call <phone> today"),
    ("call +44 7808 726 822", "call <phone>"),
    ("call 0871-872-9758 BOX95QU", "call <phone> box95qu"),
    ("08452810075over18's", "<phone> over18's"),
    ("text WIN to 87121", "text win to <num>"),
    ("only £1.50 per msg", "only £ <num> per msg"),
    ("meet at 10:30", "meet at <num>"),
])
def test_normalize_replacements(raw, expected):
    assert normalize_text(raw) == expected


@pytest.mark.parametrize("token", ["fr33", "2nite", "150p", "4u", "txt", "w1n", "2nd"])
def test_unusual_spellings_are_preserved(token):
    """Letter/digit mixtures are spam evidence and must not become <num>."""
    assert token in normalize_text(f"get {token.upper()} now").split()


def test_currency_and_punctuation_preserved():
    out = normalize_text("WIN £100 CASH!!!")
    assert "£" in out and "!!!" in out


@pytest.mark.parametrize("bad", [None, float("nan"), "", "   \n\t "])
def test_missing_or_empty_text_is_safe(bad):
    assert normalize_text(bad) == ""


def test_non_string_input_is_converted():
    assert normalize_text(12345) == "<num>"


def test_transformer_is_stateless_and_handles_single_string():
    norm = SMSTextNormalizer()
    assert norm.fit(["a"]).transform(["FREE Txt"]) == ["free txt"]
    assert norm.transform("Hi") == ["hi"]
    assert norm.transform([None, math.nan]) == ["", ""]


def test_word_tokenizer_keeps_placeholders_and_currency():
    import re
    tokens = re.findall(WORD_TOKEN_PATTERN, normalize_text("Call 08452810075 to win £500 at www.x.com"))
    assert {"<phone>", "<num>", "£", "<url>", "win"} <= set(tokens)


def test_char_preprocessor_collapses_placeholders():
    out = char_preprocessor("call <phone> or <url> for <num>")
    assert "<" not in out and "phone" not in out and len(out.split()) == 6


@pytest.mark.parametrize("name", ["word_unigram", "word_bigram", "char_ngram", "word_char"])
def test_feature_configs_fit_and_transform(name):
    from sklearn.pipeline import make_pipeline
    docs = ["free entry win cash now", "see you at home later", "FR33 txt WIN 2day", "call me later ok"]
    pipe = make_pipeline(SMSTextNormalizer(), build_features(name))
    X = pipe.fit_transform(docs)
    assert X.shape[0] == 4 and X.shape[1] > 0
    assert (X.data >= 0).all()          # non-negative -> valid for MultinomialNB


def test_bigrams_and_char_ngrams_present():
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([("normalize", SMSTextNormalizer()), ("features", build_features("word_char"))])
    pipe.fit(["fr33 prize now", "fr33 prize now again"])
    names = feature_names(pipe)
    assert "word:fr33 prize" in names                 # bigram
    assert any(n.startswith("char:") and "33" in n for n in names)   # character n-gram
