"""TF-IDF feature configurations and the end-to-end model pipeline.

Every configuration is a fresh, *unfitted* transformer. It is placed inside a
``Pipeline`` together with the normaliser and the classifier, so during
cross-validation the vocabulary and IDF weights are learned on the training
folds only and never see the validation fold or the hold-out test set.

Configurations
--------------
word_unigram     word unigrams
word_bigram      word unigrams + bigrams (1, 2)
char_ngram       character n-grams inside word boundaries (``char_wb``); the
                 n-gram range is tuned in CV
word_char        word (1, 2) + character n-grams concatenated (FeatureUnion);
                 tests whether character features add to word features
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from .preprocessing import SMSTextNormalizer

# Placeholder tokens, currency symbols and alphanumeric word tokens.
# Single-character tokens ("u", "r", "n") are kept: they are frequent SMS-speak.
WORD_TOKEN_PATTERN = r"<(?:url|email|phone|num)>|[£$€]|\b\w+\b"


def _word_tfidf(ngram_range=(1, 1)) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="word", token_pattern=WORD_TOKEN_PATTERN,
                           ngram_range=ngram_range, lowercase=False,  # already lowercased
                           sublinear_tf=True, min_df=1)


# For character n-grams every placeholder is collapsed to ONE symbol, so that
# e.g. "<phone>" does not leak sub-strings such as "one"/"hone" that collide
# with the n-grams of real words ("phone", "someone").
CHAR_PLACEHOLDER_SYMBOLS = {"<url>": "Ⓤ", "<email>": "Ⓔ", "<phone>": "Ⓟ", "<num>": "Ⓝ"}


def char_preprocessor(text: str) -> str:
    """Module-level (picklable) preprocessor for the character vectorizer."""
    for token, symbol in CHAR_PLACEHOLDER_SYMBOLS.items():
        text = text.replace(token, symbol)
    return text


def _char_tfidf(ngram_range=(2, 5)) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, lowercase=False,
                           preprocessor=char_preprocessor, sublinear_tf=True, min_df=2)


# name -> (description, builder, extra grid for the feature step)
FEATURE_CONFIGS: dict[str, dict] = {
    "word_unigram": {
        "description": "Word TF-IDF, unigrams",
        "build": lambda: _word_tfidf((1, 1)),
        "grid": {},
    },
    "word_bigram": {
        "description": "Word TF-IDF, unigrams + bigrams",
        "build": lambda: _word_tfidf((1, 2)),
        "grid": {},
    },
    "char_ngram": {
        "description": "Character TF-IDF (char_wb n-grams)",
        "build": lambda: _char_tfidf((2, 5)),
        "grid": {"features__ngram_range": [(2, 4), (3, 5), (2, 5)]},
    },
    "word_char": {
        "description": "Word (1-2) + character (char_wb) TF-IDF",
        "build": lambda: FeatureUnion([("word", _word_tfidf((1, 2))), ("char", _char_tfidf((2, 5)))]),
        "grid": {"features__char__ngram_range": [(2, 4), (3, 5), (2, 5)]},
    },
}


def build_features(name: str):
    if name not in FEATURE_CONFIGS:
        raise KeyError(f"Unknown feature configuration '{name}'. Options: {list(FEATURE_CONFIGS)}")
    return FEATURE_CONFIGS[name]["build"]()


def build_pipeline(feature_name: str, classifier) -> Pipeline:
    """normalise -> TF-IDF (``feature_name``) -> ``classifier``."""
    return Pipeline([
        ("normalize", SMSTextNormalizer()),
        ("features", build_features(feature_name)),
        ("clf", classifier),
    ])


def feature_names(pipeline: Pipeline):
    """Feature names of a *fitted* pipeline, with 'word:'/'char:' prefixes for unions."""
    feats = pipeline.named_steps["features"]
    if isinstance(feats, FeatureUnion):
        names = [n.replace("__", ":", 1) for n in feats.get_feature_names_out()]
    else:
        names = list(feats.get_feature_names_out())
    back = {symbol: token for token, symbol in CHAR_PLACEHOLDER_SYMBOLS.items()}
    return ["".join(back.get(ch, ch) for ch in n) for n in names]
