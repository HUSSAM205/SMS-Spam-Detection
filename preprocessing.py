"""Text normalisation for SMS messages.

The normaliser is deliberately *light*: it lowercases and replaces patterns
that are strong spam signals but rarely repeat exactly (URLs, e-mail
addresses, phone numbers, stand-alone numbers) with placeholder tokens.
Everything else -- punctuation, currency symbols, SMS abbreviations ("txt",
"ur", "2nite") and digit/letter obfuscations ("fr33", "150p") -- is kept,
because those carry spam evidence, especially for character n-grams.

The normaliser is stateless, so it learns nothing from data; it still lives
inside the scikit-learn ``Pipeline`` so training and inference always apply
exactly the same transformation.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

from sklearn.base import BaseEstimator, TransformerMixin

URL_TOKEN = "<url>"
EMAIL_TOKEN = "<email>"
PHONE_TOKEN = "<phone>"
NUM_TOKEN = "<num>"
PLACEHOLDERS = (URL_TOKEN, EMAIL_TOKEN, PHONE_TOKEN, NUM_TOKEN)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"                                   # explicit links
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|biz|info|co\.uk|uk|tv|mobi)\b(?:/\S*)?"
)
# 7+ digits, optionally separated by single spaces/hyphens, optional leading '+'.
# Letters may touch the number ("08452810075over18's"), which is common in spam.
_PHONE_RE = re.compile(r"\+?\d(?:[ -]?\d){6,}")
# Stand-alone numbers (incl. decimals, times, thousands separators) that are
# NOT glued to letters, so "fr33", "2nite", "150p", "4u" stay intact.
# The atomic group (Python >= 3.11) prevents backtracking into "1.50p" -> "1".
_NUM_RE = re.compile(r"(?<![a-z0-9])(?>\d+(?:[.,:]\d+)*)(?![a-z0-9])")
_WS_RE = re.compile(r"\s+")


def _is_missing(text) -> bool:
    if text is None:
        return True
    try:
        return isinstance(text, float) and math.isnan(text)
    except TypeError:
        return False


def normalize_text(text) -> str:
    """Normalise a single SMS message. Missing/non-string input -> safe string."""
    if _is_missing(text):
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = _EMAIL_RE.sub(f" {EMAIL_TOKEN} ", text)
    text = _URL_RE.sub(f" {URL_TOKEN} ", text)
    text = _PHONE_RE.sub(f" {PHONE_TOKEN} ", text)
    text = _NUM_RE.sub(f" {NUM_TOKEN} ", text)
    return _WS_RE.sub(" ", text).strip()


class SMSTextNormalizer(BaseEstimator, TransformerMixin):
    """scikit-learn transformer wrapping :func:`normalize_text`."""

    def fit(self, X: Iterable, y=None):  # noqa: N803 (sklearn API)
        return self

    def transform(self, X: Iterable):  # noqa: N803
        if isinstance(X, str):  # a single string is a common mistake -> treat as one doc
            X = [X]
        return [normalize_text(x) for x in X]

    def get_feature_names_out(self, input_features=None):
        return input_features
