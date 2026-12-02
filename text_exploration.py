"""Descriptive text mining of the SMS corpus (used by the app's Text exploration tab).

Everything here is *descriptive*: it reads the saved de-duplicated split,
never modifies it, and fits nothing that the models use. Tokens are produced
exactly as the models' word features see them: ``normalize_text`` (lowercase;
URLs, e-mails, phone numbers and stand-alone numbers -> ``<url>``,
``<email>``, ``<phone>``, ``<num>``) followed by the project's word token
pattern (``WORD_TOKEN_PATTERN``: placeholders, ``£ $ €`` and alphanumeric
words, including one-letter SMS words such as "u").

Class sizes differ (about 1 spam per 7 ham), so raw counts are never compared
across classes. Frequencies are reported as

* **document frequency %**: share of the class's messages that contain the
  term at least once, and
* **rate per 1,000 tokens**: occurrences per 1,000 tokens of that class,

and class-distinctive terms are ranked by a smoothed log2 ratio of document
frequencies (add-0.5 smoothing, minimum document count) so rare terms do not
dominate.

Default scope in the app is the TRAINING split (85 %), so that exploring the
data does not inform any decision with the hold-out test messages; the full
de-duplicated corpus and the test split can be selected explicitly.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .feature_extraction import WORD_TOKEN_PATTERN
from .preprocessing import PLACEHOLDERS, normalize_text

LABELS = ("spam", "ham")
SCOPES = {"train": "Training split (85 %, 4,385 messages)",
          "all": "Full de-duplicated corpus (train + test)",
          "test": "Hold-out test split (15 %)"}
_TOKEN_RE = re.compile(WORD_TOKEN_PATTERN)

# scikit-learn's English stop-word list (318 words). SMS-speak forms ("u", "ur", "im") are NOT on it,
# so they remain visible; placeholders are never treated as stop words.
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy with ``text`` (str) and ``label`` in {spam, ham}; raise on invalid data.

    Rows with missing or empty text are dropped (their number is stored in
    ``df.attrs['dropped_missing']``); unknown labels raise ``ValueError``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    missing_cols = {"text", "label"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing column(s): {sorted(missing_cols)}")
    out = df[["text", "label"]].copy()
    out["label"] = out["label"].astype("string").str.strip().str.lower()
    if out["label"].isna().any():
        raise ValueError("Missing label values")
    bad = sorted(set(out["label"]) - set(LABELS))
    if bad:
        raise ValueError(f"Unexpected labels: {bad}")
    text = out["text"]
    empty = text.isna() | (text.astype("string").str.strip() == "")
    out = out.loc[~empty].copy()
    out["text"] = out["text"].astype(str)
    out["label"] = out["label"].astype(str)
    out = out.reset_index(drop=True)
    out.attrs["dropped_missing"] = int(empty.sum())
    return out


def load_scope(scope: str = "train") -> pd.DataFrame:
    """Messages of the chosen scope from the saved split (read-only)."""
    from .data_loader import load_split
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope '{scope}'. Options: {list(SCOPES)}")
    train, test = load_split()
    df = {"train": train, "test": test, "all": pd.concat([train, test], ignore_index=True)}[scope]
    return validate_frame(df)


def tokenize(text) -> list[str]:
    """Tokens exactly as the models' word features see them."""
    return _TOKEN_RE.findall(normalize_text(text))


def _is_stop(token: str) -> bool:
    return token in STOP_WORDS and token not in PLACEHOLDERS


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def class_summary(df: pd.DataFrame) -> dict:
    df = validate_frame(df)
    n = len(df)
    spam = int((df.label == "spam").sum())
    ham = n - spam
    return {"total": n, "spam": spam, "ham": ham,
            "spam_pct": 100 * spam / n if n else 0.0, "ham_pct": 100 * ham / n if n else 0.0,
            "dropped_missing": df.attrs.get("dropped_missing", 0)}


# --------------------------------------------------------------------------- #
# Term / n-gram frequencies
# --------------------------------------------------------------------------- #
def _ngrams(tokens: list[str], n: int, remove_stopwords: bool, hide_single_letters: bool = False) -> list[str]:
    if hide_single_letters:     # "s", "m", "t" (contraction fragments: it's -> it + s), "u", "r"; currency kept
        tokens = [t for t in tokens if len(t) > 1 or t in "£$€"]
    if n == 1:
        return [t for t in tokens if not (remove_stopwords and _is_stop(t))]
    grams = []
    for i in range(len(tokens) - n + 1):
        window = tokens[i:i + n]
        if remove_stopwords and all(_is_stop(t) for t in window):   # drop "in the", "i am" ... only
            continue
        grams.append(" ".join(window))
    return grams


def term_frequencies(df: pd.DataFrame, n: int = 1, remove_stopwords: bool = True,
                     hide_single_letters: bool = False) -> pd.DataFrame:
    """Per-term counts and class-size-normalised frequencies for spam and ham.

    Columns: term, {spam,ham}_count, {spam,ham}_doc_count, {spam,ham}_doc_pct,
    {spam,ham}_per_1k, log2_ratio (spam vs ham, smoothed document frequency).
    """
    if n not in (1, 2, 3):
        raise ValueError("n must be 1, 2 or 3")
    df = validate_frame(df)
    counts = {c: Counter() for c in LABELS}
    docs = {c: Counter() for c in LABELS}
    n_tokens = {c: 0 for c in LABELS}
    n_docs = {c: int((df.label == c).sum()) for c in LABELS}
    for text, label in zip(df.text, df.label):
        tokens = tokenize(text)
        n_tokens[label] += len(tokens)
        grams = _ngrams(tokens, n, remove_stopwords, hide_single_letters)
        counts[label].update(grams)
        docs[label].update(set(grams))
    terms = sorted(set(counts["spam"]) | set(counts["ham"]))
    columns = ["term"] + [f"{c}_{k}" for c in LABELS for k in ("count", "doc_count", "doc_pct", "per_1k")] + \
              ["log2_ratio"]
    if not terms:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame({"term": terms})
    for c in LABELS:
        out[f"{c}_count"] = [counts[c][t] for t in terms]
        out[f"{c}_doc_count"] = [docs[c][t] for t in terms]
        out[f"{c}_doc_pct"] = 100 * out[f"{c}_doc_count"] / n_docs[c] if n_docs[c] else 0.0
        out[f"{c}_per_1k"] = 1000 * out[f"{c}_count"] / n_tokens[c] if n_tokens[c] else 0.0
    out["log2_ratio"] = np.log2(((out.spam_doc_count + 0.5) / (n_docs["spam"] + 1)) /
                                ((out.ham_doc_count + 0.5) / (n_docs["ham"] + 1)))
    out.attrs.update({"n_docs": n_docs, "n_tokens": n_tokens, "n": n, "remove_stopwords": remove_stopwords,
                      "hide_single_letters": hide_single_letters})
    return out[columns]


def top_terms(freq: pd.DataFrame, label: str, k: int = 20, by: str = "doc_pct") -> pd.DataFrame:
    """Most frequent terms of one class, ranked by document frequency (default) or rate per 1k tokens."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if by not in ("doc_pct", "per_1k", "count"):
        raise ValueError("by must be 'doc_pct', 'per_1k' or 'count'")
    if freq.empty:
        return freq.copy()
    col = f"{label}_{by}"
    sub = freq[freq[f"{label}_count"] > 0]
    return sub.sort_values([col, "term"], ascending=[False, True]).head(k).reset_index(drop=True)


def distinctive_terms(freq: pd.DataFrame, label: str, k: int = 20, min_docs: int = 5) -> pd.DataFrame:
    """Terms most characteristic of ``label`` relative to the other class (smoothed log2 DF ratio)."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if freq.empty:
        return freq.copy()
    sub = freq[freq[f"{label}_doc_count"] >= min_docs]
    ascending = label == "ham"
    return sub.sort_values(["log2_ratio", "term"], ascending=[ascending, True]).head(k).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Message length
# --------------------------------------------------------------------------- #
def message_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """Per message: label, characters (raw text incl. spaces), words (whitespace-separated), tokens (model)."""
    df = validate_frame(df)
    return pd.DataFrame({"label": df.label,
                         "characters": df.text.str.len(),
                         "words": df.text.str.split().str.len(),
                         "tokens": df.text.map(lambda t: len(tokenize(t)))})


def length_summary(lengths: pd.DataFrame, unit: str = "characters") -> pd.DataFrame:
    if unit not in ("characters", "words", "tokens"):
        raise ValueError("unit must be 'characters', 'words' or 'tokens'")
    rows = []
    for c in LABELS:
        s = lengths.loc[lengths.label == c, unit]
        rows.append({"class": c, "messages": int(len(s)),
                     "mean": float(s.mean()) if len(s) else math.nan,
                     "median": float(s.median()) if len(s) else math.nan,
                     "std": float(s.std()) if len(s) > 1 else math.nan,
                     "min": int(s.min()) if len(s) else None, "max": int(s.max()) if len(s) else None})
    return pd.DataFrame(rows)


def length_histogram(lengths: pd.DataFrame, unit: str = "characters", bin_width: int | None = None,
                     cap: int | None = None) -> pd.DataFrame:
    """Share (%) of each class's messages per length bin - normalised within class, so the classes are
    comparable despite the imbalance. Lengths above ``cap`` go into the last bin."""
    if unit not in ("characters", "words", "tokens"):
        raise ValueError("unit must be 'characters', 'words' or 'tokens'")
    bin_width = (10 if unit == "characters" else 2) if bin_width is None else bin_width
    cap = (300 if unit == "characters" else 60) if cap is None else cap
    if bin_width <= 0 or cap <= 0:
        raise ValueError("bin_width and cap must be positive")
    rows = []
    for c in LABELS:
        s = lengths.loc[lengths.label == c, unit].clip(upper=cap)
        bins = (s // bin_width) * bin_width
        share = bins.value_counts(normalize=True).sort_index() * 100 if len(s) else pd.Series(dtype=float)
        for start, pct in share.items():
            rows.append({"class": c, "bin_start": int(start), "bin_label": f"{int(start)}-{int(start) + bin_width - 1}"
                         + ("+" if start + bin_width > cap else ""), "pct_of_class": float(pct)})
    return pd.DataFrame(rows, columns=["class", "bin_start", "bin_label", "pct_of_class"])


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
def vocabulary_stats(df: pd.DataFrame, seed: int = 42) -> dict:
    """Vocabulary sizes, overlap and a size-matched comparison.

    Vocabulary = number of distinct tokens (types), not number of messages.
    Because vocabulary grows with the amount of text, ham (7x more messages)
    naturally has a larger vocabulary; the size-matched figures compare spam
    with a random ham sample of the same number of messages.
    """
    df = validate_frame(df)
    tok = {c: [tokenize(t) for t in df.text[df.label == c]] for c in LABELS}
    vocab = {c: Counter(t for doc in tok[c] for t in doc) for c in LABELS}
    v_spam, v_ham = set(vocab["spam"]), set(vocab["ham"])
    union = v_spam | v_ham
    out = {
        "messages": {c: len(tok[c]) for c in LABELS},
        "tokens": {c: int(sum(vocab[c].values())) for c in LABELS},
        "vocabulary": {c: len(vocab[c]) for c in LABELS},
        "vocabulary_total": len(union),
        "shared": len(v_spam & v_ham),
        "only_spam": len(v_spam - v_ham), "only_ham": len(v_ham - v_spam),
        "jaccard": len(v_spam & v_ham) / len(union) if union else 0.0,
        "hapax": {c: sum(1 for v in vocab[c].values() if v == 1) for c in LABELS},
        "type_token_ratio": {c: (len(vocab[c]) / sum(vocab[c].values()) if vocab[c] else 0.0) for c in LABELS},
        "mean_tokens_per_message": {c: (sum(vocab[c].values()) / len(tok[c]) if tok[c] else 0.0) for c in LABELS},
    }
    n_spam = len(tok["spam"])
    if 0 < n_spam <= len(tok["ham"]):
        idx = np.random.default_rng(seed).choice(len(tok["ham"]), size=n_spam, replace=False)
        ham_sample = Counter(t for i in idx for t in tok["ham"][i])
        out["size_matched"] = {"messages_each": n_spam, "spam_vocabulary": len(vocab["spam"]),
                               "ham_vocabulary": len(ham_sample),
                               "spam_tokens": out["tokens"]["spam"], "ham_tokens": int(sum(ham_sample.values()))}
    else:
        out["size_matched"] = None
    return out
