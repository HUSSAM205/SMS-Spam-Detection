"""Model-specific feature weights and per-message prediction explanations.

Both classifiers in this project are *linear in the TF-IDF features* on the
log-odds scale, so a prediction can be decomposed exactly into one additive
term per active feature plus a constant:

Logistic Regression
    log-odds(spam) = b + sum_j x_j * w_j
    ``b`` = intercept, ``w_j`` = learned coefficient, ``x_j`` = TF-IDF value.

Multinomial Naive Bayes
    log P(spam, x) - log P(ham, x)
        = [log P(spam) - log P(ham)] + sum_j x_j * [log theta_spam,j - log theta_ham,j]
    ``theta_c,j`` = smoothed feature probability of class c learned by the
    model (``feature_log_prob_``). Features with x_j = 0 contribute nothing.

For one message the contribution of feature j is therefore ``x_j * w_j``
(``w_j`` being the coefficient or the NB log-probability ratio). The terms add
up to the model's own log-odds, which is checked numerically for every
explanation (``Explanation.check_error``), so the explanation always describes
the actual inference pipeline and cannot disagree with the prediction.

Contributions describe how the *model* weighs the features of this message.
They are associations learned from the 2011 training data, not causal claims
about why a message is spam.

The word-level highlight is an additional, approximate view: every feature's
contribution is shared equally between the places in the message where that
feature occurs (a bigram is split between its two words; a character n-gram
belongs to the word it was extracted from, because ``char_wb`` never crosses
whitespace). If the text cannot be mapped back to the original characters
reliably the highlight is switched off and only the exact feature table is
shown.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion

from .feature_extraction import CHAR_PLACEHOLDER_SYMBOLS
from .preprocessing import (_EMAIL_RE, _NUM_RE, _PHONE_RE, _URL_RE, EMAIL_TOKEN, NUM_TOKEN, PHONE_TOKEN,
                            URL_TOKEN, _is_missing, normalize_text)

_SYMBOL_TO_TOKEN = {symbol: token for token, symbol in CHAR_PLACEHOLDER_SYMBOLS.items()}
CHECK_TOLERANCE = 1e-6

FEATURE_TYPE_LABELS = {"word_unigram": "word", "word_bigram": "word pair (bigram)", "char_ngram": "character n-gram"}


# --------------------------------------------------------------------------- #
# Feature blocks and model weights
# --------------------------------------------------------------------------- #
def _vectorizer_blocks(pipeline) -> list[tuple[str, TfidfVectorizer]]:
    """``[(block_name, fitted_vectorizer), ...]`` in the column order of the feature matrix."""
    feats = pipeline.named_steps["features"]
    if isinstance(feats, FeatureUnion):
        blocks = [(name, vec) for name, vec in feats.transformer_list]
    else:
        blocks = [("", feats)]
    for name, vec in blocks:
        if not isinstance(vec, TfidfVectorizer):
            raise TypeError(f"Unsupported feature step {type(vec).__name__} in block '{name}'")
        if vec.analyzer not in ("word", "char_wb"):
            raise TypeError(f"Unsupported analyzer '{vec.analyzer}'")
    return blocks


def _display_name(raw: str) -> str:
    return "".join(_SYMBOL_TO_TOKEN.get(ch, ch) for ch in raw)


def feature_table(pipeline) -> pd.DataFrame:
    """One row per feature column: raw analyzer name, readable name, type and block."""
    rows = []
    for block, vec in _vectorizer_blocks(pipeline):
        for raw in vec.get_feature_names_out():
            if vec.analyzer == "word":
                ftype = "word_bigram" if " " in raw else "word_unigram"
            else:
                ftype = "char_ngram"
            rows.append({"raw": raw, "feature": _display_name(raw), "feature_type": ftype, "block": block})
    return pd.DataFrame(rows)


def model_weights(pipeline) -> tuple[np.ndarray, float, str]:
    """Per-feature weights on the spam log-odds scale, the constant term and a description.

    Positive weight -> pushes towards spam, negative -> towards ham.
    """
    clf = pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Expected classes [0, 1] (ham, spam), got {classes}")
    if isinstance(clf, LogisticRegression):
        return clf.coef_.ravel().astype(float), float(clf.intercept_[0]), "logistic_regression"
    if isinstance(clf, MultinomialNB):
        w = (clf.feature_log_prob_[1] - clf.feature_log_prob_[0]).astype(float)
        b = float(clf.class_log_prior_[1] - clf.class_log_prior_[0])
        return w, b, "naive_bayes"
    raise TypeError(f"No explanation method for classifier {type(clf).__name__}")


WEIGHT_MEANING = {
    "logistic_regression": "Logistic Regression coefficient (change in spam log-odds per unit of TF-IDF)",
    "naive_bayes": "Naive Bayes log-probability ratio log P(feature|spam) - log P(feature|ham)",
}


def top_features(pipeline, k: int = 15) -> pd.DataFrame:
    """Global top-k spam and ham features of *this* fitted pipeline (model-specific)."""
    if k <= 0:
        raise ValueError("k must be positive")
    weights, _, kind = model_weights(pipeline)
    table = feature_table(pipeline)
    if len(table) != len(weights):
        raise ValueError("Feature names and model weights have different lengths")
    order = np.argsort(weights)
    rows = []
    for cls, idx in (("spam", order[::-1][:k]), ("ham", order[:k])):
        for rank, i in enumerate(idx, start=1):
            rows.append({"class": cls, "rank": rank, "feature": table.feature.iat[i],
                         "feature_type": table.feature_type.iat[i], "weight": float(weights[i]),
                         "model": kind})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Normaliser with character offsets (for highlighting only)
# --------------------------------------------------------------------------- #
_SUBSTITUTIONS = ((_EMAIL_RE, EMAIL_TOKEN), (_URL_RE, URL_TOKEN), (_PHONE_RE, PHONE_TOKEN), (_NUM_RE, NUM_TOKEN))


def normalize_with_offsets(text: str) -> list[tuple[str, int, int]] | None:
    """Whitespace-separated words of ``normalize_text(text)`` with their span in ``text``.

    Re-applies the normaliser's substitutions in the same order while tracking
    where every output character came from. Returns ``None`` if the mapping is
    not reliable (e.g. lowercasing changes the string length for some Unicode
    characters) or if the result differs from ``normalize_text``.
    """
    if _is_missing(text):
        return []
    text = str(text)
    s = text.lower()
    if len(s) != len(text):
        return None
    spans: list[tuple[int, int] | None] = [(i, i + 1) for i in range(len(s))]
    for regex, token in _SUBSTITUTIONS:
        out, out_spans, pos = [], [], 0
        for m in regex.finditer(s):
            out.append(s[pos:m.start()])
            out_spans.extend(spans[pos:m.start()])
            covered = [sp for sp in spans[m.start():m.end()] if sp is not None]
            span = (min(a for a, _ in covered), max(b for _, b in covered)) if covered else None
            out.append(f" {token} ")
            out_spans.extend([None] + [span] * len(token) + [None])
            pos = m.end()
        out.append(s[pos:])
        out_spans.extend(spans[pos:])
        s, spans = "".join(out), out_spans
    words = []
    for m in re.finditer(r"\S+", s):
        covered = [sp for sp in spans[m.start():m.end()] if sp is not None]
        if not covered:
            return None
        words.append((m.group(), min(a for a, _ in covered), max(b for _, b in covered)))
    if " ".join(w for w, _, _ in words) != normalize_text(text):
        return None
    return words


def _occurrences(vec: TfidfVectorizer, words: list[str], normalized: str) -> list[list[tuple[str, float]]] | None:
    """For every whitespace word: ``[(raw_feature_name, share_of_one_occurrence), ...]``.

    Returns ``None`` if the per-word analysis does not reproduce the
    vectorizer's own analysis of the whole text.
    """
    per_word: list[list[tuple[str, float]]] = [[] for _ in words]
    if vec.analyzer == "char_wb":
        analyzer = vec.build_analyzer()
        grams = [analyzer(w) for w in words]
        if Counter(g for gs in grams for g in gs) != Counter(analyzer(normalized)):
            return None
        for i, gs in enumerate(grams):
            per_word[i].extend((g, 1.0) for g in gs)
        return per_word
    tokenizer = vec.build_tokenizer()
    tokens, owner = [], []
    for i, w in enumerate(words):
        for t in tokenizer(w):
            tokens.append(t)
            owner.append(i)
    if tokens != tokenizer(normalized) or vec.stop_words is not None:
        return None
    lo, hi = vec.ngram_range
    for n in range(lo, hi + 1):
        for start in range(len(tokens) - n + 1):
            gram = " ".join(tokens[start:start + n])
            for k in range(start, start + n):
                per_word[owner[k]].append((gram, 1.0 / n))
    return per_word


# --------------------------------------------------------------------------- #
# Per-message explanation
# --------------------------------------------------------------------------- #
@dataclass
class Explanation:
    model: str
    label: str
    spam_probability: float
    threshold: float
    log_odds: float                    # model's own log-odds (decision value)
    bias: float                        # intercept (LR) or log prior ratio (NB)
    contributions: pd.DataFrame        # active features: feature, feature_type, value, weight, contribution
    check_error: float                 # |bias + sum(contributions) - log_odds|
    words: list[dict] = field(default_factory=list)   # [{text, start, end, score, n_features}]
    highlight_available: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def spam_total(self) -> float:
        return float(self.contributions.loc[self.contributions.contribution > 0, "contribution"].sum())

    @property
    def ham_total(self) -> float:
        return float(self.contributions.loc[self.contributions.contribution < 0, "contribution"].sum())

    def indicators(self, cls: str, k: int = 10) -> pd.DataFrame:
        c = self.contributions
        sub = c[c.contribution > 0] if cls == "spam" else c[c.contribution < 0]
        return sub.reindex(sub.contribution.abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


def _model_log_odds(pipeline, X) -> float:
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        return float(clf.decision_function(X)[0])
    jll = clf.predict_joint_log_proba(X)[0]
    return float(jll[1] - jll[0])


def explain_text(pipeline, text: str, threshold: float = 0.5, model: str = "") -> Explanation:
    """Exact additive explanation of ``pipeline``'s prediction for ``text``.

    ``text`` must be the string the model is applied to (the app passes the
    validated message, exactly as it is given to ``SpamPredictor.predict``).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a message.")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    weights, bias, kind = model_weights(pipeline)
    table = feature_table(pipeline)
    X = pipeline[:-1].transform([text]).tocsr()
    if X.shape[1] != len(weights) or len(table) != len(weights):
        raise ValueError("Feature matrix does not match the model's weights")
    cols, vals = X.indices, X.data
    contrib = vals * weights[cols]
    contributions = pd.DataFrame({
        "feature": table.feature.to_numpy()[cols], "raw": table.raw.to_numpy()[cols],
        "feature_type": table.feature_type.to_numpy()[cols], "block": table.block.to_numpy()[cols],
        "value": vals.astype(float), "weight": weights[cols], "contribution": contrib.astype(float),
    })
    contributions = contributions.reindex(contributions.contribution.abs().sort_values(ascending=False).index)
    contributions = contributions.reset_index(drop=True)

    log_odds = _model_log_odds(pipeline, X)
    check_error = abs(bias + float(contrib.sum()) - log_odds)
    if check_error > CHECK_TOLERANCE * max(1.0, abs(log_odds)):
        raise AssertionError(f"Explanation does not reproduce the model output (error {check_error:.3g})")
    p_spam = float(pipeline.predict_proba([text])[0, list(pipeline.classes_).index(1)])
    label = "spam" if p_spam >= threshold else "ham"

    notes = []
    if contributions.empty:
        notes.append("None of the message's words or character patterns occur in the model's vocabulary, so the "
                     "prediction is based only on the model's constant term (class prior / intercept).")
    exp = Explanation(model=kind if not model else model, label=label, spam_probability=p_spam,
                      threshold=threshold, log_odds=log_odds, bias=bias, contributions=contributions,
                      check_error=check_error, notes=notes)
    _attach_word_highlight(exp, pipeline, text)
    return exp


def _attach_word_highlight(exp: Explanation, pipeline, text: str) -> None:
    words = normalize_with_offsets(text)
    if words is None:
        exp.notes.append("Word highlighting is not available for this text (its characters could not be mapped "
                         "back reliably); the feature table below is still exact.")
        return
    normalized = " ".join(w for w, _, _ in words)
    contrib_by_feature: dict[tuple[str, str], float] = {
        (r.block, r.raw): r.contribution for r in exp.contributions.itertuples()}
    scores = np.zeros(len(words))
    n_feats = np.zeros(len(words), dtype=int)
    for block, vec in _vectorizer_blocks(pipeline):
        occ = _occurrences(vec, [w for w, _, _ in words], normalized)
        if occ is None:
            exp.notes.append("Word highlighting is not available for this text; the feature table below is exact.")
            return
        weight_total: dict[str, float] = defaultdict(float)
        for per_word in occ:
            for raw, share in per_word:
                weight_total[raw] += share
        for i, per_word in enumerate(occ):
            for raw, share in per_word:
                c = contrib_by_feature.get((block, raw))
                if c is None:          # n-gram not in the vocabulary (unseen / below min_df)
                    continue
                scores[i] += c * share / weight_total[raw]
                n_feats[i] += 1
    attributed = float(scores.sum())
    if not math.isclose(attributed, float(exp.contributions.contribution.sum()), rel_tol=1e-6, abs_tol=1e-9):
        exp.notes.append("Word highlighting switched off: the word scores did not add up to the feature "
                         "contributions.")
        return
    exp.words = [{"text": text[a:b], "normalized": w, "start": a, "end": b, "score": float(s),
                  "n_features": int(n)} for (w, a, b), s, n in zip(words, scores, n_feats)]
    exp.highlight_available = True


def words_without_features(exp: Explanation) -> list[str]:
    """Words of the message for which the model has no known feature at all."""
    return [w["text"] for w in exp.words if w["n_features"] == 0]


SPAM_RGB, HAM_RGB = (227, 73, 72), (0, 131, 0)


def highlight_html(text: str, words: list[dict]) -> str:
    """Original message as HTML with each word tinted by its share of the log-odds.

    Red = pushes towards spam, green = towards ham; opacity is proportional to
    |score| relative to the strongest word. All message text is HTML-escaped.
    Word spans never overlap, so no highlight is nested inside another.
    """
    import html
    if not words:
        return f"<span>{html.escape(text)}</span>"
    peak = max(abs(w["score"]) for w in words) or 1.0
    parts, pos = [], 0
    for w in sorted(words, key=lambda d: d["start"]):
        if w["start"] < pos:                         # defensive: never nest/overlap spans
            continue
        parts.append(html.escape(text[pos:w["start"]]))
        alpha = 0.08 + 0.72 * abs(w["score"]) / peak if w["score"] else 0.0
        rgb = SPAM_RGB if w["score"] > 0 else HAM_RGB
        side = "spam" if w["score"] > 0 else "ham" if w["score"] < 0 else "neither class (no known features)"
        title = f"{w['score']:+.3f} log-odds towards {side}" if w["score"] else side
        style = f"background: rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha:.2f}); border-radius: 4px; padding: 0 2px;"
        parts.append(f"<span style='{style}' title='{html.escape(title)}'>{html.escape(text[w['start']:w['end']])}</span>")
        pos = w["end"]
    parts.append(html.escape(text[pos:]))
    return "".join(parts)
