"""Inference with the saved final pipelines (no retraining, works offline).

CLI:  ``python -m src.predict "WINNER!! Claim your FREE prize now"``
      ``python -m src.predict --model naive_bayes "see you at 5?"``
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import joblib

from . import config

MAX_CHARS = 5000   # SMS are short. The API/CLI truncate longer inputs (flagged as
                   # ``truncated``); the Streamlit app rejects them via validate_input().


class InputTooLongError(ValueError):
    """Raised by :func:`validate_input` when a message exceeds ``MAX_CHARS``."""


def _basic_clean(text) -> str:
    if text is None:
        raise ValueError("Please enter a message.")
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\x00", "").strip()
    if not text:
        raise ValueError("Please enter a message.")
    return text


def validate_input(text, max_chars: int = MAX_CHARS) -> str:
    """Strict validation used before prediction in the app.

    Returns the cleaned message (NUL characters removed, surrounding whitespace
    stripped) or raises ``ValueError`` for empty input and
    :class:`InputTooLongError` for input longer than ``max_chars`` characters
    (Unicode code points, counted after stripping). Unlike
    :meth:`SpamPredictor.clean_input` nothing is silently truncated.
    """
    text = _basic_clean(text)
    if len(text) > max_chars:
        raise InputTooLongError(
            f"This message is {len(text):,} characters long; the limit is {max_chars:,} characters. "
            "Please shorten it and press Detect again. No prediction was made.")
    return text


@dataclass
class Prediction:
    label: str                 # "spam" | "ham"
    spam_probability: float
    ham_probability: float
    confidence: float          # probability of the predicted label
    model: str
    truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class SpamPredictor:
    """Loads a serialised pipeline (normaliser + TF-IDF + classifier)."""

    def __init__(self, model_name: str = "logistic_regression"):
        if model_name not in config.MODEL_NAMES:
            raise ValueError(f"model_name must be one of {config.MODEL_NAMES}")
        path = config.model_path(model_name)
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run `python -m src.train` first.")
        self.model_name = model_name
        self.pipeline = joblib.load(path)
        meta_path = config.model_metadata_path(model_name)
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.threshold = float(self.metadata.get("decision_threshold", config.DECISION_THRESHOLD))
        self._spam_idx = list(self.pipeline.classes_).index(1)

    @staticmethod
    def clean_input(text) -> tuple[str, bool]:
        text = _basic_clean(text)
        truncated = len(text) > MAX_CHARS
        return text[:MAX_CHARS], truncated

    def predict(self, text) -> Prediction:
        text, truncated = self.clean_input(text)
        p_spam = float(self.pipeline.predict_proba([text])[0, self._spam_idx])
        label = "spam" if p_spam >= self.threshold else "ham"
        return Prediction(label=label, spam_probability=p_spam, ham_probability=1.0 - p_spam,
                          confidence=p_spam if label == "spam" else 1.0 - p_spam,
                          model=self.model_name, truncated=truncated)

    def predict_many(self, texts) -> list[Prediction]:
        return [self.predict(t) for t in texts]

    def explain(self, text):
        """Per-message explanation (see ``src.explain``) using the same input cleaning as :meth:`predict`."""
        from .explain import explain_text
        text, _ = self.clean_input(text)
        return explain_text(self.pipeline, text, threshold=self.threshold, model=self.model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify SMS messages as spam or ham.")
    parser.add_argument("messages", nargs="+")
    parser.add_argument("--model", default="logistic_regression", choices=config.MODEL_NAMES)
    args = parser.parse_args()
    predictor = SpamPredictor(args.model)
    for msg in args.messages:
        try:
            p = predictor.predict(msg)
            print(f"{p.label.upper():4s}  P(spam)={p.spam_probability:.3f}  | {msg}")
        except ValueError as exc:
            print(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
