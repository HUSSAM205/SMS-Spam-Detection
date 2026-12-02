"""Classifier definitions and their hyper-parameter grids (proposal scope only)."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from . import config


def build_classifier(model_name: str):
    if model_name == "naive_bayes":
        return MultinomialNB()
    if model_name == "logistic_regression":
        # liblinear: deterministic, well suited to small sparse TF-IDF problems.
        return LogisticRegression(solver="liblinear", max_iter=5000, random_state=config.RANDOM_SEED)
    raise KeyError(f"Unknown model '{model_name}'")


# Naive Bayes: Laplace/Lidstone smoothing alpha.
# Logistic Regression: inverse regularisation strength C x class weighting.
PARAM_GRIDS: dict[str, dict] = {
    "naive_bayes": {
        "clf__alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
    },
    "logistic_regression": {
        "clf__C": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
        "clf__class_weight": [None, "balanced"],
    },
}
