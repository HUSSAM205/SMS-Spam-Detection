"""Central configuration: paths, random seed and experiment constants.

Every module imports its paths and constants from here so the whole project
is reproducible from a single place.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.15          # stratified hold-out test set (proposal)
CV_FOLDS: int = 5                # stratified k-fold CV on the 85 % training part
DECISION_THRESHOLD: float = 0.5  # P(spam) >= threshold -> spam

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
LABEL_MAP = {"ham": 0, "spam": 1}
LABEL_NAMES = {0: "ham", 1: "spam"}

# --------------------------------------------------------------------------- #
# Dataset source (official UCI repository)
# --------------------------------------------------------------------------- #
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
UCI_DOI = "https://doi.org/10.24432/C5CC84"
RAW_FILENAME = "SMSSpamCollection"
# SHA-256 of the 'SMSSpamCollection' file inside the official UCI archive.
RAW_FILE_SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
EXPECTED_TOTAL = 5574
EXPECTED_SPAM = 747
EXPECTED_HAM = 4827

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

RAW_FILE = RAW_DIR / RAW_FILENAME
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
DATASET_STATS_FILE = METRICS_DIR / "dataset_stats.json"

MODEL_NAMES = ("naive_bayes", "logistic_regression")
MODEL_DISPLAY = {"naive_bayes": "Multinomial Naive Bayes",
                 "logistic_regression": "Logistic Regression"}


def model_path(model_name: str) -> Path:
    """Location of the serialized final pipeline for ``model_name``."""
    return MODELS_DIR / model_name / "model.joblib"


def model_metadata_path(model_name: str) -> Path:
    return MODELS_DIR / model_name / "metadata.json"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, METRICS_DIR,
              *(MODELS_DIR / m for m in MODEL_NAMES)):
        d.mkdir(parents=True, exist_ok=True)
