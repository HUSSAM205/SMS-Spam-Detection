"""Dataset download/loading, label mapping, de-duplication and splitting."""
import json

import pandas as pd
import pytest

from src import config
from src.data_loader import (clean_and_deduplicate, duplicate_key, load_raw, load_split,
                             sha256_of, stratified_split, validate_raw)


@pytest.fixture(scope="module")
def raw():
    if not config.RAW_FILE.exists():
        pytest.skip("raw dataset not downloaded; run `python -m src.data_loader`")
    return load_raw(config.RAW_FILE)


def test_raw_file_is_the_official_uci_file():
    assert sha256_of(config.RAW_FILE) == config.RAW_FILE_SHA256


def test_raw_counts_match_uci(raw):
    report = validate_raw(raw)
    assert report["total_messages"] == 5574
    assert report["label_counts"] == {"ham": 4827, "spam": 747}
    assert report["invalid_labels"] == [] and report["malformed_lines"] == []
    assert report["missing_text"] == 0 and report["empty_text"] == 0


def test_label_mapping(raw):
    clean, _ = clean_and_deduplicate(raw)
    assert set(clean["label"]) == {"ham", "spam"}
    assert (clean["y"] == clean["label"].map({"ham": 0, "spam": 1})).all()
    first = clean.iloc[0]
    assert first["label"] == "ham" and first["text"].startswith("Go until jurong point")


def test_duplicates_removed(raw):
    clean, report = clean_and_deduplicate(raw)
    assert clean["text"].map(duplicate_key).is_unique
    assert report["duplicates_removed_total"] == len(raw) - len(clean)
    assert report["duplicates_removed_total"] > 400        # the collection is known to contain duplicates
    assert report["conflicting_label_rows_removed"] == 0


def test_deduplication_logic_on_toy_data():
    df = pd.DataFrame({"label": ["ham", "ham", "spam", "spam", "ham", "spam", "ham"],
                       "text": ["Hi there", "hi  THERE ", "WIN now", "WIN now", "", "same", "same"]})
    clean, rep = clean_and_deduplicate(df)
    assert rep["missing_or_empty_removed"] == 1
    assert rep["conflicting_label_rows_removed"] == 2            # "same" has both labels
    assert sorted(clean["text"]) == ["Hi there", "WIN now"]


def test_stratified_split_and_no_overlap(raw):
    clean, _ = clean_and_deduplicate(raw)
    train, test = stratified_split(clean)
    assert len(train) + len(test) == len(clean)
    assert abs(len(test) / len(clean) - 0.15) < 0.005
    assert abs(train["y"].mean() - test["y"].mean()) < 0.005      # stratified
    assert not set(train["text"].map(duplicate_key)) & set(test["text"].map(duplicate_key))


def test_split_is_reproducible(raw):
    clean, _ = clean_and_deduplicate(raw)
    a, _ = stratified_split(clean)
    b, _ = stratified_split(clean)
    assert a["text"].tolist() == b["text"].tolist()


def test_saved_split_matches_stats():
    train, test = load_split()
    stats = json.loads(config.DATASET_STATS_FILE.read_text(encoding="utf-8"))
    assert len(train) == stats["split"]["train"]["n"]
    assert len(test) == stats["split"]["test"]["n"]
    assert int(test["y"].sum()) == stats["split"]["test"]["spam"]
    assert not set(train["text"]) & set(test["text"])
