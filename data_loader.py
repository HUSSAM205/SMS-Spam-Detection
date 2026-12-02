"""Dataset acquisition, validation, de-duplication and stratified splitting.

Run ``python -m src.data_loader`` to download the official UCI SMS Spam
Collection, validate it, remove duplicates and write the train/test split.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


# --------------------------------------------------------------------------- #
# Download & validation
# --------------------------------------------------------------------------- #
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset(raw_dir: Path = config.RAW_DIR, force: bool = False,
                     url: str = config.UCI_DATASET_URL, timeout: int = 60) -> Path:
    """Download and extract the official UCI archive into ``raw_dir``.

    Only the two expected members (``SMSSpamCollection`` and ``readme``) are
    extracted, by name, so nothing else from the archive touches the disk.
    Returns the path of the raw data file.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / config.RAW_FILENAME
    if target.exists() and not force:
        return target

    request = urllib.request.Request(url, headers={"User-Agent": "sms-spam-detection-coursework/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()

    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Download from {url} is not a valid zip archive") from exc
    if archive.testzip() is not None:
        raise RuntimeError("Corrupted member detected in the downloaded archive")

    members = {Path(n).name: n for n in archive.namelist()}
    if config.RAW_FILENAME not in members:
        raise RuntimeError(f"'{config.RAW_FILENAME}' not found in archive: {list(members)}")
    for name in (config.RAW_FILENAME, "readme"):
        if name in members:
            (raw_dir / name).write_bytes(archive.read(members[name]))
    (raw_dir / "sms+spam+collection.zip").write_bytes(payload)

    provenance = {
        "source_url": url,
        "doi": config.UCI_DOI,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "zip_sha256": hashlib.sha256(payload).hexdigest(),
        "data_file_sha256": sha256_of(target),
        "license": "CC BY 4.0",
    }
    (raw_dir / "SOURCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return target


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Parse the tab-separated raw file: ``<label>\\t<message>`` per line.

    The file is split on the *first* tab only, so a tab inside a message would
    not break the record. Malformed lines are collected and reported.
    """
    rows, malformed = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            label, sep, text = line.partition("\t")
            if not sep:
                malformed.append(lineno)
                continue
            rows.append((label.strip().lower(), text))
    df = pd.DataFrame(rows, columns=["label", "text"])
    df.attrs["malformed_lines"] = malformed
    return df


def validate_raw(df: pd.DataFrame, path: Path = config.RAW_FILE) -> dict:
    """Validate the raw dataset against the published UCI statistics."""
    counts = df["label"].value_counts().to_dict()
    report = {
        "file_sha256": sha256_of(path),
        "sha256_matches_official": sha256_of(path) == config.RAW_FILE_SHA256,
        "total_messages": int(len(df)),
        "label_counts": {k: int(v) for k, v in counts.items()},
        "invalid_labels": sorted(set(df["label"]) - set(config.LABEL_MAP)),
        "missing_text": int(df["text"].isna().sum()),
        "empty_text": int((df["text"].fillna("").str.strip() == "").sum()),
        "malformed_lines": df.attrs.get("malformed_lines", []),
    }
    problems = []
    if report["invalid_labels"]:
        problems.append(f"unexpected labels {report['invalid_labels']}")
    if report["total_messages"] != config.EXPECTED_TOTAL:
        problems.append(f"expected {config.EXPECTED_TOTAL} messages, got {report['total_messages']}")
    if counts.get("spam") != config.EXPECTED_SPAM or counts.get("ham") != config.EXPECTED_HAM:
        problems.append(f"label counts {counts} differ from published 747 spam / 4827 ham")
    report["problems"] = problems
    if problems:
        raise ValueError("Dataset validation failed: " + "; ".join(problems))
    return report


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_WS = re.compile(r"\s+")


def duplicate_key(text: str) -> str:
    """Key used to detect duplicates: case-folded, whitespace-collapsed text.

    This is slightly stricter than exact string matching, so messages that only
    differ in capitalisation or spacing are also treated as duplicates and can
    never end up on both sides of the train/test split.
    """
    return _WS.sub(" ", str(text)).strip().casefold()


def clean_and_deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop missing/empty texts, resolve label conflicts and remove duplicates.

    * Exact duplicates and case/whitespace variants are collapsed to their
      first occurrence (file order).
    * If the same text appeared with *both* labels it would be ambiguous; all
      copies of such texts are dropped (the count is reported; it is 0 for the
      official file).
    """
    n0 = len(df)
    df = df.copy()
    df["text"] = df["text"].astype("string")
    missing = df["text"].isna() | (df["text"].str.strip() == "")
    df = df.loc[~missing].copy()

    exact_dups = int(df.duplicated(subset=["text"]).sum())
    df["_key"] = df["text"].map(duplicate_key)
    labels_per_key = df.groupby("_key")["label"].nunique()
    conflicting = set(labels_per_key[labels_per_key > 1].index)
    n_conflict_rows = int(df["_key"].isin(conflicting).sum())
    df = df.loc[~df["_key"].isin(conflicting)]

    before = len(df)
    dup_mask = df.duplicated(subset=["_key"], keep="first")
    dup_by_label = df.loc[dup_mask, "label"].value_counts().to_dict()
    df = df.loc[~dup_mask].drop(columns="_key").reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["y"] = df["label"].map(config.LABEL_MAP).astype(int)

    report = {
        "rows_before": int(n0),
        "missing_or_empty_removed": int(missing.sum()),
        "exact_duplicate_rows": exact_dups,
        "conflicting_label_rows_removed": n_conflict_rows,
        "duplicates_removed_total": int(before - len(df)),
        "case_whitespace_only_variants": int(before - len(df) - exact_dups),
        "duplicates_removed_by_label": {k: int(v) for k, v in dup_by_label.items()},
        "rows_after": int(len(df)),
        "label_counts_after": {k: int(v) for k, v in df["label"].value_counts().items()},
    }
    return df, report


def stratified_split(df: pd.DataFrame, test_size: float = config.TEST_SIZE,
                     seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(df, test_size=test_size, stratify=df["y"],
                                   random_state=seed, shuffle=True)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    overlap = set(train["text"].map(duplicate_key)) & set(test["text"].map(duplicate_key))
    if overlap:
        raise AssertionError(f"{len(overlap)} duplicate texts across train and test")
    return train, test


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def prepare_dataset(force_download: bool = False, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Download (if needed) -> validate -> de-duplicate -> split -> save."""
    config.ensure_dirs()
    path = download_dataset(force=force_download)
    raw = load_raw(path)
    validation = validate_raw(raw, path)
    clean, dedup = clean_and_deduplicate(raw)
    train, test = stratified_split(clean)

    def dist(frame: pd.DataFrame) -> dict:
        c = frame["label"].value_counts()
        return {"n": int(len(frame)), "ham": int(c.get("ham", 0)), "spam": int(c.get("spam", 0)),
                "spam_pct": round(100 * float(c.get("spam", 0)) / len(frame), 2)}

    stats = {
        "source": {"url": config.UCI_DATASET_URL, "doi": config.UCI_DOI, "license": "CC BY 4.0"},
        "validation": validation,
        "deduplication": dedup,
        "split": {"seed": config.RANDOM_SEED, "test_size": config.TEST_SIZE,
                  "raw": dist(raw), "deduplicated": dist(clean),
                  "train": dist(train), "test": dist(test),
                  "train_test_text_overlap": 0},
        "always_ham_accuracy_raw": round(validation["label_counts"]["ham"] / validation["total_messages"], 4),
    }
    train[["label", "y", "text"]].to_csv(config.TRAIN_FILE, index=False, encoding="utf-8")
    test[["label", "y", "text"]].to_csv(config.TEST_FILE, index=False, encoding="utf-8")
    config.DATASET_STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if verbose:
        print(f"[data] raw: {stats['split']['raw']}")
        print(f"[data] duplicates removed: {dedup['duplicates_removed_total']} "
              f"(exact {dedup['exact_duplicate_rows']}, case/space variants {dedup['case_whitespace_only_variants']})")
        print(f"[data] deduplicated: {stats['split']['deduplicated']}")
        print(f"[data] train: {stats['split']['train']}  test: {stats['split']['test']}")
    return train, test, stats


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the saved processed train/test split (creating it if missing)."""
    if not (config.TRAIN_FILE.exists() and config.TEST_FILE.exists()):
        prepare_dataset(verbose=False)
    read = lambda p: pd.read_csv(p, encoding="utf-8", keep_default_na=False, dtype={"text": str})  # noqa: E731
    return read(config.TRAIN_FILE), read(config.TEST_FILE)


if __name__ == "__main__":
    prepare_dataset()
