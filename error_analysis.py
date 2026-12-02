"""Error analysis of the final models' genuine test-set mistakes.

Every row in ``results/error_analysis.csv`` is an actual misclassification
produced by a saved final model on the hold-out test set. Phone numbers and
e-mail addresses are masked in the exported text. The "possible_reason"
column is a rule-based description of observable cues in the message (it is a
hypothesis to guide the manual discussion in the README, not ground truth).
"""
from __future__ import annotations

import re

import pandas as pd

from . import config
from .preprocessing import normalize_text
from .train import has_unusual_spelling

PROMO_WORDS = {
    "free", "win", "won", "winner", "prize", "claim", "cash", "award", "awarded", "offer", "urgent",
    "call", "txt", "text", "reply", "stop", "mobile", "guaranteed", "bonus", "tone", "ringtone",
    "voucher", "discount", "sale", "deal", "subscribe", "service", "credit", "draw", "chance", "selected",
}
_PHONE_MASK = re.compile(r"\+?\d(?:[ -]?\d){6,}")
_EMAIL_MASK = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def mask_personal(text: str) -> str:
    """Mask phone numbers and e-mail addresses for public-facing output."""
    text = _EMAIL_MASK.sub("[EMAIL]", str(text))
    return _PHONE_MASK.sub("[PHONE]", text)


def describe_cues(text: str) -> dict:
    norm = normalize_text(text)
    tokens = re.findall(r"<\w+>|\w+", norm)
    return {
        "n_tokens": len(tokens),
        "has_phone": "<phone>" in norm,
        "has_url": "<url>" in norm,
        "has_number": "<num>" in norm,
        "has_currency": bool(re.search(r"[£$€]", norm)),
        "promo_words": sorted({t for t in tokens if t in PROMO_WORDS}),
        "unusual_spelling": has_unusual_spelling(text),
        "upper_ratio": sum(c.isupper() for c in str(text)) / max(1, sum(c.isalpha() for c in str(text))),
    }


def possible_reason(text: str, error_type: str, p_spam: float) -> str:
    c = describe_cues(text)
    reasons = []
    if error_type == "false_positive":   # ham flagged as spam
        if c["promo_words"]:
            reasons.append(f"legitimate message uses promotional/spam vocabulary ({', '.join(c['promo_words'][:4])})")
        if c["has_phone"] or c["has_url"]:
            reasons.append("contains a phone number or link, a strong spam cue")
        if c["has_number"] or c["has_currency"]:
            reasons.append("contains numbers/prices, which are frequent in spam")
        if c["upper_ratio"] > 0.5:
            reasons.append("mostly upper-case, a typical spam style")
        if c["unusual_spelling"]:
            reasons.append("letter-digit spellings resemble spam obfuscation")
        if not reasons:
            reasons.append("ambiguous wording; no obvious spam cue")
    else:                                 # spam missed
        if not (c["has_phone"] or c["has_url"] or c["has_currency"]):
            reasons.append("no phone number, link or price - the strongest spam cues are absent")
        if not c["promo_words"]:
            reasons.append("conversational wording that resembles an ordinary personal message")
        if c["n_tokens"] <= 12:
            reasons.append("very short message with little evidence")
        if c["unusual_spelling"]:
            reasons.append("unusual letter-digit spellings")
        if not reasons:
            reasons.append("spam cues present but outweighed by ham-like words")
    if 0.35 <= p_spam <= 0.65:
        reasons.append("borderline probability (close to the 0.5 threshold)")
    return "; ".join(reasons)


def build_error_table() -> pd.DataFrame:
    pred = pd.read_csv(config.METRICS_DIR / "test_predictions.csv", encoding="utf-8",
                       keep_default_na=False, dtype={"text": str})
    rows = []
    for model_name in config.MODEL_NAMES:
        other = [m for m in config.MODEL_NAMES if m != model_name][0]
        wrong = pred[pred[f"pred_{model_name}"] != pred["y_true"]]
        for _, r in wrong.iterrows():
            p = float(r[f"p_spam_{model_name}"])
            etype = "false_positive" if r.y_true == 0 else "false_negative"
            predicted = config.LABEL_NAMES[int(r[f"pred_{model_name}"])]
            rows.append({
                "model": model_name,
                "error_type": etype,
                "actual": config.LABEL_NAMES[int(r.y_true)],
                "predicted": predicted,
                "p_spam": round(p, 4),
                "confidence_in_prediction": round(p if predicted == "spam" else 1 - p, 4),
                "other_model": other,
                "also_wrong_by_other_model": bool(r[f"pred_{other}"] != r.y_true),
                "message_masked": mask_personal(r.text),
                "possible_reason": possible_reason(r.text, etype, p),
            })
    df = pd.DataFrame(rows)
    return df.sort_values(["model", "error_type", "confidence_in_prediction"],
                          ascending=[True, True, False]).reset_index(drop=True)


def run(verbose: bool = True) -> pd.DataFrame:
    df = build_error_table()
    df.to_csv(config.RESULTS_DIR / "error_analysis.csv", index=False, encoding="utf-8")
    summary = df.groupby(["model", "error_type"]).size().unstack(fill_value=0)
    summary.to_csv(config.METRICS_DIR / "error_summary.csv")
    if verbose:
        print(f"[errors] {len(df)} genuine test-set errors written to results/error_analysis.csv")
        print(summary.to_string())
    if len(df) < 10 or df.error_type.nunique() < 2:
        print("[errors] WARNING: fewer than 10 errors or only one error type available")
    return df


if __name__ == "__main__":
    run()
