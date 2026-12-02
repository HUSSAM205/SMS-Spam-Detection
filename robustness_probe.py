"""Small, controlled probe of modern phishing / URL patterns (qualitative robustness check).

The messages below were WRITTEN FOR THIS PROJECT (not taken from the dataset or
from real victims). Phone numbers use the Ofcom range reserved for drama
(07700 900xxx) and all domains/short-link paths are invented. Each category has
spam probes and, where it matters, legitimate "ham controls" that share the
surface pattern (e.g. a friend sending a bit.ly link), so that a model that
flags every link does not look good.

This is NOT an evaluation set: it is a handful of hand-picked examples, so it
can reveal *failure modes* but cannot estimate phishing detection rates. The
saved final models are used as they are; nothing is retrained or tuned on
these messages.

Run: ``python -m src.robustness_probe`` -> ``results/metrics/phishing_probe.csv``
"""
from __future__ import annotations

import pandas as pd

from . import config
from .preprocessing import URL_TOKEN, normalize_text
from .predict import SpamPredictor

UNCERTAIN_BAND = (0.35, 0.65)      # same borderline band as the error analysis
OUTPUT_FILE = config.METRICS_DIR / "phishing_probe.csv"

# (category, intended label, message)
PROBES: list[tuple[str, str, str]] = [
    # --- shortened URLs ------------------------------------------------------ #
    ("Shortened URL (with https://)", "spam",
     "Your parcel could not be delivered. Pay the £1.45 redelivery fee here: https://bit.ly/3kP9xQz"),
    ("Shortened URL (bare bit.ly)", "spam",
     "Your parcel could not be delivered. Pay the £1.45 redelivery fee here: bit.ly/3kP9xQz"),
    ("Shortened URL (bare bit.ly)", "spam", "Account alert: unusual sign-in detected. Verify now bit.ly/4Rt2wLm"),
    ("Shortened URL (with https://)", "ham", "Here are the photos from Saturday https://bit.ly/3hFm8Qa see you soon x"),
    ("Shortened URL (bare bit.ly)", "ham", "Here are the photos from Saturday bit.ly/3hFm8Qa see you soon x"),
    # --- suspicious URLs ----------------------------------------------------- #
    ("Suspicious URL (unlisted TLD, bare)", "spam",
     "Royal Post: your package is on hold. Confirm your address at royalpost-redeliver.top today"),
    ("Suspicious URL (unlisted TLD, https)", "spam",
     "Royal Post: your package is on hold. Confirm your address at https://royalpost-redeliver.top today"),
    ("Suspicious URL (listed TLD)", "spam",
     "Your bank account has been suspended. Restore access at secure-bank-verify.com/login immediately"),
    # --- modern phishing wording --------------------------------------------- #
    ("Modern phishing wording", "spam",
     "HMRC: You are eligible for a tax refund of £326.40. Submit your claim before midnight to receive it"),
    ("Modern phishing wording", "spam",
     "Hi Mum, I dropped my phone and this is my new number. Can you message me on WhatsApp? I need a favour"),
    ("Modern phishing wording", "spam",
     "Your one-time passcode was requested. If this was not you, call our fraud team on 07700 900461"),
    ("Modern phishing wording", "ham", "Your GP appointment is confirmed for Tuesday 10:30. Reply C to cancel."),
    # --- unusual spelling / numeric substitution ----------------------------- #
    ("Unusual spelling / numeric substitution", "spam", "Y0ur acc0unt is susp3nded. V3rify n0w to av0id l0ss"),
    ("Unusual spelling / numeric substitution", "spam", "C0ngratulati0ns! U h4ve w0n a fr33 iPh0ne. Cl4im 2day"),
    # --- currency patterns --------------------------------------------------- #
    ("Currency patterns", "spam", "Earn $500 a day from home. Limited places, reply YES to join"),
    ("Currency patterns", "spam", "Claim your €250 shopping voucher now, offer ends tonight"),
    ("Currency patterns", "ham", "Can you send me £20 for the concert tickets? I'll pay you back on Friday"),
    # --- urgent language ----------------------------------------------------- #
    ("Urgent language", "spam", "URGENT: final notice. Your account will be closed in 24 hours unless you act now"),
    ("Urgent language", "ham", "Urgent - can you pick up the kids at 3? My meeting is running late"),
    # --- mixed numbers and words --------------------------------------------- #
    ("Mixed numbers and words", "spam", "Txt WIN2024 to 80800 4 ur chance 2 win 1000s in prizes. 18+ T&Cs"),
    ("Mixed numbers and words", "ham", "Train gets in at 6.45, platform 2. Meet me by the cafe"),
    # --- unseen vocabulary --------------------------------------------------- #
    ("Unseen vocabulary", "spam",
     "Your crypto wallet has been flagged. Connect it to the Bitcoin recovery portal to unlock your NFT assets"),
    ("Unseen vocabulary", "spam", "Your Netflix subscription payment failed. Update your billing details to avoid suspension"),
    ("Unseen vocabulary", "ham", "Did you see the new Netflix series? We should binge it this weekend"),
]


def outcome(intended: str, p_spam: float) -> str:
    lo, hi = UNCERTAIN_BAND
    correct = (p_spam >= 0.5) == (intended == "spam")
    if lo <= p_spam <= hi:
        return "uncertain (correct)" if correct else "uncertain (wrong)"
    return "correct" if correct else "wrong"


def run_probe(probes=PROBES) -> pd.DataFrame:
    predictors = {m: SpamPredictor(m) for m in config.MODEL_NAMES}
    rows = []
    for i, (category, intended, text) in enumerate(probes, start=1):
        norm = normalize_text(text)
        row = {"id": i, "category": category, "intended_label": intended, "message": text,
               "url_mapped_to_placeholder": URL_TOKEN in norm, "normalized": norm}
        for m, pred in predictors.items():
            p = pred.predict(text).spam_probability
            row[f"p_spam_{m}"] = round(p, 4)
            row[f"outcome_{m}"] = outcome(intended, p)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (category, intended), g in df.groupby(["category", "intended_label"], sort=False):
        row = {"category": category, "intended_label": intended, "n": len(g)}
        for m in config.MODEL_NAMES:
            row[m] = ", ".join(f"{o} ({p:.2f})" for o, p in zip(g[f"outcome_{m}"], g[f"p_spam_{m}"]))
        out.append(row)
    return pd.DataFrame(out)


def run(verbose: bool = True) -> pd.DataFrame:
    df = run_probe()
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    if verbose:
        pd.set_option("display.width", 200)
        print(summarise(df).to_string(index=False))
    return df


if __name__ == "__main__":
    run()
