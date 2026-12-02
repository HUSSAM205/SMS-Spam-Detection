"""Streamlit demonstration of the SMS Spam Detection project (CMP4507).

Launch:  streamlit run app.py

The app only *loads* the saved pipelines from ``models/`` (no training at
start-up) and reads the experiment results from ``results/``. Predictions
work offline.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src import config, controlled_comparison, text_exploration
from src.controlled_comparison import feature_settings
from src.explain import FEATURE_TYPE_LABELS, WEIGHT_MEANING, highlight_html, top_features, words_without_features
from src.feature_extraction import FEATURE_CONFIGS
from src.predict import MAX_CHARS, InputTooLongError, SpamPredictor, validate_input
from src.preprocessing import normalize_text

st.set_page_config(page_title="SMS Spam Detector", page_icon=":material/sms:", layout="wide")

st.markdown("""
<style>
.result-card {border-radius: 14px; padding: 1.1rem 1.4rem; margin: .4rem 0 1rem 0; border: 2px solid;}
.result-spam {background: rgba(227, 73, 72, .10); border-color: #e34948;}
.result-ham  {background: rgba(0, 131, 0, .09);  border-color: #008300;}
.result-label {font-size: 2.4rem; font-weight: 800; letter-spacing: .06em; line-height: 1.1;}
.result-spam .result-label {color: #d03b3a;}
.result-ham  .result-label {color: #0a8a0a;}
.result-sub {margin: .2rem 0 0 0; opacity: .85;}
.small-note {font-size: .85rem; opacity: .75;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = {
    "Prize spam": "CONGRATULATIONS! You have been selected to receive a £500 shopping voucher. "
                  "Txt CLAIM to 80082 now to collect. T&Cs apply, 16+ only.",
    "Obfuscated spam": "FR33 entry!! W1N a brand new mobile 2day. Reply YES to 85023 or visit www.win-prizes-now.com",
    "Everyday ham": "Hey, are we still meeting for lunch at 1? I'll be a bit late, sorry!",
    "Ham with promo words": "Mum says the shop has a free parking offer this weekend, want to go on Saturday?",
    "Short ham": "Ok see you at home later",
}


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading trained model ...")
def get_predictor(model_name: str) -> SpamPredictor:
    return SpamPredictor(model_name)


@st.cache_resource(show_spinner=False)
def get_feature_settings() -> dict:
    """Feature-extraction parameters read from the SAVED pipelines (not from documentation)."""
    import joblib
    out = {}
    for m in config.MODEL_NAMES:
        out[("independent", m)] = feature_settings(joblib.load(config.model_path(m)))
        path = controlled_comparison.MATCHED_DIR / f"{m}.joblib"
        if path.exists():
            out[("controlled", m)] = feature_settings(joblib.load(path))
    return out


KEY_SETTINGS = {
    "normalize__class": "Preprocessing step",
    "features__word__analyzer": "Word analyzer", "features__word__ngram_range": "Word n-gram range",
    "features__word__token_pattern": "Word token pattern", "features__word__min_df": "Word min_df",
    "features__word__sublinear_tf": "Word sublinear TF",
    "features__char__analyzer": "Char analyzer", "features__char__ngram_range": "Char n-gram range",
    "features__char__min_df": "Char min_df", "features__char__preprocessor": "Char preprocessor",
    "features__char__sublinear_tf": "Char sublinear TF",
    "features__analyzer": "Analyzer", "features__ngram_range": "N-gram range",
}


def settings_table(a: dict, b: dict) -> tuple[pd.DataFrame, bool, list[str]]:
    rows = []
    for key, label in KEY_SETTINGS.items():
        if key in a or key in b:
            va, vb = a.get(key), b.get(key)
            fmt = lambda v: f"({v[0]}, {v[1]})" if isinstance(v, list) and len(v) == 2 else str(v)
            rows.append({"Setting": label, "Naive Bayes": fmt(va), "Logistic Regression": fmt(vb),
                         "Same?": "yes" if va == vb else "NO"})
    differing = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return pd.DataFrame(rows), not differing, differing


@st.cache_data
def load_results() -> dict:
    out = {}
    paths = {"test": config.METRICS_DIR / "test_metrics.json",
             "stats": config.DATASET_STATS_FILE,
             "selection": config.METRICS_DIR / "selection.json",
             "matched": controlled_comparison.RESULT_FILE,
             "near_dup": config.METRICS_DIR / "near_duplicate_robustness.json"}
    for key, path in paths.items():
        out[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    for key, path in {"comparison": config.RESULTS_DIR / "model_comparison.csv",
                      "cv": config.METRICS_DIR / "cv_summary.csv",
                      "paired": config.METRICS_DIR / "cv_paired_lr_vs_nb.csv",
                      "unusual": config.METRICS_DIR / "unusual_spelling_oof.csv",
                      "ranking": config.METRICS_DIR / "controlled_setting_ranking.csv"}.items():
        out[key] = pd.read_csv(path) if path.exists() else None
    return out


def set_example(text: str) -> None:
    st.session_state["message"] = text
    st.session_state.pop("last_result", None)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _model_file_stamp(model_name: str) -> float:
    """Modification time of the saved pipeline: part of cache keys so a retrained model is never served stale."""
    return config.model_path(model_name).stat().st_mtime


@st.cache_data(show_spinner=False)
def get_top_features(model_name: str, stamp: float, k: int = 15) -> pd.DataFrame:
    """Top spam/ham features computed from the SELECTED model's own fitted pipeline."""
    return top_features(get_predictor(model_name).pipeline, k=k)


def _split_stamp() -> tuple:
    """Modification times/sizes of the saved split: part of the exploration cache keys (no stale results)."""
    return tuple((p.stat().st_mtime, p.stat().st_size) for p in (config.TRAIN_FILE, config.TEST_FILE))


@st.cache_data(show_spinner="Analysing messages ...")
def _explore_frame(scope: str, stamp: tuple) -> pd.DataFrame:
    return text_exploration.load_scope(scope)


@st.cache_data(show_spinner=False)
def explore_summary(scope: str, stamp: tuple) -> dict:
    return text_exploration.class_summary(_explore_frame(scope, stamp))


@st.cache_data(show_spinner="Counting terms ...")
def explore_frequencies(scope: str, stamp: tuple, n: int, remove_stop: bool, hide_1: bool) -> pd.DataFrame:
    return text_exploration.term_frequencies(_explore_frame(scope, stamp), n, remove_stop, hide_1)


@st.cache_data(show_spinner=False)
def explore_lengths(scope: str, stamp: tuple) -> pd.DataFrame:
    return text_exploration.message_lengths(_explore_frame(scope, stamp))


@st.cache_data(show_spinner=False)
def explore_vocabulary(scope: str, stamp: tuple) -> dict:
    return text_exploration.vocabulary_stats(_explore_frame(scope, stamp))


def _readable_feature(name: str, ftype: str) -> str:
    return name.replace(" ", "␣") if ftype == "char_ngram" else name


def indicator_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Feature", "Type", "TF-IDF value", "Contribution (log-odds)"])
    return pd.DataFrame({
        "Feature": [_readable_feature(f, t) for f, t in zip(df.feature, df.feature_type)],
        "Type": df.feature_type.map(FEATURE_TYPE_LABELS),
        "TF-IDF value": df.value.round(3),
        "Contribution (log-odds)": df.contribution.round(3)})


def render_explanation(predictor: SpamPredictor, text: str, pred) -> None:
    """'Why this prediction?' section: exact per-feature contributions of the selected model."""
    with st.expander("Why this prediction? (explanation)", expanded=False):
        try:
            exp = predictor.explain(text)
        except (TypeError, ValueError, AssertionError) as exc:      # unsupported model / invalid input
            st.warning(f"An explanation is not available for this input: {exc}")
            return
        if exp.label != pred.label:             # cannot happen: both come from the same pipeline
            st.error("Internal check failed: explanation and prediction disagree; explanation hidden.")
            return
        kind = "coefficients" if exp.model == "logistic_regression" else "log-probability ratios"
        n_active = len(exp.contributions)
        st.markdown(
            f"**{config.MODEL_DISPLAY[exp.model]} predicted {exp.label.upper()}** "
            f"(P(spam) = {pct(exp.spam_probability)}, threshold {exp.threshold}). The model's score is a sum of "
            f"one term per text feature: TF-IDF value × the model's learned {kind}, plus a constant.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Constant term", f"{exp.bias:+.2f}", help="LR intercept, or NB log prior ratio "
                  "log P(spam) - log P(ham). Applies to every message.")
        c2.metric("Spam-side features", f"{exp.spam_total:+.2f}")
        c3.metric("Ham-side features", f"{exp.ham_total:+.2f}")
        c4.metric("Total log-odds", f"{exp.log_odds:+.2f}", help="Positive = spam side of the 0.5 threshold.")
        for note in exp.notes:
            st.info(note)
        if exp.highlight_available and n_active:
            st.markdown("**Message with highlighted words** - red pushes towards spam, green towards ham; "
                        "stronger colour = larger share. Hover a word for its score.")
            st.markdown(f"<div style='line-height: 2; white-space: pre-wrap; padding: .6rem .8rem; "
                        f"border: 1px solid rgba(128,128,128,.35); border-radius: 10px'>"
                        f"{highlight_html(text, exp.words)}</div>", unsafe_allow_html=True)
            unknown = words_without_features(exp)
            if unknown:
                st.caption("Not in the model's vocabulary (no influence): "
                           + ", ".join(f"`{w}`" for w in unknown[:12]) + (" ..." if len(unknown) > 12 else ""))
        s_col, h_col = st.columns(2)
        s_col.markdown("**Spam indicators** (push towards spam)")
        s_col.dataframe(indicator_frame(exp.indicators("spam")), hide_index=True, use_container_width=True)
        h_col.markdown("**Ham indicators** (push towards ham)")
        h_col.dataframe(indicator_frame(exp.indicators("ham")), hide_index=True, use_container_width=True)
        top_side = "spam" if exp.label == "spam" else "ham"
        top = exp.indicators(top_side, 3)
        top_txt = ", ".join(f"`{_readable_feature(f, t)}`" for f, t in zip(top.feature, top.feature_type))
        st.caption(
            f"Interpretation: the selected model associates the features of this message listed above with the "
            f"spam or ham class, based on patterns in its training data. Their combined contribution "
            f"({n_active} active features){' - led by ' + top_txt + ' -' if top_txt else ''} put the message on "
            f"the {exp.label} side of the threshold. These are learned statistical associations, not proof of "
            "intent, and a different model can weigh the same words differently. Character n-grams (shown "
            "with ␣ for a word boundary) are sub-word patterns; in the highlight their contribution is shared "
            "equally between their occurrences, so word colours are an approximation, while the tables are "
            f"exact (sum check error {exp.check_error:.1e}).")


# --------------------------------------------------------------------------- #
# Sidebar: model choice + headline numbers
# --------------------------------------------------------------------------- #
missing = [m for m in config.MODEL_NAMES if not config.model_path(m).exists()]
if missing:
    st.error("Trained models not found. Run `python -m src.train` first, then restart the app.")
    st.stop()

results = load_results()
with st.sidebar:
    st.header("Model")
    model_name = st.radio("Classifier used for detection", config.MODEL_NAMES,
                          format_func=lambda m: config.MODEL_DISPLAY[m], index=1,
                          help="Both models are saved pipelines trained on the same data.")
    predictor = get_predictor(model_name)
    meta = predictor.metadata
    st.caption(f"Features: {meta.get('feature_setting_description', FEATURE_CONFIGS[meta['features']]['description'])}"
               " (independently optimised model)")
    st.caption("Hyper-parameters: " + ", ".join(f"{k.split('__')[-1]}={v}" for k, v in meta["best_params"].items()))
    if results["test"]:
        r = results["test"]["results"][model_name]
        st.subheader("Hold-out test performance")
        c1, c2 = st.columns(2)
        c1.metric("Spam precision", pct(r["spam_precision"]))
        c2.metric("Spam recall", pct(r["spam_recall"]))
        c1.metric("Spam F1", pct(r["spam_f1"]))
        c2.metric("Accuracy", pct(r["accuracy"]))
        st.caption(f"Test set: {results['test']['test_size']} unseen messages "
                   f"({results['test']['test_spam']} spam). Decision threshold P(spam) ≥ {predictor.threshold}.")

st.title("SMS Spam Detection")
st.caption("CMP4507 Text Mining term project - TF-IDF features with Multinomial Naive Bayes and Logistic Regression, "
           "trained on the UCI SMS Spam Collection.")

tab_detect, tab_perf, tab_compare, tab_explore, tab_about = st.tabs(
    ["Detect", "Model performance", "Model comparison", "Text exploration", "How it works"])

# --------------------------------------------------------------------------- #
# Detect
# --------------------------------------------------------------------------- #
with tab_detect:
    left, right = st.columns([3, 2], gap="large")
    with left:
        # No ``max_chars`` here on purpose: Streamlit's front end silently IGNORES an edit/paste that would
        # exceed max_chars (the box keeps the old text), which made "Detect" classify the previous message.
        # The length limit is enforced server-side by validate_input() before any prediction instead.
        st.text_area("SMS message", key="message", height=170,
                     placeholder="Type or paste an SMS message here ...",
                     help=f"Up to {MAX_CHARS:,} characters. Longer messages are rejected with a message, "
                          "never cut silently.")
        n_chars = len(str(st.session_state.get("message") or "").strip())
        st.caption(f"{n_chars:,} / {MAX_CHARS:,} characters"
                   + (" - too long, please shorten the message" if n_chars > MAX_CHARS else ""))
        detect = st.button("Detect", type="primary", use_container_width=True)
        st.markdown("**Try an example**")
        cols = st.columns(3)
        for i, (name, text) in enumerate(EXAMPLES.items()):
            cols[i % 3].button(name, on_click=set_example, args=(text,), use_container_width=True)

    with right:
        current_input = st.session_state.get("message") or ""
        if detect:
            try:
                text = validate_input(current_input)          # validation BEFORE prediction
                st.session_state["last_result"] = {"pred": predictor.predict(text), "text": text,
                                                   "input": current_input}
            except ValueError as exc:                          # empty / too long -> no stale result survives
                st.session_state.pop("last_result", None)
                (st.error if isinstance(exc, InputTooLongError) else st.warning)(str(exc))
        last = st.session_state.get("last_result")
        stale = False
        if isinstance(last, dict) and last.get("input") != current_input:
            # The text was edited after the last detection: never show the old verdict for the new text.
            st.session_state.pop("last_result", None)
            last, stale = None, True
            st.info("The message was changed after the last detection. Press **Detect** to classify the "
                    "current text.")
        elif not isinstance(last, dict):
            last = None
        if last is not None:
            pred, text = last["pred"], last["text"]
            if pred.model != model_name:            # model switched -> recompute
                pred = predictor.predict(text)
            is_spam = pred.label == "spam"
            css = "result-spam" if is_spam else "result-ham"
            verdict = "SPAM" if is_spam else "HAM"
            sub = ("This message looks like unsolicited spam." if is_spam
                   else "This looks like a normal (legitimate) message.")
            st.markdown(f"<div class='result-card {css}'><div class='result-label'>{verdict}</div>"
                        f"<div class='result-sub'>{sub}</div></div>", unsafe_allow_html=True)
            st.metric("Probability of spam", pct(pred.spam_probability))
            st.progress(min(max(pred.spam_probability, 0.0), 1.0))
            st.caption(f"Confidence in this prediction: {pct(pred.confidence)} - "
                       f"model: {config.MODEL_DISPLAY[pred.model]}")
            if pred.truncated:
                st.info("Very long input: only the first 5,000 characters were analysed.")
            other = [m for m in config.MODEL_NAMES if m != model_name][0]
            op = get_predictor(other).predict(text)
            st.caption(f"Second opinion - {config.MODEL_DISPLAY[other]}: **{op.label.upper()}** "
                       f"(P(spam) = {pct(op.spam_probability)})")
            with st.expander("What the model sees after preprocessing"):
                st.code(normalize_text(text) or "(empty)", language=None)
        elif not detect and not stale:
            st.info("Enter a message and press **Detect** to classify it.")
    if last is not None:                      # full width below both columns: room for the tables
        render_explanation(predictor, text, pred)

# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #
with tab_perf:
    st.subheader(f"{config.MODEL_DISPLAY[model_name]} - unseen test set")
    if results["test"]:
        r = results["test"]["results"][model_name]
        base = results["test"]["results"]["always_ham"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Spam precision", pct(r["spam_precision"]))
        m2.metric("Spam recall", pct(r["spam_recall"]))
        m3.metric("Spam F1", pct(r["spam_f1"]))
        m4.metric("Accuracy", pct(r["accuracy"]), delta=f"{100 * (r['accuracy'] - base['accuracy']):+.1f} pts vs always-ham",
                  delta_color="off")
        st.caption(f"Independently optimised model - features: {meta.get('feature_setting_description', meta['features'])}. "
                   f"Cross-validated spam F1 on the training set: {meta['cv']['f1']['mean']:.4f} "
                   f"± {meta['cv']['f1']['std']:.4f} (5 folds).")
    c1, c2 = st.columns([2, 3])
    cm_path = config.FIGURES_DIR / f"confusion_matrix_{model_name}.png"
    if cm_path.exists():
        c1.image(str(cm_path), caption="Confusion matrix (counts and row %)")
    with c2:
        # Computed from the SELECTED model's own fitted pipeline (its vectorizer vocabulary and its weights);
        # the cache key contains the model name and the model file's timestamp.
        st.markdown(f"**Most influential features - {config.MODEL_DISPLAY[model_name]}**")
        try:
            top = get_top_features(model_name, _model_file_stamp(model_name))
        except (TypeError, ValueError) as exc:
            top = None
            st.warning(f"Feature information is not available for this model: {exc}")
        if top is not None and not top.empty:
            import altair as alt
            chart_df = top.assign(
                label=[_readable_feature(f, t) for f, t in zip(top.feature, top.feature_type)],
                kind=top.feature_type.map(FEATURE_TYPE_LABELS),
                indicator=top["class"].map({"spam": "Spam indicator", "ham": "Ham indicator"}))
            chart = (alt.Chart(chart_df).mark_bar().encode(
                x=alt.X("weight:Q", title=WEIGHT_MEANING[top.model.iat[0]]),
                y=alt.Y("label:N", sort=alt.EncodingSortField("weight", order="descending"), title=None),
                color=alt.Color("indicator:N", title=None,
                                scale=alt.Scale(domain=["Spam indicator", "Ham indicator"],
                                                range=["#e34948", "#008300"])),
                tooltip=["label", "kind", alt.Tooltip("weight:Q", format="+.3f")])
                .properties(height=22 * len(chart_df) + 40))
            st.altair_chart(chart, use_container_width=True)
            st.caption(f"Top 15 spam and ham features of the **{config.MODEL_DISPLAY[model_name]}** pipeline, read from "
                       f"the saved model ({meta.get('feature_setting_description', meta['features'])}). "
                       + ("Naive Bayes weight = how much more likely the feature is under spam than ham (log ratio). "
                          if model_name == "naive_bayes" else
                          "Logistic Regression weight = learned coefficient. ")
                       + "Global weights describe the model, not one message; see *Why this prediction?* on the "
                         "Detect tab for a per-message explanation. ␣ marks a word boundary in character n-grams.")
    if model_name == "logistic_regression":
        feat_path = config.FIGURES_DIR / "lr_top_features_word.png"
        final_feat = config.FIGURES_DIR / "lr_top_features_final.png"
        if feat_path.exists() or final_feat.exists():
            with st.expander("Saved evaluation figures: Logistic Regression coefficients"):
                if feat_path.exists():
                    st.image(str(feat_path), caption="Word-level LR (uni+bigram, CV-best) - most influential "
                                                     "word features")
                if final_feat.exists():
                    st.image(str(final_feat), caption="Final LR model (word + character n-grams)")

    nd_res = results.get("near_dup")
    with st.expander("Robustness check: test messages that are near-copies of training messages (additional analysis)"):
        if not nd_res:
            st.info("Not computed yet. Run `python -m src.near_duplicates`.")
        else:
            ndc = nd_res["near_duplicates"]
            st.markdown(
                f"Exact duplicates were removed before splitting, but spam campaigns reuse *templates* (same text, "
                f"different phone number or claim code). Using {nd_res['method_description']} (fitted on training "
                f"texts only) and a threshold of {nd_res['primary_threshold']:.2f}, **{ndc['spam']} of "
                f"{nd_res['test_spam']} test spam** and **{ndc['ham']} test ham** messages have a near-copy in the "
                "training set. The table recomputes the metrics from the *official saved test predictions* without "
                "those messages. **The official results above are unchanged.**")
            sub = nd_res["metrics_remove_all_near_duplicates"]["independently_optimised"][model_name]
            names = {"full_test_set": "Official full test set", "without_near_duplicates": "Without near-duplicates",
                     "near_duplicates_only": "Near-duplicates only"}
            rob = pd.DataFrame([{"Test subset": names[k], "Messages": v["n"], "Spam": v["n_spam"],
                                 "Spam precision": v["spam_precision"], "Spam recall": v["spam_recall"],
                                 "Spam F1": v["spam_f1"], "Accuracy": v["accuracy"], "FN": v["fn"], "FP": v["fp"]}
                                for k, v in sub.items() if v])
            st.dataframe(rob.style.format({c: "{:.4f}" for c in ("Spam precision", "Spam recall", "Spam F1",
                                                                  "Accuracy")}),
                         hide_index=True, use_container_width=True)
            fig = config.FIGURES_DIR / "near_duplicate_sensitivity.png"
            if fig.exists():
                st.image(str(fig), caption="Sensitivity to the similarity threshold (both models)")
            nd_only = sub.get("near_duplicates_only")
            nd_errors = (nd_only["fn"] + nd_only["fp"]) if nd_only else 0
            why = ("every error the model makes is on a message *without* a near-copy - the near-copies are all "
                   "classified correctly. Removing them therefore keeps the same errors but fewer easy spam messages, "
                   "so F1 drops." if nd_errors == 0 else
                   f"the model makes {nd_errors} error(s) on near-copies and the rest on other messages; near-copies "
                   "are easier on average, so removing them lowers F1.")
            st.caption(
                f"Interpretation: {why} This shows the official numbers are somewhat optimistic for "
                "genuinely new spam; it is **not** an unbiased estimate of real-world performance (the filtered set "
                "is small, ~56 spam, and lexical similarity misses paraphrases). The exact count depends on the "
                "similarity method and threshold - see the README and "
                "`results/metrics/near_duplicate_sensitivity.csv`.")

# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
with tab_compare:
    METRIC_COLS = {"accuracy": "Accuracy", "spam_precision": "Spam precision", "spam_recall": "Spam recall",
                   "spam_f1": "Spam F1", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP"}
    FMT4 = {c: "{:.4f}" for c in ["Accuracy", "Spam precision", "Spam recall", "Spam F1",
                                  "CV spam F1", "CV spam recall"]}

    def result_frame(rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df["Model"] = df["model"].map(lambda m: config.MODEL_DISPLAY.get(m, "Always-ham baseline"))
        df["Feature setting"] = df["feature_setting"]
        return df[["Model", "Feature setting", *METRIC_COLS]].rename(columns=METRIC_COLS)

    st.subheader("Primary research question")
    st.markdown("> *Does Logistic Regression achieve a higher **spam F1-score** and **spam recall** than "
                "Multinomial Naive Bayes when both use the **same TF-IDF features** and the same data splits?*")
    st.markdown(
        "Two different questions are answered separately on this page:\n\n"
        "- **Controlled comparison (answers the research question).** Both algorithms receive *exactly* the "
        "same preprocessing and TF-IDF settings. Only the algorithm-specific hyper-parameters are tuned "
        "(NB: `alpha`; LR: `C`, `class_weight`). The shared feature setting was chosen by 5-fold "
        "cross-validation on the training set only.\n"
        "- **Independently optimised models (the deployed models).** Each algorithm was free to pick its own best "
        "feature setting, so the two models do **not** use identical features. This shows how good each "
        "algorithm can get, but it is not a controlled comparison of the algorithms.")

    tm, mc = results["test"], results["matched"]
    fs = get_feature_settings()
    if tm and mc and "controlled_comparison" in tm and ("controlled", "naive_bayes") in fs:
        cc = tm["controlled_comparison"]
        st.divider()
        st.subheader("A. Controlled comparison - identical TF-IDF features")
        st.markdown(f"**Shared feature setting:** {cc['feature_setting']}  \n"
                    f"**How it was chosen:** {mc['selection_rule']}.")

        table, same, differing = settings_table(fs[("controlled", "naive_bayes")],
                                                fs[("controlled", "logistic_regression")])
        st.markdown("**Feature settings read from the saved models** (`models/matched/`)")
        st.dataframe(table, hide_index=True, use_container_width=True)
        n_params = len(fs[("controlled", "naive_bayes")])
        if same:
            st.success(f"All {n_params} preprocessing and TF-IDF parameters are identical for both models; both "
                       f"learned the same vocabulary of {mc['n_features']['naive_bayes']:,} features.")
        else:
            st.error(f"Feature settings differ: {differing}")

        st.markdown("**Cross-validation on the training set** (5 folds, same folds for both models)")
        pc = mc["paired_cv"]
        cvt = pd.DataFrame([
            {"Model": config.MODEL_DISPLAY[m],
             "Tuned hyper-parameters": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in mc["classifier_params"][m].items()),
             "CV spam F1": mc["cv"][m]["f1"]["mean"], "± sd": mc["cv"][m]["f1"]["std"],
             "CV spam recall": mc["cv"][m]["recall"]["mean"], "CV spam precision": mc["cv"][m]["precision"]["mean"]}
            for m in config.MODEL_NAMES])
        st.dataframe(cvt.style.format({"CV spam F1": "{:.4f}", "± sd": "{:.4f}", "CV spam recall": "{:.4f}",
                                       "CV spam precision": "{:.4f}"}), hide_index=True, use_container_width=True)
        oof = mc["cv_out_of_fold"]["mcnemar_lr_vs_nb"]
        folds = config.CV_FOLDS
        ties = lambda m: folds - pc[f"lr_wins_folds_{m}"] - pc[f"nb_wins_folds_{m}"]
        st.caption(f"Paired over the same folds (LR - NB, mean): spam F1 {pc['lr_minus_nb_f1']:+.4f}, with LR higher "
                   f"in {pc['lr_wins_folds_f1']} of {folds} folds, NB higher in {pc['nb_wins_folds_f1']}, "
                   f"{ties('f1')} tied; spam recall {pc['lr_minus_nb_recall']:+.4f}, with LR higher in "
                   f"{pc['lr_wins_folds_recall']}, NB higher in {pc['nb_wins_folds_recall']}, {ties('recall')} tied. "
                   "These fold-level results are descriptive: with only 5 folds no significance test is relied on. "
                   f"Out-of-fold predictions on all {mc['train_size']:,} training messages: "
                   f"{oof['a_correct_b_wrong']} messages only LR got right, {oof['a_wrong_b_correct']} only NB got "
                   f"right (exact McNemar p = {oof['p_value']:.2f}).")

        st.markdown("**Hold-out test set** (774 unseen messages, 96 spam)")
        ctest = result_frame([tm["results"]["always_ham"], *cc["results"].values()])
        st.dataframe(ctest.style.format(FMT4), hide_index=True, use_container_width=True)
        cm = cc["mcnemar_lr_vs_nb"]
        st.caption(f"Exact McNemar test LR vs NB on the test set: {cm['a_correct_b_wrong']} messages only LR got "
                   f"right, {cm['a_wrong_b_correct']} only NB got right, p = {cm['p_value']:.3f}.")

        nb_c, lr_c = cc["results"]["naive_bayes"], cc["results"]["logistic_regression"]
        ranking = results["paired"]
        n_set = len(ranking) if ranking is not None else 0
        lr_f1_wins = int((ranking.lr_minus_nb_f1 > 0).sum()) if n_set else 0
        lr_rec_wins = int((ranking.lr_minus_nb_recall > 0).sum()) if n_set else 0
        detected = lambda p: ("a statistically significant difference was detected" if p < 0.05 else
                              "no statistically significant difference was detected")
        test_leader = ("NB is slightly ahead" if nb_c["spam_f1"] > lr_c["spam_f1"]
                       else "LR is ahead" if lr_c["spam_f1"] > nb_c["spam_f1"] else "the two models tie")
        hypothesis = ("supported on the test set" if lr_c["spam_f1"] > nb_c["spam_f1"]
                      and lr_c["spam_recall"] > nb_c["spam_recall"] else "not confirmed on the test set")
        n_disc = cm["a_correct_b_wrong"] + cm["a_wrong_b_correct"]
        st.info(
            "**Answer (computed from the saved results).** "
            f"In cross-validation with identical features, LR has a higher mean spam F1 in {lr_f1_wins} of "
            f"{n_set} feature settings and a higher mean spam recall in {lr_rec_wins} of {n_set}. On the shared "
            f"setting the mean CV gap is small (F1 {pc['lr_minus_nb_f1']:+.4f}, recall {pc['lr_minus_nb_recall']:+.4f}); "
            f"LR is higher in {pc['lr_wins_folds_f1']} of {folds} folds on F1 and NB in {pc['nb_wins_folds_f1']}. "
            f"Out-of-fold McNemar on the training set: {detected(oof['p_value'])} (p = {oof['p_value']:.2f}). "
            f"On the hold-out test set {test_leader} "
            f"(spam F1 NB {nb_c['spam_f1']:.3f} vs LR {lr_c['spam_f1']:.3f}; recall NB {nb_c['spam_recall']:.3f} vs "
            f"LR {lr_c['spam_recall']:.3f}); {detected(cm['p_value'])} (McNemar p = {cm['p_value']:.2f}, "
            f"{n_disc} discordant messages). "
            f"The hypothesis that LR outperforms NB is therefore {hypothesis}. Not detecting a difference does "
            "**not** prove the models are equivalent: the test set is too small to detect differences of about "
            "one percentage point.")

        c1, c2 = st.columns(2)
        for col, m in zip((c1, c2), config.MODEL_NAMES):
            path = config.FIGURES_DIR / f"confusion_matrix_controlled_{m}.png"
            if path.exists():
                col.image(str(path), caption=f"{config.MODEL_DISPLAY[m]} - controlled comparison")
        if (config.FIGURES_DIR / "controlled_comparison_cv.png").exists():
            st.image(str(config.FIGURES_DIR / "controlled_comparison_cv.png"),
                     caption="Every column uses identical TF-IDF settings for both models")
        if ranking is not None:
            with st.expander("Paired CV comparison for every identical feature setting"):
                show = ranking[["setting_description", "selected_shared_setting", "identical_feature_settings",
                                "nb_f1", "lr_f1", "lr_minus_nb_f1", "lr_wins_folds_f1", "nb_wins_folds_f1",
                                "nb_recall", "lr_recall", "lr_minus_nb_recall", "lr_wins_folds_recall",
                                "nb_wins_folds_recall"]].rename(columns={
                    "setting_description": "Feature setting (both models)", "selected_shared_setting": "Shared",
                    "identical_feature_settings": "Identical", "nb_f1": "NB F1", "lr_f1": "LR F1",
                    "lr_minus_nb_f1": "LR-NB F1", "lr_wins_folds_f1": "F1: LR fold wins",
                    "nb_wins_folds_f1": "F1: NB fold wins", "nb_recall": "NB recall", "lr_recall": "LR recall",
                    "lr_minus_nb_recall": "LR-NB recall", "lr_wins_folds_recall": "Recall: LR fold wins",
                    "nb_wins_folds_recall": "Recall: NB fold wins"})
                st.dataframe(show.round(4), hide_index=True, use_container_width=True)
                st.caption("Descriptive comparison over 5 folds (remaining folds are ties). Paired t-test p-values "
                           "are stored in results/metrics/cv_paired_lr_vs_nb.csv but are not used for conclusions: "
                           "5 folds give very little power and the folds share most of their training data.")
    else:
        st.warning("Controlled comparison results not found. Run `python -m src.train`.")

    st.divider()
    st.subheader("B. Independently optimised models (used for detection)")
    if tm:
        ind = tm.get("independently_optimised", {})
        itest = result_frame([tm["results"][k] for k in ("always_ham", "naive_bayes", "logistic_regression")])
        st.dataframe(itest.style.format(FMT4), hide_index=True, use_container_width=True)
        if ("independent", "naive_bayes") in fs:
            table, same, differing = settings_table(fs[("independent", "naive_bayes")],
                                                    fs[("independent", "logistic_regression")])
            if not same:
                st.warning("These two models do **not** use identical features. Differing parameter(s): "
                           + ", ".join(f"`{d}`" for d in differing)
                           + ". Use section A for the algorithm comparison.")
            with st.expander("Feature settings of the independently optimised models (from the saved files)"):
                st.dataframe(table, hide_index=True, use_container_width=True)
        im = ind.get("mcnemar_lr_vs_nb", tm["mcnemar"].get("independent_lr_vs_nb"))
        st.caption(f"Exact McNemar test LR vs NB: {im['a_correct_b_wrong']} vs {im['a_wrong_b_correct']} discordant "
                   f"messages, p = {im['p_value']:.3f}. The always-ham baseline reaches high accuracy but detects "
                   "no spam at all.")
    c1, c2 = st.columns(2)
    for col, fig, cap in ((c1, "test_metrics_comparison.png", "Test-set spam metrics (independently optimised)"),
                          (c2, "class_distribution.png", "Class distribution")):
        if (config.FIGURES_DIR / fig).exists():
            col.image(str(config.FIGURES_DIR / fig), caption=cap)
    if (config.FIGURES_DIR / "model_comparison_cv.png").exists():
        st.image(str(config.FIGURES_DIR / "model_comparison_cv.png"),
                 caption="Independently optimised: within a feature family each model may pick a different "
                         "character n-gram range")
    if results["cv"] is not None:
        with st.expander("Cross-validation results per feature family (independent optimisation)"):
            cv = results["cv"][["model", "features", "cv_f1_mean", "cv_f1_std", "cv_recall_mean",
                                "cv_precision_mean", "best_params"]].copy()
            cv["model"] = cv["model"].map(config.MODEL_DISPLAY)
            cv["features"] = cv["features"].map(lambda f: FEATURE_CONFIGS[f]["description"])
            st.dataframe(cv, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- #
# Text exploration (descriptive analysis of the corpus; does not touch the models)
# --------------------------------------------------------------------------- #
with tab_explore:
    import altair as alt

    SPAM_C, HAM_C = "#e34948", "#2a78d6"
    CLASS_SCALE = alt.Scale(domain=["spam", "ham"], range=[SPAM_C, HAM_C])

    st.subheader("Text exploration")
    st.markdown("Descriptive text mining of the SMS corpus: how spam and ham differ in vocabulary, phrasing and "
                "length. Nothing on this tab trains, tunes or changes a model.")
    scope = st.radio("Data scope", list(text_exploration.SCOPES), format_func=text_exploration.SCOPES.get,
                     horizontal=True, key="explore_scope",
                     help="Default: the training split, so that exploring the data does not use the hold-out test "
                          "messages. All scopes use the de-duplicated split saved in data/processed/.")
    try:
        stamp = _split_stamp()
        summary = explore_summary(scope, stamp)
    except (OSError, ValueError) as exc:
        summary = None
        st.error(f"The dataset could not be loaded for exploration: {exc}")

    if summary is not None and summary["total"] == 0:
        st.warning("The selected data scope contains no messages.")
    elif summary is not None:
        st.caption(f"Scope: **{text_exploration.SCOPES[scope]}** - {summary['total']:,} messages. Tokens are "
                   "produced exactly like the models' word features: lowercased, URLs / e-mails / phone numbers / "
                   "stand-alone numbers replaced by `<url>`, `<email>`, `<phone>`, `<num>`.")

        # ---- 1. overview ---------------------------------------------------- #
        st.markdown("#### 1. Dataset overview")
        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Messages", f"{summary['total']:,}")
        o2.metric("Spam", f"{summary['spam']:,}")
        o3.metric("Ham", f"{summary['ham']:,}")
        o4.metric("Spam share", f"{summary['spam_pct']:.1f}%")
        o5.metric("Ham share", f"{summary['ham_pct']:.1f}%")
        dist = pd.DataFrame({"class": ["spam", "ham"], "messages": [summary["spam"], summary["ham"]],
                             "share": [summary["spam_pct"], summary["ham_pct"]]})
        st.altair_chart(alt.Chart(dist).mark_bar().encode(
            x=alt.X("messages:Q", title="Number of messages"), y=alt.Y("class:N", title=None, sort=["spam", "ham"]),
            color=alt.Color("class:N", scale=CLASS_SCALE, legend=None),
            tooltip=["class", "messages", alt.Tooltip("share:Q", format=".1f", title="share %")])
            .properties(height=170, title="Class distribution (spam is the minority class)"),
            use_container_width=True)

        # ---- 2. frequencies -------------------------------------------------- #
        st.markdown("#### 2. Word and n-gram frequency")
        f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.4, 1.2])
        n_gram = f1.selectbox("Terms", [1, 2, 3], format_func={1: "Words (unigrams)", 2: "Word pairs (bigrams)",
                                                              3: "Word triples (trigrams)"}.get, key="explore_n")
        measure = f2.selectbox("Frequency measure", ["doc_pct", "per_1k"], key="explore_measure",
                               format_func={"doc_pct": "% of the class's messages",
                                            "per_1k": "Occurrences per 1,000 tokens"}.get)
        k = f3.slider("Terms per class", 5, 30, 15, key="explore_k")
        remove_stop = f4.toggle("Remove stop words", value=True, key="explore_stop",
                                help="scikit-learn's English stop-word list. For word pairs/triples only n-grams made "
                                     "entirely of stop words (e.g. 'in the') are removed. Placeholders are kept.")
        hide_1 = f4.toggle("Hide one-letter tokens", value=False, key="explore_hide1",
                           help="One-letter tokens are mostly contraction fragments (it's -> it + s, I'm -> i + m) "
                                "and SMS-speak (u, r). The model sees them, so they are shown by default.")
        freq = explore_frequencies(scope, stamp, n_gram, remove_stop, hide_1)
        unit_title = "% of messages of the class containing the term" if measure == "doc_pct" else \
            "Occurrences per 1,000 tokens of the class"
        if freq.empty:
            st.info("No terms found for these settings.")
        else:
            c_spam, c_ham = st.columns(2)
            for col, label, color in ((c_spam, "spam", SPAM_C), (c_ham, "ham", HAM_C)):
                top = text_exploration.top_terms(freq, label, k, by=measure)
                col.altair_chart(alt.Chart(top).mark_bar(color=color).encode(
                    x=alt.X(f"{label}_{measure}:Q", title=unit_title),
                    y=alt.Y("term:N", sort="-x", title=None),
                    tooltip=["term", alt.Tooltip(f"{label}_count:Q", title="raw count"),
                             alt.Tooltip(f"{label}_doc_pct:Q", format=".2f", title="% of messages"),
                             alt.Tooltip(f"{label}_per_1k:Q", format=".2f", title="per 1,000 tokens")])
                    .properties(height=24 * len(top) + 70, title=f"Most frequent in {label.upper()}"),
                    use_container_width=True)
            comp_terms = pd.concat([text_exploration.top_terms(freq, c, min(k, 10), by=measure)
                                    for c in ("spam", "ham")]).drop_duplicates("term")
            comp = comp_terms.melt(id_vars="term", value_vars=[f"spam_{measure}", f"ham_{measure}"],
                                   var_name="class", value_name="value")
            comp["class"] = comp["class"].str.split("_").str[0]
            order = comp_terms.assign(diff=comp_terms[f"spam_{measure}"] - comp_terms[f"ham_{measure}"]) \
                .sort_values("diff", ascending=False).term.tolist()
            st.altair_chart(alt.Chart(comp).mark_bar().encode(
                x=alt.X("term:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45)),
                xOffset=alt.XOffset("class:N", sort=["spam", "ham"]),
                y=alt.Y("value:Q", title=unit_title),
                color=alt.Color("class:N", scale=CLASS_SCALE, title="Class"),
                tooltip=["term", "class", alt.Tooltip("value:Q", format=".2f")])
                .properties(height=300, title="Top terms of both classes side by side (normalised per class)"),
                use_container_width=True)

            st.markdown("**Most class-distinctive terms** - ranked by the smoothed log2 ratio of the share of spam "
                        "vs ham messages containing the term (terms in at least 5 messages of the class).")
            d_spam = text_exploration.distinctive_terms(freq, "spam", k)
            d_ham = text_exploration.distinctive_terms(freq, "ham", k)
            dist_df = pd.concat([d_spam.assign(side="spam"), d_ham.assign(side="ham")])
            if dist_df.empty:
                st.info("Not enough data for distinctive terms.")
            else:
                st.altair_chart(alt.Chart(dist_df).mark_bar().encode(
                    x=alt.X("log2_ratio:Q", title="log2( share of spam messages / share of ham messages )"),
                    y=alt.Y("term:N", sort="-x", title=None),
                    color=alt.Color("side:N", scale=CLASS_SCALE, title="More typical of"),
                    tooltip=["term", alt.Tooltip("spam_doc_count:Q", title="spam messages"),
                             alt.Tooltip("ham_doc_count:Q", title="ham messages"),
                             alt.Tooltip("log2_ratio:Q", format="+.2f")])
                    .properties(height=21 * len(dist_df) + 60), use_container_width=True)
                st.caption("+1 means the term occurs in twice the share of spam messages as of ham messages; -1 the "
                           "reverse. Placeholders such as `<phone>` and `<url>` count as terms. Associations in a 2011 "
                           "UK/Singapore corpus, not universal rules (e.g. `lt`/`gt` are HTML-escape artefacts of the "
                           "ham source).")

        # ---- 3. lengths ------------------------------------------------------ #
        st.markdown("#### 3. Message length")
        unit = st.radio("Length unit", ["characters", "words", "tokens"], horizontal=True, key="explore_unit",
                        format_func={"characters": "Characters (raw text, incl. spaces)",
                                     "words": "Words (separated by whitespace)",
                                     "tokens": "Model tokens (after normalisation)"}.get)
        lengths = explore_lengths(scope, stamp)
        ls = text_exploration.length_summary(lengths, unit)
        st.dataframe(ls.rename(columns={"class": "Class", "messages": "Messages", "mean": "Mean", "median": "Median",
                                        "std": "Std. dev.", "min": "Min", "max": "Max"})
                     .style.format({"Mean": "{:.1f}", "Median": "{:.1f}", "Std. dev.": "{:.1f}"}),
                     hide_index=True, use_container_width=True)
        hist = text_exploration.length_histogram(lengths, unit)
        cap = 300 if unit == "characters" else 60
        st.altair_chart(alt.Chart(hist).mark_bar(opacity=0.85).encode(
            x=alt.X("bin_start:O", title=f"Message length ({unit}); last bin = {cap}+", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("class:N", sort=["spam", "ham"]),
            y=alt.Y("pct_of_class:Q", title="% of the class's messages"),
            color=alt.Color("class:N", scale=CLASS_SCALE, title="Class"),
            tooltip=["class", alt.Tooltip("bin_label:N", title=unit), alt.Tooltip("pct_of_class:Q", format=".1f")])
            .properties(height=280, title="Length distribution, normalised within each class"),
            use_container_width=True)
        sp, hm = ls.set_index("class").loc["spam"], ls.set_index("class").loc["ham"]
        if sp["messages"] and hm["messages"]:
            st.caption(f"Spam messages are typically longer (median {sp['median']:.0f} vs {hm['median']:.0f} {unit}) and "
                       "much less variable: spam fills the SMS length limit with an offer and contact details, while "
                       "ham ranges from one-word replies to long personal messages.")

        # ---- 4. vocabulary --------------------------------------------------- #
        st.markdown("#### 4. Vocabulary")
        vs = explore_vocabulary(scope, stamp)
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Vocabulary (all)", f"{vs['vocabulary_total']:,}", help="Distinct tokens (types), not messages.")
        v2.metric("Shared by both classes", f"{vs['shared']:,}")
        v3.metric("Only in spam", f"{vs['only_spam']:,}")
        v4.metric("Only in ham", f"{vs['only_ham']:,}")
        vt = pd.DataFrame([{"Class": c, "Messages": vs["messages"][c], "Tokens": vs["tokens"][c],
                            "Vocabulary (types)": vs["vocabulary"][c], "Hapax (types seen once)": vs["hapax"][c],
                            "Type-token ratio": vs["type_token_ratio"][c],
                            "Tokens per message": vs["mean_tokens_per_message"][c]} for c in ("spam", "ham")])
        st.dataframe(vt.style.format({"Type-token ratio": "{:.3f}", "Tokens per message": "{:.1f}"}),
                     hide_index=True, use_container_width=True)
        overlap = pd.DataFrame({"part": ["Only in spam", "Shared", "Only in ham"],
                                "types": [vs["only_spam"], vs["shared"], vs["only_ham"]]})
        st.altair_chart(alt.Chart(overlap).mark_bar().encode(
            x=alt.X("types:Q", title="Number of distinct tokens"), y=alt.Y("part:N", sort=None, title=None),
            color=alt.Color("part:N", scale=alt.Scale(domain=["Only in spam", "Shared", "Only in ham"],
                                                      range=[SPAM_C, "#8f8d87", HAM_C]), legend=None),
            tooltip=["part", "types"]).properties(height=200, title="Vocabulary overlap between spam and ham"),
            use_container_width=True)
        sm = vs["size_matched"]
        size_note = (f" With the same number of messages ({sm['messages_each']:,} each, random ham sample, seed 42) "
                     f"spam uses {sm['spam_vocabulary']:,} distinct tokens vs {sm['ham_vocabulary']:,} for ham, "
                     f"but spam messages are longer ({sm['spam_tokens']:,} vs {sm['ham_tokens']:,} tokens)."
                     if sm else "")
        st.caption(f"Jaccard overlap of the two vocabularies: {vs['jaccard']:.3f}. Ham has the larger raw vocabulary "
                   "mainly because there are about 7 times more ham messages - vocabulary grows with the amount of "
                   f"text.{size_note} Type-token ratios also depend on text length and are only roughly comparable.")
        with st.expander("Method and scope of this analysis"):
            st.markdown(
                "- **Data:** the saved de-duplicated split (`data/processed/`); the selected scope is shown above. The "
                "dataset files are only read.\n"
                "- **Separation from modelling:** this tab counts tokens itself. It does not fit, refit or tune any "
                "model vectorizer and has no effect on training, cross-validation or the official test evaluation.\n"
                "- **Tokens:** `normalize_text` + the models' word token pattern, so the counts match the word "
                "features the models use (character n-grams are not shown here).\n"
                "- **Frequencies:** '% of messages' = document frequency within the class; 'per 1,000 tokens' = "
                "occurrence rate within the class. Raw counts are only shown in tooltips, because the classes "
                "differ in size.\n"
                "- **Distinctive terms:** log2((df_spam + 0.5)/(N_spam + 1)) - log2((df_ham + 0.5)/(N_ham + 1)), "
                "minimum 5 messages in the class.\n"
                "- **Results are cached** per scope and settings; the cache key includes the data files' "
                "modification times, so a regenerated split is never shown stale.")

# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
with tab_about:
    st.subheader("How the system works")
    st.markdown("""
0. **Dataset** - the UCI SMS Spam Collection (5,574 English messages; 5,159 after removing exact and
   case/whitespace duplicates), split once into 85 % training and a stratified 15 % hold-out test set.
1. **Preprocessing** - the message is lowercased; URLs, e-mail addresses, phone numbers and stand-alone
   numbers are replaced with the placeholders `<url>`, `<email>`, `<phone>` and `<num>`. Punctuation,
   currency symbols and unusual spellings such as *FR33* or *txt* are kept because they are spam signals.
2. **TF-IDF features** - four configurations were compared: word unigrams, word unigrams + bigrams,
   character n-grams inside word boundaries (`char_wb`), and word + character n-grams combined. Both
   deployed models use word (1,2) + character n-grams, so misspelled or obfuscated words still share
   sub-word patterns with known spam.
3. **Classifier** - Multinomial Naive Bayes (baseline) or Logistic Regression, each tuned with stratified
   5-fold cross-validation on the training set using the spam F1-score.
4. **Decision** - the message is labelled spam when the predicted spam probability is at least 0.5.
5. **Evaluation** - accuracy, spam precision / recall / F1 and confusion matrices on the unseen test set,
   an always-ham baseline, a controlled comparison with identical features, McNemar tests and paired
   cross-validation (see the *Model comparison* tab).

The same saved scikit-learn pipeline (preprocessing + TF-IDF + classifier) is used for training and for
this demo, so the predictions here are exactly those of the evaluated model.
""")
    st.subheader("Prediction explanations (Detect tab)")
    st.markdown("""
Both models are linear in the TF-IDF features on the log-odds scale, so each prediction splits exactly into
one term per feature of the message plus a constant:

- **Logistic Regression:** contribution = TF-IDF value × learned coefficient; constant = intercept.
- **Naive Bayes:** contribution = TF-IDF value × [log P(feature | spam) − log P(feature | ham)];
  constant = log prior ratio.

The terms add up to the model's own score (checked for every explanation), so the explanation always
matches the prediction. Words are highlighted by sharing each feature's contribution between its
occurrences (character n-grams belong to the word they come from). The contributions are learned
associations from 2011 data, not causes.
""")
    st.subheader("Text exploration tab")
    st.markdown("""
Descriptive statistics of the corpus (class balance, frequent and distinctive words and n-grams,
message length, vocabulary overlap). It uses the models' tokenisation but fits nothing, and by default
looks only at the training split.
""")
    st.subheader("Limitations")
    st.markdown("""
- Trained on ~5,000 English SMS messages collected around 2011, mostly from the UK and Singapore. Modern
  spam (delivery scams, crypto, phishing links in other formats) and other languages may be missed.
- The model only sees the text: it cannot check links, senders or phone numbers.
- Promotional but legitimate messages can be flagged as spam, and spam written like a personal chat can be
  missed (see the error analysis in the README).
- Probabilities from Naive Bayes in particular are often extreme (close to 0 or 1) and should not be read as
  calibrated certainties.
- **Modern phishing:** in a small hand-written probe (24 messages, not an evaluation set) both models
  handled the legitimate controls, but Logistic Regression missed most phishing messages without a phone
  number or a recognised link, and both missed a "Hi Mum, new number" scam. Bare short links such as
  `bit.ly/...` are not recognised as links by the preprocessing (only `https://bit.ly/...` is).
- Explanations show how the model weighs the message's features; they do not prove why a message is spam.
""")
    if results.get("near_dup"):
        _nd = results["near_dup"]
        _m = _nd["metrics_remove_all_near_duplicates"]["independently_optimised"]
        _drop = {m: 100 * (_m[m]["full_test_set"]["spam_f1"] - _m[m]["without_near_duplicates"]["spam_f1"])
                 for m in config.MODEL_NAMES}
        st.markdown(
            f"- **Near-copies in the test set:** {_nd['near_duplicates']['spam']} of the {_nd['test_spam']} test spam "
            "messages are template variants of training spam (same text, different number; similarity >= "
            f"{_nd['primary_threshold']:.2f}). Without them, test spam F1 drops by "
            + " and ".join(f"{d:.1f} points ({config.MODEL_DISPLAY[m]})" for m, d in _drop.items())
            + " - see the robustness check on the *Model performance* tab. The official scores are therefore "
              "optimistic for genuinely new spam.")
    st.subheader("Dataset and attribution")
    st.markdown("""
Almeida, T. and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository.
[https://doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84) - licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
""")
    if results["stats"]:
        s = results["stats"]
        st.caption(f"{s['split']['raw']['n']:,} messages in the original file ({s['split']['raw']['spam']} spam); "
                   f"{s['deduplication']['duplicates_removed_total']} duplicates removed before splitting -> "
                   f"{s['split']['deduplicated']['n']:,} unique messages "
                   f"({s['split']['train']['n']:,} training / {s['split']['test']['n']} test).")
    st.markdown("<p class='small-note'>Example messages in this app are written for demonstration and are not "
                "taken from the dataset.</p>", unsafe_allow_html=True)
