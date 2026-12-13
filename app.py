"""Shopper Intent Studio - Streamlit app for the E-Commerce Purchase Prediction & Behavior Mining project.

Everything shown here is computed from the REAL trained artefacts in ./models
(calibrated XGBoost pipeline + K-Means segmentation pipeline) and the real dataset in ./data.
"""
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import features as F  # same feature engineering as training (needed to unpickle the pipelines)
import analytics as A  # evidence tools shared by the bonus features
import assistant as AI  # bonus 1: Smart Data Mining Assistant
import whatif as W  # bonus 2: What-If analysis engine

ROOT = Path(__file__).parent
st.set_page_config(page_title="Shopper Intent Studio", page_icon="🛒", layout="wide")

ACCENT, BLUE = "#d6804a", "#4c78a8"

# ----------------------------------------------------------------------------------------------
# Loading (cached)
# ----------------------------------------------------------------------------------------------
def _retrain(meta):
    """Fallback: rebuild the models from the data with the saved best hyper-parameters.
    Used automatically when the pickled models cannot be loaded (e.g. different library versions)."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.cluster import KMeans
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from xgboost import XGBClassifier

    df = pd.read_csv(ROOT / "data" / "online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
    df["Revenue"] = df["Revenue"].astype(int)
    X, y = df[F.RAW_COLUMNS], df["Revenue"]
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    ints = {"n_estimators", "max_depth", "min_child_weight"}
    params = {k: (int(float(v)) if k in ints else float(v)) for k, v in meta["best_params"].items()}
    clf = XGBClassifier(eval_metric="logloss", n_jobs=1, random_state=42, **params)
    model = CalibratedClassifierCV(F.make_pipeline(clf), method="sigmoid", cv=5).fit(Xtr, ytr)

    seg = Pipeline([("features", FunctionTransformer(F.cluster_frame)), ("scale", StandardScaler()),
                    ("kmeans", KMeans(meta["segments"]["k"], n_init=20, random_state=42))]).fit(Xtr)
    # re-align the new cluster numbers with the saved segment names by matching their profiles
    lab = pd.Series(seg.predict(X), index=X.index)
    cols = {"conversion": ("Revenue", "mean"), "product_pages": ("ProductRelated", "median"), "product_seconds": ("ProductRelated_Duration", "median"),
            "bounce": ("BounceRates", "median"), "exit_rate": ("ExitRates", "median"), "page_values": ("PageValues", "mean")}
    new = X.assign(Revenue=y, lab=lab).groupby("lab").agg(**cols)
    old = pd.DataFrame(meta["segments"]["profile"]).set_index("segment")[list(cols)].sort_index()
    sd = old.std().replace(0, 1)
    cost = np.array([[(((new.loc[i] - old.loc[j]) / sd) ** 2).sum() for j in old.index] for i in new.index])
    r, c = linear_sum_assignment(cost)
    order = np.empty(len(old), dtype=int)
    for ni, oj in zip(new.index[r], old.index[c]):
        order[int(oj)] = int(ni)               # saved-segment index -> new cluster index
    km = seg.named_steps["kmeans"]
    km.cluster_centers_ = km.cluster_centers_[order]
    return model, seg


@st.cache_resource(show_spinner="Loading trained models...")
def load_artifacts():
    meta = json.load(open(ROOT / "models" / "meta.json"))
    try:
        model = joblib.load(ROOT / "models" / "purchase_model.joblib")
        seg = joblib.load(ROOT / "models" / "segment_model.joblib")
        model.predict_proba(pd.read_csv(ROOT / "models" / "test_set.csv").head(5)[F.RAW_COLUMNS].pipe(
            lambda d: d.assign(Weekend=d.Weekend.astype(bool))))                       # smoke test of the loaded model
        return model, seg, meta, False
    except Exception:  # noqa: BLE001 - version mismatch etc.: rebuild from the data
        model, seg = _retrain(meta)
        return model, seg, meta, True


@st.cache_data(show_spinner="Preparing data...")
def load_data():
    df = pd.read_csv(ROOT / "data" / "online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
    df["Revenue"] = df["Revenue"].astype(int)
    test = pd.read_csv(ROOT / "models" / "test_set.csv")
    return df, test


try:
    MODEL, SEG, META, RETRAINED = load_artifacts()
except Exception as e:  # noqa: BLE001
    st.error("Could not load or rebuild the models. Run `python -m pip install -r requirements.txt` in the same Python "
             "you use to start the app, and make sure the `models/` and `data/` folders are next to `app.py`.")
    st.exception(e)
    st.stop()

DATA, TEST = load_data()
THRESH = float(META["threshold"])
BASE_RATE = float(META["train_purchase_rate"])
SEG_NAMES = {int(k): v for k, v in META["segments"]["names"].items()}
SEG_DESC = {int(k): v for k, v in META["segments"]["descriptions"].items()}
SEG_ACTION = A.SEG_ACTION
ID_COLS = A.ID_COLS
normalise = A.normalise  # same input normalisation for every feature of the app


def validate(df: pd.DataFrame):
    """Return (errors, warnings) for a normalised frame."""
    errors, warns = [], []
    missing_cells = df[F.RAW_NUMERIC + ID_COLS].isna().sum()
    if missing_cells.sum():
        bad = ", ".join(f"{c} ({n})" for c, n in missing_cells[missing_cells > 0].items())
        errors.append(f"Missing or non-numeric values in: {bad}.")
    num = df[F.RAW_NUMERIC]
    if (num < 0).any().any():
        errors.append("Negative values are not allowed for counts, durations, rates and page values.")
    for c in ["BounceRates", "ExitRates", "SpecialDay"]:
        if ((df[c] < 0) | (df[c] > 1)).any():
            errors.append(f"`{c}` must be between 0 and 1.")
    bad_month = ~df["Month"].isin(F.MONTH_ORDER)
    if bad_month.any():
        errors.append(f"Unknown month value(s): {sorted(df.loc[bad_month, 'Month'].unique())[:5]} (use Jan, Feb, ..., June, ..., Dec).")
    bad_visitor = ~df["VisitorType"].isin(["Returning_Visitor", "New_Visitor", "Other"])
    if bad_visitor.any():
        errors.append("`VisitorType` must be Returning_Visitor, New_Visitor or Other.")
    for pages, dur in [("Administrative", "Administrative_Duration"), ("Informational", "Informational_Duration"), ("ProductRelated", "ProductRelated_Duration")]:
        if ((df[pages] == 0) & (df[dur] > 0)).any():
            warns.append(f"Some rows have `{dur}` > 0 but 0 `{pages}` pages (inconsistent).")
    if (df["ExitRates"] < df["BounceRates"]).mean() > 0.05:
        warns.append("More than 5% of rows have ExitRates < BounceRates, which is unusual in this dataset; please check the columns.")
    trained = set(META["categories"]["TrafficType"])
    unseen = set(df["TrafficType"].dropna().astype(str)) - trained
    if unseen:
        warns.append(f"TrafficType value(s) {sorted(unseen)[:5]} were not seen in training; they are handled as 'rare' categories.")
    return errors, warns


@st.cache_data(show_spinner=False)
def test_probabilities():
    return MODEL.predict_proba(normalise(TEST))[:, 1]


@st.cache_data(show_spinner=False)
def data_with_segments():
    d = DATA.copy()
    d["segment"] = [SEG_NAMES[i] for i in SEG.predict(normalise(d))]
    return d


@st.cache_data(show_spinner=False)
def pca_projection():
    d = data_with_segments().sample(5000, random_state=1)
    Z = SEG[:-1].transform(normalise(d))
    P = PCA(2, random_state=1).fit(Z)
    xy = P.transform(Z)
    return d.assign(PC1=xy[:, 0], PC2=xy[:, 1]), P.explained_variance_ratio_.sum()


# ----------------------------------------------------------------------------------------------
# Presets for the manual entry form
# ----------------------------------------------------------------------------------------------
BASE = A.BASE_SESSION  # shared with the assistant / what-if modules
PRESETS = A.PRESETS


def apply_preset():
    values = {**BASE, **PRESETS[st.session_state["preset"]]}
    for k, v in values.items():
        st.session_state[f"in_{k}"] = v


if "in_Administrative" not in st.session_state:
    for k, v in BASE.items():
        st.session_state[f"in_{k}"] = v


# ----------------------------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------------------------
st.title("🛒 Shopper Intent Studio")
st.caption("Predict the likelihood that an online-shopping session ends in a purchase, explore visitor segments and "
           "behaviour patterns. Powered by a calibrated XGBoost model and K-Means segmentation trained on the "
           "UCI *Online Shoppers Purchasing Intention* dataset.")

if RETRAINED:
    st.info("The saved model files were built with different library versions, so the app rebuilt the models from the "
            "data at start-up using the saved hyper-parameters (same method, same split). Results are practically identical.")

tabs = st.tabs(["🔮 Predict a session", "📂 Batch CSV scoring", "👥 Visitor segments", "📊 Behaviour patterns",
                "🧪 Model performance", "🤖 Ask the data (AI assistant)", "🔁 What-if simulator", "ℹ️ About & limits"])

# ==============================================================================================
# TAB 1 - single session prediction
# ==============================================================================================
with tabs[0]:
    st.subheader("Describe a browsing session")
    st.selectbox("Start from a preset (then edit any field)", list(PRESETS), key="preset", on_change=apply_preset)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Pages & time on site**")
        st.number_input("Administrative pages", 0, 500, key="in_Administrative", help="Account / cart style pages visited")
        st.number_input("Administrative seconds", 0.0, 50000.0, step=10.0, key="in_Administrative_Duration")
        st.number_input("Informational pages", 0, 500, key="in_Informational")
        st.number_input("Informational seconds", 0.0, 50000.0, step=10.0, key="in_Informational_Duration")
        st.number_input("Product pages", 0, 2000, key="in_ProductRelated")
        st.number_input("Product-page seconds", 0.0, 100000.0, step=30.0, key="in_ProductRelated_Duration")
    with c2:
        st.markdown("**Analytics signals**")
        st.slider("Bounce rate", 0.0, 0.2, step=0.001, format="%.3f", key="in_BounceRates", help="Average bounce rate of the visited pages (0-0.2 in the data)")
        st.slider("Exit rate", 0.0, 0.2, step=0.001, format="%.3f", key="in_ExitRates", help="Average exit rate of the visited pages (0-0.2 in the data)")
        st.number_input("Page value", 0.0, 500.0, step=1.0, key="in_PageValues",
                        help="Average Google-Analytics page value of the pages seen before the transaction. 0 when no value page was reached.")
        st.select_slider("Closeness to a special day", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], key="in_SpecialDay")
    with c3:
        st.markdown("**Visitor & context**")
        st.selectbox("Visitor type", ["Returning_Visitor", "New_Visitor", "Other"], key="in_VisitorType")
        st.selectbox("Month", META["months_in_data"], key="in_Month", help="January and April do not occur in the training data.")
        st.checkbox("Weekend", key="in_Weekend")
        st.selectbox("Traffic source id", sorted(META["categories"]["TrafficType"], key=int), key="in_TrafficType")
        st.selectbox("Operating system id", sorted(META["categories"]["OperatingSystems"], key=int), key="in_OperatingSystems")
        st.selectbox("Browser id", sorted(META["categories"]["Browser"], key=int), key="in_Browser")
        st.selectbox("Region id", sorted(META["categories"]["Region"], key=int), key="in_Region")

    row = pd.DataFrame([{k: st.session_state[f"in_{k}"] for k in F.RAW_COLUMNS}])
    row = normalise(row)
    errors, warns = validate(row)
    for w in warns:
        st.warning(w)
    if errors:
        for e in errors:
            st.error(e)

    def show_prediction(row):
      proba = float(MODEL.predict_proba(row)[0, 1])
      seg_id = int(SEG.predict(row)[0])
      seg_name = SEG_NAMES[seg_id]

      st.divider()
      g1, g2 = st.columns([1.1, 1.4])
      with g1:
          fig = go.Figure(go.Indicator(
              mode="gauge+number", value=proba * 100, number={"suffix": "%", "valueformat": ".1f"},
              title={"text": "Purchase probability"},
              gauge={"axis": {"range": [0, 100]}, "bar": {"color": ACCENT},
                     "steps": [{"range": [0, THRESH * 100], "color": "#eaeff5"}, {"range": [THRESH * 100, 100], "color": "#fbe7da"}],
                     "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.85, "value": THRESH * 100}}))
          fig.update_layout(height=290, margin=dict(l=20, r=20, t=60, b=10))
          st.plotly_chart(fig, width="stretch")
          verdict = "likely to purchase" if proba >= THRESH else "unlikely to purchase"
          st.markdown(f"### This session is **{verdict}**")
          st.write(f"Decision threshold: **{THRESH:.0%}** (chosen to maximise F1 on out-of-fold training data). "
                   f"The average session converts at **{BASE_RATE:.1%}**, so this session is **{proba / BASE_RATE:.1f}×** the baseline.")
          st.info(f"**Segment: {seg_name}.** {SEG_DESC[seg_id]}\n\n**Suggested action:** {SEG_ACTION.get(seg_name, '')}")
      with g2:
          st.markdown("#### Why this score? (what-if explanation)")
          st.caption("For each input we replace its value by a *typical* value (median of the dataset) and measure how the "
                     "probability changes. Positive bars pushed the score up; negative bars pushed it down.")
          typical = DATA[F.RAW_COLUMNS].copy()
          ref = {c: (typical[c].median() if c in F.RAW_NUMERIC else typical[c].mode()[0]) for c in F.RAW_COLUMNS}
          ref["Weekend"] = False
          ref["PageValues"] = 0.0
          ref["SpecialDay"] = 0.0
          variants = []
          for c in F.RAW_COLUMNS:
              v = row.copy()
              v[c] = ref[c]
              variants.append(v)
          batch = normalise(pd.concat(variants, ignore_index=True))
          p_ref = MODEL.predict_proba(batch)[:, 1]
          contrib = pd.DataFrame({"feature": F.RAW_COLUMNS, "effect": (proba - p_ref) * 100})
          contrib["value"] = [str(row.iloc[0][c]) for c in F.RAW_COLUMNS]
          contrib = contrib.reindex(contrib.effect.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
          fig2 = px.bar(contrib, x="effect", y="feature", orientation="h", hover_data=["value"],
                        color=contrib["effect"] > 0, color_discrete_map={True: ACCENT, False: BLUE})
          fig2.update_layout(height=380, showlegend=False, xaxis_title="Change in purchase probability (percentage points)", yaxis_title="", margin=dict(l=10, r=10, t=10, b=10))
          st.plotly_chart(fig2, width="stretch")
          top = contrib.iloc[::-1].head(3)
          for _, r in top.iterrows():
              direction = "raises" if r.effect > 0 else "lowers"
              st.write(f"• **{r.feature}** = `{r.value}` {direction} the probability by **{abs(r.effect):.1f} pp** compared with a typical value.")
      st.caption("⚠️ A probability is an estimate learned from past sessions, not a certainty. Page value is a very strong "
                 "signal that is only available late in a session (see *About & limits*).")

    if not errors:
        show_prediction(row)

# ==============================================================================================
# TAB 2 - batch scoring
# ==============================================================================================
with tabs[1]:
    st.subheader("Score many sessions from a CSV file")
    st.write("Upload a CSV with one row per session. Required columns: " + ", ".join(f"`{c}`" for c in F.RAW_COLUMNS) +
             ". An optional `Revenue` column (TRUE/FALSE) lets the app compute the model's accuracy on your file.")
    template = DATA[F.RAW_COLUMNS].head(5).to_csv(index=False).encode()
    cA, cB = st.columns([1, 1])
    cA.download_button("⬇️ Download a template (5 example rows)", template, "sessions_template.csv", "text/csv")
    use_sample = cB.button("▶️ Try it with 300 random held-out test sessions")

    up = st.file_uploader("Upload CSV", type=["csv"])
    raw_df = None
    if up is not None:
        try:
            raw_df = pd.read_csv(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file as CSV: {e}")
    elif use_sample:
        raw_df = TEST.sample(300, random_state=7).reset_index(drop=True)

    if raw_df is not None:
        miss = [c for c in F.RAW_COLUMNS if c not in raw_df.columns]
        if miss:
            st.error(f"Missing required column(s): {', '.join(miss)}")
        elif len(raw_df) == 0:
            st.error("The file has no rows.")
        elif len(raw_df) > 50000:
            st.error("Please upload at most 50,000 rows.")
        else:
            norm = normalise(raw_df)
            errs, wrn = validate(norm)
            for w in wrn:
                st.warning(w)
            if errs:
                for e in errs:
                    st.error(e)
            else:
                p = MODEL.predict_proba(norm)[:, 1]
                out = raw_df.copy()
                out["purchase_probability"] = p.round(4)
                out["predicted_purchase"] = (p >= THRESH).astype(int)
                out["segment"] = [SEG_NAMES[i] for i in SEG.predict(norm)]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Sessions scored", f"{len(out):,}")
                m2.metric("Flagged as likely buyers", f"{out.predicted_purchase.sum():,}", f"{out.predicted_purchase.mean():.1%} of sessions")
                m3.metric("Mean probability", f"{p.mean():.1%}")
                m4.metric("Expected purchases", f"{p.sum():.0f}")
                if "Revenue" in raw_df.columns:
                    yt = raw_df["Revenue"].astype(str).str.lower().isin(["true", "1"]).astype(int)
                    if yt.nunique() == 2:
                        st.success(f"Because your file contains `Revenue`: ROC-AUC = **{roc_auc_score(yt, p):.3f}**, PR-AUC = **{average_precision_score(yt, p):.3f}**, "
                                   f"precision = **{precision_score(yt, out.predicted_purchase, zero_division=0):.2f}**, recall = **{recall_score(yt, out.predicted_purchase):.2f}**.")
                c1, c2 = st.columns(2)
                with c1:
                    f = px.histogram(out, x="purchase_probability", nbins=40, color_discrete_sequence=[BLUE], title="Distribution of purchase probabilities")
                    f.add_vline(x=THRESH, line_dash="dash", annotation_text="threshold")
                    st.plotly_chart(f, width="stretch")
                with c2:
                    sc = out.groupby("segment").agg(sessions=("segment", "size"), mean_probability=("purchase_probability", "mean")).reset_index()
                    f = px.bar(sc, x="segment", y="sessions", color="mean_probability", color_continuous_scale="Oranges", title="Sessions per segment (colour = mean probability)")
                    st.plotly_chart(f, width="stretch")
                st.markdown("**Highest-probability sessions**")
                st.dataframe(out.sort_values("purchase_probability", ascending=False).head(50), width="stretch")
                st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode(), "scored_sessions.csv", "text/csv")

# ==============================================================================================
# TAB 3 - segments
# ==============================================================================================
with tabs[2]:
    st.subheader("Visitor segments (K-Means, k=5)")
    seg_meta = META["segments"]
    st.write(f"Segments were found with K-Means on six standardised behavioural features (silhouette {seg_meta['silhouette']:.2f}, "
             f"seed-stability ARI {seg_meta['seed_ari']:.2f}). Conversion was **not** used for clustering: it only describes the groups afterwards.")
    prof = pd.DataFrame(seg_meta["profile"])
    prof["Segment"] = prof["segment"].map(SEG_NAMES)
    show = prof[["Segment", "sessions", "share", "conversion", "product_pages", "product_seconds", "bounce", "exit_rate", "page_values", "pct_new_visitors"]].sort_values("conversion", ascending=False)
    show.columns = ["Segment", "Sessions", "Share of traffic", "Conversion", "Median product pages", "Median product seconds", "Median bounce", "Median exit", "Mean page value", "% new visitors"]
    st.dataframe(show.style.format({"Share of traffic": "{:.1%}", "Conversion": "{:.1%}", "% new visitors": "{:.1%}", "Mean page value": "{:.1f}", "Median bounce": "{:.3f}", "Median exit": "{:.3f}", "Median product seconds": "{:.0f}", "Median product pages": "{:.0f}"}), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        pdf, var = pca_projection()
        f = px.scatter(pdf, x="PC1", y="PC2", color="segment", opacity=0.6, title=f"Segments in PCA space ({var:.0%} of variance)", hover_data=["ProductRelated", "PageValues", "Revenue"])
        st.plotly_chart(f, width="stretch")
    with c2:
        f = px.bar(show, x="Segment", y="Conversion", color="Share of traffic", color_continuous_scale="Blues", title="Conversion rate per segment", text=show["Conversion"].map("{:.1%}".format))
        f.add_hline(y=BASE_RATE, line_dash="dash", annotation_text="average")
        f.update_yaxes(tickformat=".0%")
        st.plotly_chart(f, width="stretch")

    dseg = data_with_segments()
    metric = st.selectbox("Compare segments on…", ["ProductRelated", "ProductRelated_Duration", "PageValues", "ExitRates", "BounceRates", "Administrative", "TotalDuration"], index=0)
    dplot = F.engineer(dseg).assign(segment=dseg["segment"].values)
    f = px.box(dplot, x="segment", y=metric, points=False, color="segment")
    f.update_layout(showlegend=False, title=f"{metric} by segment")
    st.plotly_chart(f, width="stretch")
    pick = st.selectbox("What should we do with a segment?", list(SEG_NAMES.values()))
    st.info(f"**{pick}** — {SEG_DESC[[k for k, v in SEG_NAMES.items() if v == pick][0]]}\n\n**Action:** {SEG_ACTION.get(pick, '')}")

# ==============================================================================================
# TAB 4 - behaviour patterns
# ==============================================================================================
with tabs[3]:
    st.subheader("Explore conversion patterns in the data")
    dseg = data_with_segments()
    dim = st.selectbox("Group sessions by", ["Month", "VisitorType", "TrafficType", "Weekend", "SpecialDay", "Region", "Browser", "OperatingSystems", "segment"])
    min_n = st.slider("Hide groups with fewer sessions than", 0, 500, 100, step=25)
    g = dseg.groupby(dim).Revenue.agg(conversion="mean", sessions="size").reset_index()
    g = g[g.sessions >= min_n]
    g[dim] = g[dim].astype(str)
    if dim == "Month":
        g["o"] = g[dim].map({m: i for i, m in enumerate(F.MONTH_ORDER)})
        g = g.sort_values("o")
    else:
        g = g.sort_values("conversion", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=g[dim], y=g.sessions, name="Sessions", marker_color="#c9d6ea", yaxis="y2", opacity=0.8)
    fig.add_scatter(x=g[dim], y=g.conversion, name="Conversion rate", mode="lines+markers", line=dict(color=ACCENT, width=3))
    fig.update_layout(yaxis=dict(title="Conversion rate", tickformat=".0%"), yaxis2=dict(title="Sessions", overlaying="y", side="right"),
                      title=f"Sessions and conversion by {dim}", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    if len(g):
        best = g.loc[g.conversion.idxmax()]
        st.write(f"Best-converting group: **{best[dim]}** ({best.conversion:.1%}, {int(best.sessions):,} sessions). Overall conversion is {DATA.Revenue.mean():.1%}.")

    c1, c2 = st.columns(2)
    with c1:
        feat = st.selectbox("Distribution of…", ["ProductRelated", "ProductRelated_Duration", "PageValues", "ExitRates", "BounceRates", "Administrative", "Administrative_Duration"])
        dd = DATA.assign(Outcome=DATA.Revenue.map({0: "No purchase", 1: "Purchase"}))
        f = px.histogram(dd, x=np.log1p(dd[feat]), color="Outcome", barmode="overlay", histnorm="probability density", nbins=50, opacity=0.65,
                         color_discrete_map={"No purchase": BLUE, "Purchase": ACCENT}, labels={"x": f"log(1 + {feat})"}, title=f"{feat} by outcome (log scale)")
        st.plotly_chart(f, width="stretch")
    with c2:
        cm = DATA[F.RAW_NUMERIC + ["Revenue"]].corr()
        f = px.imshow(cm, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation matrix", aspect="auto")
        st.plotly_chart(f, width="stretch")
    st.markdown("**Pages vs. time on product pages**")
    smp = dd.sample(3000, random_state=2)
    f = px.scatter(smp, x=np.log1p(smp.ProductRelated), y=np.log1p(smp.ProductRelated_Duration), color="Outcome", opacity=0.55,
                   color_discrete_map={"No purchase": BLUE, "Purchase": ACCENT}, labels={"x": "log(1 + product pages)", "y": "log(1 + seconds on product pages)"})
    st.plotly_chart(f, width="stretch")

# ==============================================================================================
# TAB 5 - model performance
# ==============================================================================================
with tabs[4]:
    st.subheader("Model performance on the held-out test set")
    y_test = TEST["Revenue"].astype(int).values
    p_test = test_probabilities()
    st.caption(f"{len(TEST):,} sessions never used for training, tuning, calibration or threshold selection. Model: calibrated {META['model_name']}.")
    thr = st.slider("Decision threshold", 0.05, 0.9, THRESH, 0.01, help=f"The deployed model uses {THRESH:.2f}.")
    pred = (p_test >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    m = st.columns(6)
    m[0].metric("ROC-AUC", f"{roc_auc_score(y_test, p_test):.3f}")
    m[1].metric("PR-AUC", f"{average_precision_score(y_test, p_test):.3f}")
    m[2].metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.3f}")
    m[3].metric("Recall", f"{recall_score(y_test, pred):.3f}")
    m[4].metric("F1", f"{f1_score(y_test, pred):.3f}")
    m[5].metric("False-alarm rate", f"{fp / (fp + tn):.3f}")
    c1, c2, c3 = st.columns(3)
    with c1:
        f = px.imshow(np.array([[tn, fp], [fn, tp]]), text_auto=True, x=["No purchase", "Purchase"], y=["No purchase", "Purchase"],
                      color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"), title="Confusion matrix")
        f.update_coloraxes(showscale=False)
        st.plotly_chart(f, width="stretch")
    with c2:
        fpr, tpr, _ = roc_curve(y_test, p_test)
        f = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC", line=dict(color=ACCENT, width=3)))
        f.add_scatter(x=[fp / (fp + tn)], y=[tp / (tp + fn)], mode="markers", marker=dict(size=12, color="black"), name="threshold")
        f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False)
        f.update_layout(title="ROC curve", xaxis_title="False-positive rate", yaxis_title="True-positive rate")
        st.plotly_chart(f, width="stretch")
    with c3:
        pr, rc, _ = precision_recall_curve(y_test, p_test)
        f = go.Figure(go.Scatter(x=rc, y=pr, mode="lines", name="PR", line=dict(color=BLUE, width=3)))
        f.add_scatter(x=[tp / (tp + fn)], y=[tp / max(tp + fp, 1)], mode="markers", marker=dict(size=12, color="black"), name="threshold")
        f.add_hline(y=y_test.mean(), line_dash="dash", line_color="grey")
        f.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(f, width="stretch")

    st.markdown("**All tuned models (test set; thresholds tuned on training out-of-fold predictions)**")
    allm = pd.DataFrame(META["all_models_test"])[["model", "ROC-AUC", "PR-AUC", "precision", "recall", "F1", "false-alarm rate", "cv_pr_auc (tuned)"]]
    st.dataframe(allm.style.format({c: "{:.3f}" for c in allm.columns if c != "model"}, na_rep="–"), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        imp = pd.DataFrame(META["permutation_importance"]).sort_values("mean")
        f = px.bar(imp, x="mean", y="feature", orientation="h", error_x="std", color_discrete_sequence=[BLUE], title="Permutation importance (drop in PR-AUC)")
        st.plotly_chart(f, width="stretch")
    with c2:
        fs = pd.DataFrame(META["feature_sets"])[["variant", "n_features", "CV PR-AUC", "test PR-AUC"]]
        f = px.bar(fs.melt(id_vars=["variant", "n_features"], var_name="metric", value_name="PR-AUC"), x="PR-AUC", y="variant", color="metric", barmode="group", orientation="h",
                   title="Feature-set / ablation comparison", range_x=[0.3, 0.8])
        f.update_layout(yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(f, width="stretch")

# ==============================================================================================
# TAB 6 - about
# ==============================================================================================
# ==============================================================================================
# BONUS - shared context for the assistant and the what-if simulator (same loaded models and data)
# ==============================================================================================
@st.cache_resource(show_spinner=False)
def bonus_context():
    return A.Context(MODEL, SEG, META, DATA, TEST)


CTX = bonus_context()


def _secret(name):
    try:
        return st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file locally
        return None


for _k in ["GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_API_VERSION"]:
    if _secret(_k) and not os.environ.get(_k):
        os.environ[_k] = str(_secret(_k))

# ==============================================================================================
# TAB 6 - BONUS 1: Smart Data Mining Assistant
# ==============================================================================================
with tabs[5]:
    st.subheader("🤖 Ask the data — Smart Data Mining Assistant")
    st.write("Ask a question in plain English or Arabic about the dataset, the conversion patterns, the visitor segments, "
             "the model's accuracy or a what-if prediction. The assistant **does not answer from memory**: it calls analysis "
             "tools that compute the answer from the real data and the trained models, and shows that evidence under every answer.")
    with st.expander("⚙️ Assistant engine"):
        user_key = st.text_input("Gemini API key (optional, used only in this browser session)", type="password",
                                 help="Get one free at Google AI Studio. The deployed app can also read GEMINI_API_KEY from Streamlit secrets.")
        use_llm = st.toggle("Use Gemini when a key is available", value=True)
        st.caption(f"Model: `{os.environ.get('GEMINI_MODEL') or AI.DEFAULT_GEMINI_MODEL}`. Without a key the built-in engine answers "
                   "(keyword intent matching over the same analysis tools).")
    key = user_key or AI.gemini_key()
    engine = f"Gemini (`{os.environ.get('GEMINI_MODEL') or AI.DEFAULT_GEMINI_MODEL}`) + project tools" if (key and use_llm) else "built-in engine + project tools (no API key set)"
    st.caption(f"Answering with: **{engine}**")

    if "chat" not in st.session_state:
        st.session_state.chat = []
    st.markdown("**Try a question:**")
    ex_cols = st.columns(3)
    clicked = None
    for i, q in enumerate(AI.EXAMPLE_QUESTIONS):
        if ex_cols[i % 3].button(q, key=f"ex_{i}", width="stretch"):
            clicked = q

    chat_box = st.container()
    typed = st.chat_input("Ask about the data, segments, model or a what-if…")
    question = typed or clicked
    if question:
        history = [{"role": m["role"], "text": m["text"]} for m in st.session_state.chat]
        with st.spinner("Computing the answer from the project data…"):
            ans = AI.ask(CTX, question, history=history, api_key=key, use_llm=use_llm)
        st.session_state.chat.append({"role": "user", "text": question})
        st.session_state.chat.append({"role": "assistant", "text": ans.text, "evidence": ans.evidence,
                                      "engine": ans.engine, "note": ans.note})
    with chat_box:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["text"])
                if m["role"] == "assistant":
                    if m.get("note"):
                        st.caption("ℹ️ " + m["note"])
                    if m.get("evidence"):
                        with st.expander(f"🔎 Evidence: {len(m['evidence'])} tool call(s) — {m['engine']}"):
                            for ev in m["evidence"]:
                                st.markdown(f"`{ev['tool']}({json.dumps(ev['args'])})`")
                                st.json(ev["result"], expanded=False)
    if st.session_state.chat and st.button("🧹 Clear conversation"):
        st.session_state.chat = []
        st.rerun()

    st.divider()
    st.markdown("#### ✅ Verify the assistant against the project results")
    st.caption("Runs the demo questions and compares each number in the answer with an independent computation "
               "(a direct pandas / scikit-learn calculation or the value saved by the notebook).")
    if st.button("Run verification checks"):
        with st.spinner("Checking…"):
            checks = AI.verification_checks(CTX)
        ok = sum(c["match"] for c in checks)
        (st.success if ok == len(checks) else st.error)(f"{ok} of {len(checks)} checks match.")
        st.dataframe(pd.DataFrame(checks).drop(columns=["answer"]).astype({"assistant says": str, "independent computation": str})
                     .assign(match=lambda d: d["match"].map({True: "✅", False: "❌"})),
                     width="stretch", hide_index=True)

# ==============================================================================================
# TAB 7 - BONUS 2: What-if simulator
# ==============================================================================================
FEAT_RANGES = {  # slider ranges: 0 .. ~99th percentile of the data (rates up to their max 0.2)
    "PageValues": (0.0, 100.0, 0.5), "ExitRates": (0.0, 0.2, 0.001), "BounceRates": (0.0, 0.2, 0.001),
    "ProductRelated": (0, 250, 1), "ProductRelated_Duration": (0.0, 9000.0, 30.0), "Administrative": (0, 15, 1),
    "Administrative_Duration": (0.0, 900.0, 10.0), "Informational": (0, 8, 1), "Informational_Duration": (0.0, 750.0, 10.0),
    "SpecialDay": (0.0, 1.0, 0.2),
}

with tabs[6]:
    st.subheader("🔁 What-if simulator")
    st.write("Change inputs or settings and the app **re-runs the real model** (calibrated XGBoost + K-Means) to compare the "
             "original and the modified result.")
    st.warning("What-if results show how the **model's prediction** responds. The model learned associations from past "
               "sessions, so a predicted change is **not proof** that changing the feature would cause more purchases.", icon="⚠️")
    wt = st.tabs(["1 · One session", "2 · All test sessions", "3 · Decision threshold", "📌 Demonstrated scenarios"])

    # ---------- 1. single session ----------
    with wt[0]:
        src = st.radio("Start from", ["A preset", "A real held-out test session"], horizontal=True, key="wi_src")
        if src == "A preset":
            pname = st.selectbox("Preset", list(PRESETS), key="wi_preset")
            original = A.preset_session(pname)
        else:
            idx = st.number_input(f"Test-session row (0–{len(TEST) - 1})", 0, len(TEST) - 1, 11, key="wi_idx")
            r0 = TEST.iloc[int(idx)]
            original = {c: (r0[c].item() if hasattr(r0[c], "item") else r0[c]) for c in F.RAW_COLUMNS}
            original["Weekend"] = str(original["Weekend"]).lower() in {"true", "1"}
            st.caption(f"Actual outcome of this session: **{'purchase' if int(r0['Revenue']) else 'no purchase'}**")
        sig = json.dumps(original, default=str)
        if st.session_state.get("wi_sig") != sig:      # new starting point -> reset the sliders to it
            st.session_state["wi_sig"] = sig
            for c, (lo, hi, _) in FEAT_RANGES.items():
                v = float(original[c]) if isinstance(lo, float) else int(original[c])
                st.session_state[f"wi_{c}"] = min(max(v, lo), hi) if c != "SpecialDay" else round(float(original[c]) * 5) / 5
            for c in ["Month", "VisitorType", "Weekend", "TrafficType"]:
                st.session_state[f"wi_{c}"] = original[c] if c != "TrafficType" else str(int(original[c]))

        st.markdown("**Modify the session** (sliders start at the original values)")
        c1, c2, c3 = st.columns(3)
        with c1:
            for c in ["PageValues", "ExitRates", "BounceRates", "SpecialDay"]:
                lo, hi, step = FEAT_RANGES[c]
                if c == "SpecialDay":
                    st.select_slider(c, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], key=f"wi_{c}")
                else:
                    st.slider(c, lo, hi, step=step, key=f"wi_{c}", format="%.3f" if hi <= 0.2 else "%.1f")
        with c2:
            for c in ["ProductRelated", "ProductRelated_Duration", "Administrative", "Administrative_Duration"]:
                lo, hi, step = FEAT_RANGES[c]
                st.slider(c, lo, hi, step=step, key=f"wi_{c}")
        with c3:
            st.selectbox("Month", META["months_in_data"], key="wi_Month")
            st.selectbox("VisitorType", ["Returning_Visitor", "New_Visitor", "Other"], key="wi_VisitorType")
            st.selectbox("TrafficType", sorted(META["categories"]["TrafficType"], key=int), key="wi_TrafficType")
            st.checkbox("Weekend", key="wi_Weekend")
        modified = dict(original)
        for c in list(FEAT_RANGES) + ["Month", "VisitorType", "Weekend", "TrafficType"]:
            modified[c] = st.session_state[f"wi_{c}"]
        modified["TrafficType"] = int(modified["TrafficType"])
        changed = {c: (original[c], modified[c]) for c in F.RAW_COLUMNS
                   if str(original[c]) != str(modified[c]) and not (c in F.RAW_NUMERIC and abs(float(original[c]) - float(modified[c])) < 1e-9)}

        errs, _ = validate(normalise(pd.DataFrame([modified])))
        if errs:
            for e in errs:
                st.error(e)
        else:
            (p0, p1), (s0, s1) = CTX.predict(pd.DataFrame([original, modified]))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original probability", f"{p0:.1%}")
            m2.metric("Modified probability", f"{p1:.1%}", f"{(p1 - p0) * 100:+.1f} pp")
            m3.metric("Verdict", "likely buyer" if p1 >= THRESH else "unlikely", None if (p0 >= THRESH) == (p1 >= THRESH) else
                      ("flipped to buyer" if p1 >= THRESH else "flipped to non-buyer"))
            m4.metric("Segment", s1, None if s0 == s1 else f"was {s0}", delta_color="off")
            g1, g2 = st.columns([1, 1.4])
            with g1:
                f = go.Figure(go.Bar(x=["Original", "Modified"], y=[p0, p1], marker_color=[BLUE, ACCENT],
                                     text=[f"{p0:.1%}", f"{p1:.1%}"], textposition="outside"))
                f.add_hline(y=THRESH, line_dash="dash", annotation_text=f"threshold {THRESH:.2f}")
                f.update_layout(title="Purchase probability", yaxis=dict(range=[0, 1.05], tickformat=".0%"), height=360)
                st.plotly_chart(f, width="stretch")
            with g2:
                sweep = st.selectbox("Sensitivity: sweep one feature for the modified session", list(FEAT_RANGES), key="wi_sweep")
                lo, hi, _ = FEAT_RANGES[sweep]
                grid = np.linspace(lo, hi, 41) if isinstance(lo, float) else np.unique(np.linspace(lo, hi, 41).round()).astype(int)
                curve = W.sensitivity_curve(CTX, modified, sweep, grid)
                f = px.line(curve, x=sweep, y="purchase_probability", markers=False, title=f"Model probability vs {sweep} (other inputs fixed)")
                f.add_scatter(x=[original[sweep]], y=[p0], mode="markers", marker=dict(size=12, color=BLUE), name="original")
                f.add_scatter(x=[modified[sweep]], y=[p1], mode="markers", marker=dict(size=12, color=ACCENT, symbol="diamond"), name="modified")
                f.add_hline(y=THRESH, line_dash="dash")
                f.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"), height=360, legend=dict(orientation="h"))
                st.plotly_chart(f, width="stretch")
            if changed:
                st.markdown("**What changed:** " + "; ".join(f"`{c}` {a} → {b}" for c, (a, b) in changed.items()))
                st.write(f"The model's probability moved by **{(p1 - p0) * 100:+.1f} percentage points**"
                         + (f" and the session moved from **{s0}** to **{s1}**." if s0 != s1 else f"; the segment stays **{s1}**."))
            else:
                st.info("Move a slider to create a modified version of the session.")

    # ---------- 2. population ----------
    with wt[1]:
        st.write(f"Apply a change to **all {len(TEST):,} held-out test sessions** and compare the model's results before and after.")
        n_changes = st.radio("Number of changes", [1, 2], horizontal=True, key="wp_n")
        changes = []
        for i in range(n_changes):
            a, b, c = st.columns([1.2, 1, 1.4])
            feat = a.selectbox(f"Feature #{i + 1}", ["ExitRates", "BounceRates", "PageValues", "ProductRelated", "Administrative",
                                                    "Month", "VisitorType", "Weekend", "SpecialDay"], key=f"wp_f{i}")
            if feat in ["Month", "VisitorType", "Weekend"]:
                op = b.selectbox("Operation", ["set"], key=f"wp_op{i}")
                opts = {"Month": META["months_in_data"], "VisitorType": ["Returning_Visitor", "New_Visitor", "Other"], "Weekend": [True, False]}[feat]
                val = c.selectbox("Value", opts, index=opts.index("Nov") if feat == "Month" else 0, key=f"wp_v{i}")
            else:
                op = b.selectbox("Operation", ["scale", "add", "set"], key=f"wp_op{i}",
                                 help="scale = multiply by a factor, add = add a number, set = same value for everyone")
                if op == "scale":
                    val = c.slider("Factor (×)", 0.0, 3.0, 0.7, 0.05, key=f"wp_v{i}")
                elif op == "add":
                    val = c.number_input("Add", -100.0, 100.0, 5.0, key=f"wp_v{i}")
                else:
                    val = c.number_input("Set to", 0.0, 1000.0, 0.0, key=f"wp_v{i}")
            changes.append({"feature": feat, "op": op, "value": val})
        keep = st.checkbox("When page counts change, keep each session's time per page (scale the duration too)", True, key="wp_keep")
        res = W.population_scenario(CTX, changes, keep_time_per_page=keep)
        sm = W.summary_dict(res)
        m = st.columns(4)
        m[0].metric("Predicted buyers", f"{sm['predicted_buyers_after']:,}", f"{sm['predicted_buyers_change']:+,} vs {sm['predicted_buyers_before']:,}")
        m[1].metric("Expected purchases (Σ probability)", f"{sm['expected_purchases_after']:.0f}",
                    f"{sm['expected_purchases_after'] - sm['expected_purchases_before']:+.1f}")
        m[2].metric("Mean probability", f"{sm['mean_probability_after']:.1%}", f"{(sm['mean_probability_after'] - sm['mean_probability_before']) * 100:+.1f} pp")
        m[3].metric("Sessions that changed segment", f"{sm['sessions_that_changed_segment']:,}")
        c1, c2 = st.columns(2)
        with c1:
            hp = pd.DataFrame({"probability": np.r_[res.p_base, res.p_new], "version": ["Original"] * len(res.p_base) + ["Modified"] * len(res.p_new)})
            f = px.histogram(hp, x="probability", color="version", barmode="overlay", nbins=40, opacity=0.6,
                             color_discrete_map={"Original": BLUE, "Modified": ACCENT}, title="Distribution of purchase probabilities")
            f.add_vline(x=THRESH, line_dash="dash", annotation_text="threshold")
            st.plotly_chart(f, width="stretch")
        with c2:
            ss = pd.DataFrame(sm["segment_sizes"]).T.reset_index(names="segment").melt(id_vars="segment", var_name="version", value_name="sessions")
            ss["version"] = ss["version"].map({"before": "Original", "after": "Modified"})
            f = px.bar(ss, x="segment", y="sessions", color="version", barmode="group", color_discrete_map={"Original": BLUE, "Modified": ACCENT},
                       title="Sessions per segment")
            st.plotly_chart(f, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            tr = W.segment_transitions(res)
            f = px.imshow(tr, text_auto=True, color_continuous_scale="Blues", title="Segment migration (rows = original, columns = modified)", aspect="auto")
            f.update_coloraxes(showscale=False)
            st.plotly_chart(f, width="stretch")
        with c2:
            by = (pd.DataFrame({"segment": res.seg_base, "Original": res.p_base, "Modified": res.p_new})
                  .groupby("segment")[["Original", "Modified"]].mean().reset_index().melt(id_vars="segment", var_name="version", value_name="mean probability"))
            f = px.bar(by, x="segment", y="mean probability", color="version", barmode="group", title="Mean probability by original segment",
                       color_discrete_map={"Original": BLUE, "Modified": ACCENT})
            f.update_yaxes(tickformat=".0%")
            st.plotly_chart(f, width="stretch")

    # ---------- 3. threshold ----------
    with wt[2]:
        st.write("A **settings** what-if: the model's probabilities stay the same, only the decision threshold that turns a "
                 "probability into “likely buyer” changes. Evaluated on the held-out test set.")
        c1, c2 = st.columns(2)
        t0 = c1.slider("Original threshold", 0.05, 0.9, THRESH, 0.01, key="wt_t0")
        t1 = c2.slider("Modified threshold", 0.05, 0.9, 0.5, 0.01, key="wt_t1")
        tt = W.threshold_tradeoff(CTX, [t0, t1]).assign(version=["Original", "Modified"])
        show = tt[["version", "threshold", "precision", "recall", "F1", "false_alarm_rate", "flagged_sessions", "TP", "FP", "FN"]]
        st.dataframe(show.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "F1": "{:.3f}", "false_alarm_rate": "{:.3f}"}), hide_index=True, width="stretch")
        curve = W.threshold_tradeoff(CTX, np.round(np.arange(0.05, 0.91, 0.01), 2))
        f = px.line(curve.melt(id_vars="threshold", value_vars=["precision", "recall", "F1"], var_name="metric"), x="threshold", y="value",
                    color="metric", title="Precision / recall / F1 vs threshold (test set)")
        f.add_vline(x=t0, line_dash="dash", line_color=BLUE, annotation_text="original")
        f.add_vline(x=t1, line_dash="dot", line_color=ACCENT, annotation_text="modified")
        st.plotly_chart(f, width="stretch")
        o, n = tt.iloc[0], tt.iloc[1]
        st.write(f"Moving the threshold from **{t0:.2f}** to **{t1:.2f}** changes precision {o.precision:.3f} → **{n.precision:.3f}**, "
                 f"recall {o.recall:.3f} → **{n.recall:.3f}** and the number of flagged sessions {o.flagged_sessions} → **{n.flagged_sessions}** "
                 f"(missed buyers {o.FN} → {n.FN}, false alarms {o.FP} → {n.FP}).")

    # ---------- demonstrated scenarios ----------
    with wt[3]:
        st.write("Four ready-made scenarios, recomputed live with the real model. The interpretation explains the observed change.")
        a = A.what_if_session(CTX, **{k: v for k, v in W.DEMO_SCENARIOS["A. Session reaches a value page (PageValues 0 -> 25)"].items() if k != "kind"})
        b = W.summary_dict(W.population_scenario(CTX, W.DEMO_SCENARIOS["B. Every test session's exit rate falls by 30%"]["changes"]))
        c = W.summary_dict(W.population_scenario(CTX, W.DEMO_SCENARIOS["C. Same sessions happen in November instead of their real month"]["changes"]))
        d = W.threshold_tradeoff(CTX, [THRESH, 0.5])
        st.markdown(f"""
**A. A typical session reaches a value page (PageValues 0 → 25).** Probability {a['before']['purchase_probability']:.1%} → **{a['after']['purchase_probability']:.1%}**,
segment {a['before']['segment']} → **{a['after']['segment']}**. *Why:* PageValues is by far the most important feature (permutation importance 0.546);
a positive page value means the visitor reached pages that usually precede a transaction, so the model treats it as a strong buying signal.

**B. Every test session's exit rate falls by 30 %.** Predicted buyers {b['predicted_buyers_before']} → **{b['predicted_buyers_after']}**
({b['predicted_buyers_change']:+d}); expected purchases {b['expected_purchases_before']:.0f} → **{b['expected_purchases_after']:.0f}**; {b['sessions_that_changed_segment']} sessions changed segment.
*Why:* ExitRates is the third most important feature and buyers have lower exit rates, so the model raises most probabilities a little.
The effect is small compared with PageValues: reducing exits alone barely changes the outcome in the model's view.

**C. The same sessions happen in November.** Predicted buyers {c['predicted_buyers_before']} → **{c['predicted_buyers_after']}** ({c['predicted_buyers_change']:+d});
expected purchases {c['expected_purchases_before']:.0f} → **{c['expected_purchases_after']:.0f}**. Segments do not change ({c['sessions_that_changed_segment']} moved) because
the month is not a clustering feature. *Why:* November has the highest conversion in the data (25.5 % vs 15.6 % overall) and Month is the second most important feature.
This is seasonality the model learned from one year of one shop, not a promise that moving a campaign to November causes sales.

**D. Decision threshold 0.26 → 0.50 (settings).** Precision {d.precision[0]:.3f} → **{d.precision[1]:.3f}**, recall {d.recall[0]:.3f} → **{d.recall[1]:.3f}**,
flagged sessions {d.flagged_sessions[0]} → **{d.flagged_sessions[1]}**. *Why:* a stricter threshold flags fewer sessions; the flagged ones are more often real buyers
(fewer false alarms) but more buyers are missed. Use a low threshold for cheap actions (a reminder e-mail) and a high one for costly ones (a discount).

_Model predictions do not establish causation: they show what the model associates with buying in past data._
""")


with tabs[7]:
    st.subheader("About this application")
    st.markdown(f"""
**Data.** UCI *Online Shoppers Purchasing Intention* (12,330 sessions, 17 features, target `Revenue`). After removing 125 exact duplicates
(all non-purchases) 12,205 sessions remain; {META['n_train']:,} were used for training and {META['n_test']:,} for the final test.

**Model.** Preprocessing (feature engineering → scaling → one-hot encoding) and the classifier are **one scikit-learn pipeline**, so the
app applies exactly the same transformations as in training. The classifier is **{META['model_name']}** (tuned by randomised search on PR-AUC),
probability-calibrated, with a decision threshold of **{THRESH:.2f}** chosen from out-of-fold predictions.

**Segments.** K-Means (k=5) on six standardised behavioural features.

#### Limitations you should know
* `PageValues` is the dominant feature but is only known late in a session. Without it the same model reaches a PR-AUC of only ≈0.38 (vs ≈0.76).
* One shop, one year (no January/April), 12k sessions: results may not transfer to other sites or periods and the model can drift.
* Probabilities are estimates, **not** guarantees; use them to prioritise actions (offers, remarketing), not to make irreversible decisions about a person.
* The "why this score" panel is a what-if analysis (replace each input by a typical value), not a causal explanation.

Software versions used for training: {', '.join(f'{k} {v}' for k, v in META['versions'].items())}.
""")
