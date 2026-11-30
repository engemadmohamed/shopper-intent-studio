"""Shopper Intent Studio - Streamlit app for the E-Commerce Purchase Prediction & Behavior Mining project.

Everything shown here is computed from the REAL trained artefacts in ./models
(calibrated XGBoost pipeline + K-Means segmentation pipeline) and the real dataset in ./data.
"""
import io
import json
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
SEG_ACTION = {
    "High-Intent Buyers": "Remove friction: show a simple checkout, free-shipping threshold or live-chat help. These visitors are close to buying.",
    "Engaged Browsers": "They research a lot but see little value: use comparison tools, reviews, 'save for later' and reminder e-mails.",
    "New-Visitor Explorers": "First-visit incentives (welcome discount, best-sellers) and clear navigation to product pages.",
    "Light Window-Shoppers": "Low engagement: retarget with category recommendations and social proof.",
    "Bouncers": "Check landing-page speed/relevance and the traffic source; these sessions leave immediately.",
}
ID_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Make user input look exactly like the training data (types, id columns as int, Weekend as bool)."""
    d = df[F.RAW_COLUMNS].copy()
    for c in F.RAW_NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ID_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce").round().astype("Int64")
    d["Weekend"] = d["Weekend"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t", "y"])
    d["Month"] = d["Month"].astype(str).str.strip()
    d["VisitorType"] = d["VisitorType"].astype(str).str.strip()
    return d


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
BASE = dict(Administrative=1, Administrative_Duration=40.0, Informational=0, Informational_Duration=0.0,
            ProductRelated=18, ProductRelated_Duration=600.0, BounceRates=0.005, ExitRates=0.025, PageValues=0.0,
            SpecialDay=0.0, Month="May", OperatingSystems=2, Browser=2, Region=1, TrafficType=2,
            VisitorType="Returning_Visitor", Weekend=False)
PRESETS = {
    "Typical browsing session": {},
    "High-intent shopper": dict(Administrative=4, Administrative_Duration=120.0, Informational=1, Informational_Duration=60.0,
                                ProductRelated=45, ProductRelated_Duration=1800.0, BounceRates=0.0, ExitRates=0.012, PageValues=35.0, Month="Nov"),
    "Abandoned-cart style session": dict(Administrative=5, Administrative_Duration=200.0, ProductRelated=60, ProductRelated_Duration=2400.0,
                                         BounceRates=0.003, ExitRates=0.02, PageValues=21.0, Month="Dec"),
    "New visitor exploring": dict(ProductRelated=8, ProductRelated_Duration=200.0, Administrative=0, Administrative_Duration=0.0,
                                  BounceRates=0.0, ExitRates=0.024, PageValues=0.5, Month="Oct", VisitorType="New_Visitor"),
    "Bounce (one page, leaves)": dict(Administrative=0, Administrative_Duration=0.0, ProductRelated=1, ProductRelated_Duration=0.0,
                                      BounceRates=0.2, ExitRates=0.2, Month="Mar", VisitorType="New_Visitor"),
}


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
                "🧪 Model performance", "ℹ️ About & limits"])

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
with tabs[5]:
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
