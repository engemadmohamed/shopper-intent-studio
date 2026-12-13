"""Evidence layer for the bonus features (Smart Assistant + What-If simulator).

Every function here computes its answer from the REAL project artefacts:
  * the cleaned dataset (data/online_shoppers_intention.csv, duplicates removed),
  * the held-out test set (models/test_set.csv),
  * the trained calibrated XGBoost pipeline and the K-Means segmentation pipeline,
  * models/meta.json (metrics, permutation importance, ablations, segment profiles saved by the notebook).

Nothing is hard-coded: the assistant only phrases what these functions return, and the
what-if simulator re-runs the actual model. The module has no Streamlit dependency so it
can be unit-tested (see tests/).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

import features as F

ROOT = Path(__file__).parent
ID_COLS = ["OperatingSystems", "Browser", "Region", "TrafficType"]
GROUP_DIMENSIONS = ["Month", "VisitorType", "TrafficType", "Weekend", "SpecialDay", "Region", "Browser",
                    "OperatingSystems", "segment"]

# A "typical" session used as the starting point for single-session questions (same as the app's form default)
BASE_SESSION = dict(Administrative=1, Administrative_Duration=40.0, Informational=0, Informational_Duration=0.0,
                    ProductRelated=18, ProductRelated_Duration=600.0, BounceRates=0.005, ExitRates=0.025,
                    PageValues=0.0, SpecialDay=0.0, Month="May", OperatingSystems=2, Browser=2, Region=1,
                    TrafficType=2, VisitorType="Returning_Visitor", Weekend=False)
PRESETS = {
    "Typical browsing session": {},
    "High-intent shopper": dict(Administrative=4, Administrative_Duration=120.0, Informational=1, Informational_Duration=60.0,
                                ProductRelated=45, ProductRelated_Duration=1800.0, BounceRates=0.0, ExitRates=0.012,
                                PageValues=35.0, Month="Nov"),
    "Abandoned-cart style session": dict(Administrative=5, Administrative_Duration=200.0, ProductRelated=60,
                                         ProductRelated_Duration=2400.0, BounceRates=0.003, ExitRates=0.02,
                                         PageValues=21.0, Month="Dec"),
    "New visitor exploring": dict(ProductRelated=8, ProductRelated_Duration=200.0, Administrative=0,
                                  Administrative_Duration=0.0, BounceRates=0.0, ExitRates=0.024, PageValues=0.5,
                                  Month="Oct", VisitorType="New_Visitor"),
    "Bounce (one page, leaves)": dict(Administrative=0, Administrative_Duration=0.0, ProductRelated=1,
                                      ProductRelated_Duration=0.0, BounceRates=0.2, ExitRates=0.2, Month="Mar",
                                      VisitorType="New_Visitor"),
}


SEG_ACTION = {
    "High-Intent Buyers": "Remove friction: show a simple checkout, free-shipping threshold or live-chat help. These visitors are close to buying.",
    "Engaged Browsers": "They research a lot but see little value: use comparison tools, reviews, 'save for later' and reminder e-mails.",
    "New-Visitor Explorers": "First-visit incentives (welcome discount, best-sellers) and clear navigation to product pages.",
    "Light Window-Shoppers": "Low engagement: retarget with category recommendations and social proof.",
    "Bouncers": "Check landing-page speed/relevance and the traffic source; these sessions leave immediately.",
}


def preset_session(name: str = "Typical browsing session") -> dict:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choose one of: {', '.join(PRESETS)}")
    return {**BASE_SESSION, **PRESETS[name]}


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Make input look exactly like the training data (types, id columns as int, Weekend as bool)."""
    d = df[F.RAW_COLUMNS].copy()
    for c in F.RAW_NUMERIC:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ID_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce").round().astype("Int64")
    d["Weekend"] = d["Weekend"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t", "y"])
    d["Month"] = d["Month"].astype(str).str.strip()
    d["VisitorType"] = d["VisitorType"].astype(str).str.strip()
    return d


def _r(x, nd=4):
    """Round numbers so JSON answers stay readable."""
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _records(df: pd.DataFrame, nd=4):
    return [{k: _r(v, nd) for k, v in row.items()} for row in df.to_dict("records")]


@dataclass
class Context:
    """All real artefacts the assistant and the simulator are allowed to use."""
    model: object
    seg: object
    meta: dict
    data: pd.DataFrame
    test: pd.DataFrame
    _cache: dict = field(default_factory=dict, repr=False)

    # ---------------- derived, cached ----------------
    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"])

    @property
    def seg_names(self) -> dict:
        return {int(k): v for k, v in self.meta["segments"]["names"].items()}

    def data_segments(self) -> pd.DataFrame:
        if "data_seg" not in self._cache:
            d = self.data.copy()
            d["segment"] = [self.seg_names[i] for i in self.seg.predict(normalise(d))]
            self._cache["data_seg"] = d
        return self._cache["data_seg"]

    def test_proba(self) -> np.ndarray:
        if "test_p" not in self._cache:
            self._cache["test_p"] = self.model.predict_proba(normalise(self.test))[:, 1]
        return self._cache["test_p"]

    def predict(self, df: pd.DataFrame):
        n = normalise(df)
        p = self.model.predict_proba(n)[:, 1]
        s = [self.seg_names[i] for i in self.seg.predict(n)]
        return p, s


def load_context(root: Path = ROOT) -> Context:
    """Load the saved artefacts (used by the tests and the demo script; the app passes its own cached objects)."""
    meta = json.load(open(root / "models" / "meta.json"))
    model = joblib.load(root / "models" / "purchase_model.joblib")
    seg = joblib.load(root / "models" / "segment_model.joblib")
    data = pd.read_csv(root / "data" / "online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
    data["Revenue"] = data["Revenue"].astype(int)
    test = pd.read_csv(root / "models" / "test_set.csv")
    return Context(model, seg, meta, data, test)


# ================================================================================================
# TOOLS - each returns a JSON-serialisable dict that is shown to the user as evidence
# ================================================================================================
def dataset_overview(ctx: Context) -> dict:
    d = ctx.data
    return {
        "sessions_after_dedup": int(len(d)),
        "raw_sessions": 12330,
        "duplicates_removed": int(12330 - len(d)),
        "purchases": int(d.Revenue.sum()),
        "overall_conversion_rate": _r(d.Revenue.mean()),
        "n_input_features": len(F.RAW_COLUMNS),
        "numeric_features": F.RAW_NUMERIC,
        "categorical_features": F.RAW_CATEGORICAL + F.RAW_BINARY,
        "target": "Revenue (1 = session ended in a purchase)",
        "months_present": ctx.meta["months_in_data"],
        "train_sessions": ctx.meta["n_train"],
        "test_sessions": ctx.meta["n_test"],
    }


def conversion_by(ctx: Context, dimension: str, min_sessions: int = 50) -> dict:
    """Conversion rate (share of sessions that purchased) for every value of one column."""
    if dimension not in GROUP_DIMENSIONS:
        raise ValueError(f"dimension must be one of {GROUP_DIMENSIONS}")
    d = ctx.data_segments()
    g = d.groupby(dimension).Revenue.agg(conversion_rate="mean", sessions="size", purchases="sum").reset_index()
    small = g[g.sessions < min_sessions][dimension].astype(str).tolist()
    g = g[g.sessions >= min_sessions].sort_values("conversion_rate", ascending=False)
    g[dimension] = g[dimension].astype(str)
    best, worst = g.iloc[0], g.iloc[-1]
    return {
        "dimension": dimension,
        "overall_conversion_rate": _r(d.Revenue.mean()),
        "groups": _records(g),
        "highest": {"value": best[dimension], "conversion_rate": _r(best.conversion_rate), "sessions": int(best.sessions)},
        "lowest": {"value": worst[dimension], "conversion_rate": _r(worst.conversion_rate), "sessions": int(worst.sessions)},
        "groups_hidden_lt_min_sessions": small,
        "min_sessions": min_sessions,
    }


def compare_buyers(ctx: Context, feature: str) -> dict:
    """How a feature differs between sessions that purchased and sessions that did not."""
    d = ctx.data_segments()
    e = F.engineer(d[F.RAW_COLUMNS]).assign(Revenue=d.Revenue.values, segment=d.segment.values)
    if feature not in e.columns:
        raise ValueError(f"Unknown feature '{feature}'. Try one of {F.RAW_NUMERIC + F.ENGINEERED_NUMERIC}")
    if pd.api.types.is_numeric_dtype(e[feature]) and e[feature].nunique() > 12:
        s = e.groupby("Revenue")[feature].agg(["mean", "median", "count"])
        return {"feature": feature, "type": "numeric",
                "purchase_sessions": {k: _r(v) for k, v in s.loc[1].items()},
                "non_purchase_sessions": {k: _r(v) for k, v in s.loc[0].items()},
                "ratio_of_means_buyers_vs_non_buyers": _r(s.loc[1, "mean"] / s.loc[0, "mean"]) if s.loc[0, "mean"] else None}
    ct = pd.crosstab(e[feature].astype(str), e.Revenue, normalize="columns").rename(columns={0: "share_non_buyers", 1: "share_buyers"})
    return {"feature": feature, "type": "categorical", "distribution": _records(ct.reset_index())}


def correlation_with_purchase(ctx: Context, top_n: int = 10) -> dict:
    d = F.engineer(ctx.data[F.RAW_COLUMNS]).assign(Revenue=ctx.data.Revenue.values)
    cols = F.RAW_NUMERIC + F.ENGINEERED_NUMERIC + F.ENGINEERED_BINARY
    c = d[cols + ["Revenue"]].corr(numeric_only=True)["Revenue"].drop("Revenue")
    c = c.reindex(c.abs().sort_values(ascending=False).index).head(top_n)
    return {"method": "Pearson correlation with Revenue (0/1) on the full cleaned dataset",
            "correlations": [{"feature": k, "correlation": _r(v)} for k, v in c.items()]}


def feature_importance(ctx: Context, top_n: int = 10) -> dict:
    imp = pd.DataFrame(ctx.meta["permutation_importance"]).sort_values("mean", ascending=False).head(top_n)
    return {"method": "Permutation importance of the deployed model on the test set (drop in PR-AUC when the column is shuffled)",
            "importance": [{"feature": r.feature, "pr_auc_drop": _r(r["mean"]), "std": _r(r["std"])} for _, r in imp.iterrows()]}


def model_performance(ctx: Context, threshold: float | None = None) -> dict:
    """Deployed model metrics on the held-out test set, recomputed live; plus the saved comparison of all models."""
    thr = ctx.threshold if threshold is None else float(threshold)
    if not 0 < thr < 1:
        raise ValueError("threshold must be between 0 and 1")
    y = ctx.test["Revenue"].astype(int).values
    p = ctx.test_proba()
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    deployed = {"model": f"{ctx.meta['model_name']} (tuned, calibrated)", "threshold": _r(thr),
                "ROC-AUC": _r(roc_auc_score(y, p)), "PR-AUC": _r(average_precision_score(y, p)),
                "precision": _r(precision_score(y, pred, zero_division=0)), "recall": _r(recall_score(y, pred)),
                "F1": _r(f1_score(y, pred)), "false_alarm_rate": _r(fp / (fp + tn)),
                "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn), "test_sessions": int(len(y))}
    allm = pd.DataFrame(ctx.meta["all_models_test"])[["model", "ROC-AUC", "PR-AUC", "precision", "recall", "F1", "false-alarm rate"]]
    return {"deployed_model_on_test_set": deployed,
            "default_threshold": ctx.threshold,
            "all_models_saved_test_results": _records(allm.sort_values("PR-AUC", ascending=False)),
            "note": "Thresholds of the comparison models were tuned on out-of-fold training predictions; the test set was used once."}


def feature_set_comparison(ctx: Context) -> dict:
    fs = pd.DataFrame(ctx.meta["feature_sets"])
    return {"what": "Ablation / feature-selection experiments saved by the notebook (XGBoost)",
            "variants": _records(fs)}


def segment_info(ctx: Context, segment: str | None = None) -> dict:
    seg = ctx.meta["segments"]
    prof = pd.DataFrame(seg["profile"])
    prof.insert(0, "name", prof.segment.map(ctx.seg_names))
    prof["description"] = prof.segment.map({int(k): v for k, v in seg["descriptions"].items()})
    prof["suggested_action"] = prof.name.map(SEG_ACTION)
    prof = prof.sort_values("conversion", ascending=False)
    out = {"method": f"K-Means (k={seg['k']}) on six standardised behavioural features; conversion NOT used for clustering",
           "silhouette": _r(seg.get("silhouette")), "segments": _records(prof.drop(columns=["segment"]))}
    if segment:
        hit = prof[prof.name.str.lower().str.contains(segment.lower().split()[0])]
        if len(hit):
            out["selected"] = _records(hit.drop(columns=["segment"]))[0]
    return out


def predict_session(ctx: Context, preset: str = "Typical browsing session", changes: dict | None = None) -> dict:
    """Run the real model on one session: a preset plus optional field changes."""
    s = preset_session(preset)
    changes = changes or {}
    unknown = [k for k in changes if k not in F.RAW_COLUMNS]
    if unknown:
        raise ValueError(f"Unknown field(s) {unknown}. Valid fields: {F.RAW_COLUMNS}")
    s.update(changes)
    p, sg = ctx.predict(pd.DataFrame([s]))
    return {"session": {k: _r(v) for k, v in s.items()}, "purchase_probability": _r(p[0]),
            "decision_threshold": ctx.threshold, "predicted": "likely to purchase" if p[0] >= ctx.threshold else "unlikely to purchase",
            "segment": sg[0], "baseline_conversion": _r(ctx.meta["train_purchase_rate"])}


def what_if_session(ctx: Context, preset: str = "Typical browsing session", changes: dict | None = None) -> dict:
    """Compare a session before and after changing some inputs (same model, same everything else)."""
    before = predict_session(ctx, preset, {})
    after = predict_session(ctx, preset, changes or {})
    return {"preset": preset, "changes": changes or {},
            "before": {"purchase_probability": before["purchase_probability"], "segment": before["segment"], "predicted": before["predicted"]},
            "after": {"purchase_probability": after["purchase_probability"], "segment": after["segment"], "predicted": after["predicted"]},
            "change_in_percentage_points": _r((after["purchase_probability"] - before["purchase_probability"]) * 100, 2),
            "caveat": "Model predictions show association learned from past data, not causation."}


def what_if_population(ctx: Context, changes: list[dict]) -> dict:
    """Apply a change to every held-out test session and compare predictions (see whatif.py)."""
    import whatif as W
    res = W.population_scenario(ctx, changes)
    return W.summary_dict(res)


TOOLS = {
    "dataset_overview": dataset_overview,
    "conversion_by": conversion_by,
    "compare_buyers": compare_buyers,
    "correlation_with_purchase": correlation_with_purchase,
    "feature_importance": feature_importance,
    "model_performance": model_performance,
    "feature_set_comparison": feature_set_comparison,
    "segment_info": segment_info,
    "predict_session": predict_session,
    "what_if_session": what_if_session,
    "what_if_population": what_if_population,
}


def call_tool(ctx: Context, name: str, args: dict | None = None) -> dict:
    if name not in TOOLS:
        raise ValueError(f"Unknown tool {name}")
    return TOOLS[name](ctx, **(args or {}))
