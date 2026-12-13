"""What-if analysis engine (bonus task 2).

Re-runs the REAL trained pipelines (calibrated XGBoost + K-Means) on modified inputs and compares
the original and modified results. Three kinds of what-if are supported:

1. single session   - change some fields of one session and compare probability / segment / verdict;
2. sensitivity      - sweep one feature over a range for one session (an ICE curve);
3. population       - apply a change (scale / add / set) to every held-out test session and compare
                      the number of predicted buyers, expected purchases and segment migration;
   plus a settings what-if: changing the decision threshold and watching precision / recall move.

Predictions describe associations the model learned from past sessions. They do NOT prove that
changing a feature would cause a visitor to buy (see the caveats shown in the app and BONUS.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

import features as F
from analytics import Context, _r

# Valid ranges observed in the data, used to keep modified inputs realistic
RATE_COLS = ["BounceRates", "ExitRates"]
COUNT_COLS = ["Administrative", "Informational", "ProductRelated"]
DURATION_OF = {"Administrative": "Administrative_Duration", "Informational": "Informational_Duration",
               "ProductRelated": "ProductRelated_Duration"}
NUMERIC_CHANGEABLE = F.RAW_NUMERIC
CATEGORICAL_CHANGEABLE = ["Month", "VisitorType", "Weekend", "TrafficType"]


def apply_changes(df: pd.DataFrame, changes: list[dict], keep_time_per_page: bool = True) -> pd.DataFrame:
    """Apply a list of {"feature", "op": scale|add|set, "value"} changes and keep values inside valid ranges.

    When page counts change and keep_time_per_page is True, the matching duration is scaled by the same factor
    so that "more pages" also means proportionally "more time" (otherwise the session becomes unrealistic).
    """
    d = df.copy()
    for ch in changes:
        f, op, v = ch["feature"], ch.get("op", "set"), ch["value"]
        if f not in F.RAW_COLUMNS:
            raise ValueError(f"Unknown feature '{f}'")
        if op not in {"scale", "add", "set"}:
            raise ValueError("op must be scale, add or set")
        if op in {"scale", "add"} and f not in NUMERIC_CHANGEABLE:
            raise ValueError(f"'{op}' only works on numeric features; use 'set' for {f}")
        old = d[f].copy()
        if op == "scale":
            d[f] = d[f] * float(v)
        elif op == "add":
            d[f] = d[f] + float(v)
        else:
            d[f] = v
        if f in F.RAW_NUMERIC:
            d[f] = d[f].astype(float).clip(lower=0)
        if f in RATE_COLS:
            d[f] = d[f].clip(upper=0.2)
        if f == "SpecialDay":
            d[f] = d[f].clip(upper=1.0)
        if f in COUNT_COLS:
            d[f] = d[f].round()
            if keep_time_per_page:
                dur = DURATION_OF[f]
                has_pages = old > 0
                typical_per_page = float((df.loc[has_pages, dur] / old[has_pages]).median()) if has_pages.any() else 0.0
                per_page = (d[dur] / old.where(has_pages)).fillna(typical_per_page)
                d[dur] = d[f] * per_page
    # keep exit rate >= bounce rate when one of them was changed (true for >95% of the real sessions)
    if any(ch["feature"] in RATE_COLS for ch in changes):
        d["ExitRates"] = np.maximum(d["ExitRates"], d["BounceRates"])
    return d


@dataclass
class PopulationResult:
    base: pd.DataFrame
    modified: pd.DataFrame
    p_base: np.ndarray
    p_new: np.ndarray
    seg_base: list
    seg_new: list
    threshold: float
    changes: list


def population_scenario(ctx: Context, changes: list[dict], population: pd.DataFrame | None = None,
                        threshold: float | None = None, keep_time_per_page: bool = True) -> PopulationResult:
    base = (ctx.test if population is None else population)[F.RAW_COLUMNS].copy()
    mod = apply_changes(base, changes, keep_time_per_page)
    p0, s0 = ctx.predict(base)
    p1, s1 = ctx.predict(mod)
    return PopulationResult(base, mod, p0, p1, s0, s1, ctx.threshold if threshold is None else float(threshold), changes)


def summary_dict(r: PopulationResult) -> dict:
    t = r.threshold
    b0, b1 = int((r.p_base >= t).sum()), int((r.p_new >= t).sum())
    moved = pd.Series(np.array(r.seg_base) != np.array(r.seg_new))
    seg = pd.DataFrame({"segment": r.seg_base}).value_counts().rename("before").to_frame().join(
        pd.DataFrame({"segment": r.seg_new}).value_counts().rename("after"), how="outer").fillna(0).astype(int)
    seg.index = [i[0] if isinstance(i, tuple) else i for i in seg.index]
    return {
        "population": f"{len(r.base):,} held-out test sessions",
        "changes": r.changes,
        "threshold": t,
        "mean_probability_before": _r(r.p_base.mean()), "mean_probability_after": _r(r.p_new.mean()),
        "expected_purchases_before": _r(r.p_base.sum(), 1), "expected_purchases_after": _r(r.p_new.sum(), 1),
        "predicted_buyers_before": b0, "predicted_buyers_after": b1, "predicted_buyers_change": b1 - b0,
        "sessions_whose_probability_rose": int((r.p_new > r.p_base + 1e-9).sum()),
        "sessions_whose_probability_fell": int((r.p_new < r.p_base - 1e-9).sum()),
        "sessions_that_changed_segment": int(moved.sum()),
        "segment_sizes": {k: {"before": int(v.before), "after": int(v.after)} for k, v in seg.iterrows()},
        "caveat": "Predicted change only (association learned by the model), not a causal effect.",
    }


def segment_transitions(r: PopulationResult) -> pd.DataFrame:
    return pd.crosstab(pd.Series(r.seg_base, name="Original segment"), pd.Series(r.seg_new, name="Modified segment"))


def sensitivity_curve(ctx: Context, session: dict, feature: str, values) -> pd.DataFrame:
    """Probability of ONE session as one feature sweeps over `values` (all other inputs fixed)."""
    rows = pd.DataFrame([{**session, feature: v} for v in values])
    p, s = ctx.predict(rows)
    return pd.DataFrame({feature: list(values), "purchase_probability": p, "segment": s})


def threshold_tradeoff(ctx: Context, thresholds) -> pd.DataFrame:
    """Settings what-if: how precision, recall, F1 and the number of flagged sessions move with the threshold."""
    y = ctx.test["Revenue"].astype(int).values
    p = ctx.test_proba()
    out = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.append({"threshold": round(float(t), 3), "precision": precision_score(y, pred, zero_division=0),
                    "recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
                    "flagged_sessions": int(pred.sum()), "TP": int(tp), "FP": int(fp), "FN": int(fn),
                    "false_alarm_rate": fp / (fp + tn) if (fp + tn) else 0.0})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------------------
# Ready-made demonstration scenarios (used in the app, the tests and BONUS.md)
# --------------------------------------------------------------------------------------------------
DEMO_SCENARIOS = {
    "A. Session reaches a value page (PageValues 0 -> 25)": dict(
        kind="session", preset="Typical browsing session", changes={"PageValues": 25.0}),
    "B. Every test session's exit rate falls by 30%": dict(
        kind="population", changes=[{"feature": "ExitRates", "op": "scale", "value": 0.7}]),
    "C. Same sessions happen in November instead of their real month": dict(
        kind="population", changes=[{"feature": "Month", "op": "set", "value": "Nov"}]),
    "D. Raise the decision threshold 0.26 -> 0.50": dict(kind="threshold", thresholds=[0.26, 0.50]),
}
