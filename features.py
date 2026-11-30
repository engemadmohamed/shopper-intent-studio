"""Shared feature-engineering & preprocessing code.

Used by BOTH the notebook (training) and the Streamlit app (inference) so that
preprocessing at inference time is identical to training time.

Every transformation in `engineer()` is row-wise and stateless (no statistics are
learned from the data), so it cannot leak information from the test set.
All learned statistics (scaling, one-hot categories) live inside the sklearn
ColumnTransformer, which is fitted on training folds only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Revenue"

RAW_NUMERIC = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
RAW_CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
RAW_BINARY = ["Weekend"]
RAW_COLUMNS = RAW_NUMERIC + RAW_CATEGORICAL + RAW_BINARY

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ENGINEERED_NUMERIC = [
    "TotalPages", "TotalDuration", "AvgTimePerPage", "ProductShare", "ProductTimePerPage",
    "BounceExitGap", "LogPageValues", "LogProductDuration", "LogAdminDuration", "LogInfoDuration",
]
ENGINEERED_BINARY = ["HasPageValue", "IsNewVisitor", "IsPeakSeason", "NearSpecialDay", "SingleProductPage"]

NUMERIC = RAW_NUMERIC + ENGINEERED_NUMERIC
BINARY = ["Weekend"] + ENGINEERED_BINARY
CATEGORICAL = RAW_CATEGORICAL


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Stateless, so safe to apply before the train/test split."""
    d = df.copy()
    d["Weekend"] = d["Weekend"].astype(int)
    for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        d[c] = d[c].astype(str)  # identifiers, not quantities -> categorical
    pages = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    dur = d["Administrative_Duration"] + d["Informational_Duration"] + d["ProductRelated_Duration"]
    d["TotalPages"] = pages
    d["TotalDuration"] = dur
    d["AvgTimePerPage"] = (dur / pages.replace(0, np.nan)).fillna(0)
    d["ProductShare"] = (d["ProductRelated"] / pages.replace(0, np.nan)).fillna(0)
    d["ProductTimePerPage"] = (d["ProductRelated_Duration"] / d["ProductRelated"].replace(0, np.nan)).fillna(0)
    d["BounceExitGap"] = d["ExitRates"] - d["BounceRates"]
    d["LogPageValues"] = np.log1p(d["PageValues"])
    d["LogProductDuration"] = np.log1p(d["ProductRelated_Duration"])
    d["LogAdminDuration"] = np.log1p(d["Administrative_Duration"])
    d["LogInfoDuration"] = np.log1p(d["Informational_Duration"])
    d["HasPageValue"] = (d["PageValues"] > 0).astype(int)
    d["IsNewVisitor"] = (d["VisitorType"] == "New_Visitor").astype(int)
    d["IsPeakSeason"] = d["Month"].isin(["Oct", "Nov", "Dec"]).astype(int)
    d["NearSpecialDay"] = (d["SpecialDay"] > 0).astype(int)
    d["SingleProductPage"] = (d["ProductRelated"] <= 1).astype(int)
    return d


def make_preprocessor(drop_features=()):
    num = [c for c in NUMERIC if c not in drop_features]
    cat = [c for c in CATEGORICAL if c not in drop_features]
    binr = [c for c in BINARY if c not in drop_features]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False), cat),
            ("bin", "passthrough", binr),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator, drop_features=()):
    """engineer -> ColumnTransformer -> estimator, as ONE object (fit on train only)."""
    return Pipeline([
        ("engineer", FunctionTransformer(engineer, validate=False)),
        ("prep", make_preprocessor(drop_features)),
        ("clf", estimator),
    ])


# Behavioural features used for K-Means session segmentation
CLUSTER_FEATURES = [
    "LogProductPages", "LogTotalDuration", "BounceRates", "ExitRates", "LogPageValues", "ProductShare",
]


def cluster_frame(df: pd.DataFrame) -> pd.DataFrame:
    e = engineer(df)
    out = pd.DataFrame(index=e.index)
    out["LogProductPages"] = np.log1p(e["ProductRelated"])
    out["LogTotalDuration"] = np.log1p(e["TotalDuration"])
    out["BounceRates"] = e["BounceRates"]
    out["ExitRates"] = e["ExitRates"]
    out["LogPageValues"] = e["LogPageValues"]
    out["ProductShare"] = e["ProductShare"]
    return out
