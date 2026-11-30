# Builds cells for sections 1-5 (setup, data understanding, cleaning, EDA)
CELLS = []
def md(s): CELLS.append(("md", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md("""
# Data Mining Final Project (AIE323) — E-Commerce Purchase Prediction & Behavior Mining

**Project 6** · Dataset: UCI *Online Shoppers Purchasing Intention* · Target: `Revenue` (did the session end in a purchase?)

**Workflow:** 1 Data understanding → 2 Cleaning → 3 EDA (13 visualizations) → 4 Preprocessing & feature engineering → 5 Modeling (baselines, 5 algorithms, imbalance handling, tuning) → 6 Evaluation & error analysis → 7 Feature importance & selection → 8 K-Means session segmentation → 9 Insights → 10 Limitations & future work → 11 Export artifacts for the deployed app.

> All preprocessing that *learns* from data (scaling, one-hot encoding, SMOTE, feature selection, thresholds) is placed **inside sklearn/imblearn pipelines and fitted on training folds only**, so no information from the test set leaks into training.
""")

code("""
import warnings, json, os, time, joblib
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict, RandomizedSearchCV
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, precision_recall_curve, precision_recall_curve, brier_score_loss)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import features as F

RS = 42
os.makedirs("figures", exist_ok=True); os.makedirs("models", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {0: "#6c8ebf", 1: "#d6804a"}
def save(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=130, bbox_inches="tight"); plt.show()
""")

md("""
## 1. Dataset Understanding

* **Source:** UCI Machine Learning Repository — *Online Shoppers Purchasing Intention Dataset* (Sakar et al., 2019).
* **Unit of observation:** one browsing **session** of an e-commerce site. Each session belongs to a different user over one year, to avoid campaign/user/date bias.
* **Task:** supervised **binary classification** of `Revenue` (purchase vs. no purchase) + unsupervised **segmentation** of sessions.
* **Business value:** identify high-intent visitors in real time (personalised offers, chat prompts) and understand which behaviours/traffic sources convert.
""")

code("""
raw = pd.read_csv("data/online_shoppers_intention.csv")
print("Shape:", raw.shape)
desc = {
 "Administrative": "Number of account/admin pages visited (numeric)",
 "Administrative_Duration": "Seconds spent on admin pages (numeric)",
 "Informational": "Number of informational pages visited (numeric)",
 "Informational_Duration": "Seconds spent on informational pages (numeric)",
 "ProductRelated": "Number of product-related pages visited (numeric)",
 "ProductRelated_Duration": "Seconds spent on product pages (numeric)",
 "BounceRates": "Avg. bounce rate of the pages visited (numeric, 0-1)",
 "ExitRates": "Avg. exit rate of the pages visited (numeric, 0-1)",
 "PageValues": "Avg. Google-Analytics page value of pages visited before the transaction (numeric)",
 "SpecialDay": "Closeness of visit to a special day, e.g. Valentine's/Mother's Day (ordinal 0-1)",
 "Month": "Month of the visit (categorical)",
 "OperatingSystems": "Operating-system id (categorical id)",
 "Browser": "Browser id (categorical id)",
 "Region": "Region id (categorical id)",
 "TrafficType": "Traffic-source id (categorical id)",
 "VisitorType": "New / Returning / Other visitor (categorical)",
 "Weekend": "Visit on a weekend (boolean)",
 "Revenue": "TARGET - session ended with a purchase (boolean)"}
schema = pd.DataFrame({"dtype": raw.dtypes.astype(str), "n_unique": raw.nunique(), "description": pd.Series(desc)})
schema
""")

md("""
## 2. Data Quality & Cleaning

Checks: missing values, duplicates, impossible values (negatives, rates outside [0,1]), and outliers.
""")

code("""
print("Missing values (total):", int(raw.isna().sum().sum()))
num_cols = raw.select_dtypes("number").columns
print("Negative numeric values:", int((raw[num_cols] < 0).sum().sum()))
print("Rates outside [0,1]:", int(((raw[["BounceRates","ExitRates"]] < 0) | (raw[["BounceRates","ExitRates"]] > 1)).sum().sum()))
dup_mask = raw.duplicated(keep="first")
print(f"Exact duplicate rows: {dup_mask.sum()} ({dup_mask.mean():.2%})")
print("Purchase rate among ALL rows that belong to a duplicate group:", raw[raw.duplicated(keep=False)].Revenue.mean())
print("Sessions with pages>0 but zero product duration:", int(((raw.ProductRelated>0)&(raw.ProductRelated_Duration==0)).sum()))
# IQR-based outlier share for the main numeric features
rows = []
for c in F.RAW_NUMERIC:
    q1, q3 = raw[c].quantile([.25, .75]); iqr = q3 - q1
    rows.append((c, ((raw[c] > q3 + 1.5*iqr) | (raw[c] < q1 - 1.5*iqr)).mean()))
pd.DataFrame(rows, columns=["feature", "share_outside_1.5IQR"]).set_index("feature").style.format("{:.1%}")
""")

md("""
**Decisions (with justification)**

| Issue | Finding | Decision | Why |
|---|---|---|---|
| Missing values | none | nothing to impute | pipeline still contains `handle_unknown="infrequent_if_exist"` so unseen categories at inference never crash |
| Duplicates | 125 exact duplicate rows, **all of them non-purchases** | **drop** | an identical row in train and test would inflate test scores (leakage); since all are `Revenue=False` they look like logging artefacts/bots, not independent sessions |
| Invalid values | none negative / rates inside [0,1] | keep | – |
| Zero duration with pages>0 | 717 sessions (592 after de-duplication) | keep | single-page sessions have no measurable duration (time is measured between page views) – a real behaviour, captured by the `SingleProductPage` feature |
| Outliers | heavy right tails (≈3-22 % of sessions beyond 1.5·IQR depending on the feature; highest for `Informational*` and `PageValues`) | **keep**, use `log1p` features + scaling | long sessions are legitimate heavy shoppers (and often buyers); deleting them would remove exactly the cases we want to predict. Tree models are robust to them |
| Encoding | `OperatingSystems/Browser/Region/TrafficType` are numeric **ids** | treat as **categorical** (one-hot) | the numeric order of an id has no meaning |
""")

code("""
df = raw.drop_duplicates().reset_index(drop=True)
df["Revenue"] = df["Revenue"].astype(int)
print("After cleaning:", df.shape, "| purchase rate = %.2f%%" % (100*df.Revenue.mean()))
""")

md("## 3. Exploratory Data Analysis (13 visualizations)")

code("""
# V1 - target imbalance
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
vc = df.Revenue.value_counts().sort_index()
ax[0].bar(["No purchase", "Purchase"], vc.values, color=[PALETTE[0], PALETTE[1]])
for i, v in enumerate(vc.values): ax[0].text(i, v, f"{v:,}\\n({v/len(df):.1%})", ha="center", va="bottom")
ax[0].set_title("V1. Class balance of the target"); ax[0].set_ylim(0, vc.max()*1.18)
ax[1].pie(vc.values, labels=["No purchase", "Purchase"], colors=[PALETTE[0], PALETTE[1]], autopct="%1.1f%%", startangle=90)
ax[1].set_title("Share of sessions")
save("v01_class_balance")
""")
md("""
**V1 interpretation.** Only ≈15.6 % of sessions end in a purchase (≈1:5.4 imbalance). Plain accuracy would be misleading (a model that always says "no purchase" is ≈84 % accurate), so we use **PR-AUC, ROC-AUC, precision, recall and F1**, and compare imbalance-handling strategies (class weights, SMOTE) inside cross-validation.
""")

code("""
# V2 - distributions of numeric features
cols = F.RAW_NUMERIC
fig, axes = plt.subplots(2, 5, figsize=(18, 6))
for ax, c in zip(axes.ravel(), cols):
    ax.hist(df[c], bins=40, color="#6c8ebf"); ax.set_title(c, fontsize=10); ax.set_yscale("log")
fig.suptitle("V2. Distributions of numeric features (log-scaled y-axis)", y=1.02)
save("v02_distributions")
print(df[cols].skew().round(1).to_string())
""")
md("""
**V2 interpretation.** Counts and durations are extremely right-skewed (skewness of ≈5.6–7.5 for the three duration features and 6.4 for `PageValues`): most sessions are short with a few very long ones. The majority of sessions have `PageValues = 0` and `SpecialDay = 0`. This motivates `log1p` transforms and scaling for linear models, while tree models can use raw values.
""")

code("""
# V3 - correlation heatmap (numeric + target)
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[F.RAW_NUMERIC + ["Weekend", "Revenue"]].astype(float).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
ax.set_title("V3. Correlation matrix (Pearson)")
save("v03_correlation")
print(corr["Revenue"].drop("Revenue").sort_values(ascending=False).round(3).to_string())
""")
md("""
**V3 interpretation.** `PageValues` is by far the strongest correlate of `Revenue` (r≈0.49); `ExitRates` (≈-0.20) and `BounceRates` (≈-0.15) are negative, and engagement counts/durations are weakly positive (≈0.1-0.16). Strong multicollinearity exists between *count–duration* pairs (e.g. `ProductRelated`↔`ProductRelated_Duration` ≈0.86) and between `BounceRates`↔`ExitRates` (≈0.90), which regularised/tree models handle but which matters for the interpretation of linear coefficients.
""")

code("""
# V4 - seasonality
m = df.groupby("Month").Revenue.agg(["mean", "size"]).reindex([x for x in F.MONTH_ORDER if x in df.Month.unique()])
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(m.index, m["size"], color="#c9d6ea", label="Sessions")
ax.set_ylabel("Sessions"); ax2 = ax.twinx(); ax2.plot(m.index, m["mean"]*100, "o-", color="#d6804a", lw=2, label="Conversion %")
ax2.set_ylabel("Conversion rate (%)"); ax2.grid(False); ax.set_title("V4. Traffic volume and conversion rate by month")
save("v04_month")
print((m["mean"]*100).round(1).to_string())
""")
md("""
**V4 interpretation.** **November** has both high traffic (≈3.0k sessions) and the best conversion of the high-volume months (≈25 %), consistent with Black-Friday / pre-holiday shopping; October (≈21 %) and Aug/Sep (≈18-19 %) also convert well. **May** is the busiest month (≈3.3k sessions) yet converts only ≈11 %, and **February** is the weakest (≈2 %). January and April are absent from the dataset. Volume and conversion are *not* aligned – marketing spend in May brings many low-intent visitors.
""")

code("""
# V5 - visitor type & weekend
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
v = df.groupby("VisitorType").Revenue.agg(["mean", "size"])
sns.barplot(x=v.index, y=v["mean"]*100, ax=ax[0], color="#6c8ebf")
for i, (r, s) in enumerate(zip(v["mean"], v["size"])): ax[0].text(i, r*100, f"{r:.1%}\\n(n={s:,})", ha="center", va="bottom", fontsize=9)
ax[0].set_ylabel("Conversion (%)"); ax[0].set_title("V5a. Conversion by visitor type"); ax[0].set_ylim(0, 33)
w = df.groupby("Weekend").Revenue.agg(["mean", "size"])
sns.barplot(x=["Weekday", "Weekend"], y=w["mean"]*100, ax=ax[1], color="#d6804a")
for i, (r, s) in enumerate(zip(w["mean"], w["size"])): ax[1].text(i, r*100, f"{r:.1%}\\n(n={s:,})", ha="center", va="bottom", fontsize=9)
ax[1].set_title("V5b. Conversion: weekday vs weekend"); ax[1].set_ylabel(""); ax[1].set_ylim(0, 33)
save("v05_visitor_weekend")
""")
md("""
**V5 interpretation.** **New visitors convert more (≈25 %) than returning visitors (≈14 %)** — returning visitors are 86 % of the traffic but are often just browsing/comparing. Weekend sessions convert slightly better (≈17.5 % vs ≈15.1 %), a small effect compared with behavioural features.
""")

code("""
# V6 - PageValues
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=df, x="Revenue", y=np.log1p(df.PageValues), ax=ax[0], palette=[PALETTE[0], PALETTE[1]])
ax[0].set_xticklabels(["No purchase", "Purchase"]); ax[0].set_ylabel("log(1 + PageValues)"); ax[0].set_title("V6a. PageValues by outcome")
g = df.groupby(df.PageValues > 0).Revenue.agg(["mean", "size"])
sns.barplot(x=["PageValues = 0", "PageValues > 0"], y=g["mean"]*100, ax=ax[1], color="#d6804a")
for i, (r, s) in enumerate(zip(g["mean"], g["size"])): ax[1].text(i, r*100, f"{r:.1%}\\n(n={s:,})", ha="center", va="bottom", fontsize=9)
ax[1].set_ylabel("Conversion (%)"); ax[1].set_title("V6b. Conversion with / without page value"); ax[1].set_ylim(0, 65)
save("v06_pagevalues")
""")
md("""
**V6 interpretation.** Sessions that visited at least one page with a positive `PageValues` convert at ≈56 % versus ≈4 % otherwise — a 14× difference. `PageValues` is the dominant signal, but note it is computed from pages (e.g. cart/checkout) that sit very close to the purchase itself; we therefore also test a model **without** it (Section 7) to see how much predictive power remains in pure browsing behaviour.
""")

code("""
# V7 - bounce & exit rates
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sns.violinplot(data=df, x="Revenue", y="BounceRates", ax=ax[0], palette=[PALETTE[0], PALETTE[1]], cut=0); ax[0].set_xticklabels(["No purchase", "Purchase"]); ax[0].set_title("V7a. Bounce rate by outcome")
sns.violinplot(data=df, x="Revenue", y="ExitRates", ax=ax[1], palette=[PALETTE[0], PALETTE[1]], cut=0); ax[1].set_xticklabels(["No purchase", "Purchase"]); ax[1].set_title("V7b. Exit rate by outcome")
save("v07_bounce_exit")
print(df.groupby("Revenue")[["BounceRates","ExitRates"]].median().round(4).to_string())
""")
md("""
**V7 interpretation.** Buyers visit pages with markedly lower bounce and exit rates (median exit rate ≈0.016 vs ≈0.028 for non-buyers; the median bounce rate of buyers is 0 versus ≈0.004 for non-buyers). Pages that people leave from are, by construction, not the pages that lead to checkout.
""")

code("""
# V8 - engagement intensity
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, c, t in zip(ax, ["ProductRelated", "ProductRelated_Duration", "Administrative"], ["Product pages viewed", "Seconds on product pages", "Admin pages viewed"]):
    sns.boxplot(data=df, x="Revenue", y=np.log1p(df[c]), ax=a, palette=[PALETTE[0], PALETTE[1]], showfliers=False)
    a.set_xticklabels(["No purchase", "Purchase"]); a.set_ylabel(f"log(1+{c})"); a.set_title(f"V8. {t}")
save("v08_engagement")
print(df.groupby("Revenue")[["ProductRelated","ProductRelated_Duration","Administrative","Informational"]].median().round(1).to_string())
""")
md("""
**V8 interpretation.** Buyers view roughly **twice as many product pages** (median 29 vs 16) and spend about **twice as long** on product pages (median ≈1,110 s vs ≈526 s), and also visit more administrative (account/cart) pages. Engagement is necessary for purchase but not sufficient – many long sessions still end without a sale.
""")

code("""
# V9 - special day
s = df.groupby("SpecialDay").Revenue.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(x=s.index.astype(str), y=s["mean"]*100, color="#6c8ebf", ax=ax)
for i, (r, n) in enumerate(zip(s["mean"], s["size"])): ax.text(i, r*100, f"{r:.1%}\\nn={n}", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("SpecialDay closeness"); ax.set_ylabel("Conversion (%)"); ax.set_title("V9. Conversion vs closeness to a special day"); ax.set_ylim(0, 21)
save("v09_specialday")
""")
md("""
**V9 interpretation.** Counter-intuitively, sessions *near* a special day convert **less** (≈3-8 % vs ≈16.7 % on ordinary days). Possible explanation: visitors close to the date browse gift ideas / compare, or have already bought earlier. The effect is confounded with month (the special days in this data fall in low-conversion months such as Feb and May).
""")

code("""
# V10 - traffic type
t = df.groupby("TrafficType").Revenue.agg(["mean", "size"]); t = t[t["size"] >= 100].sort_values("mean", ascending=False)
fig, ax = plt.subplots(figsize=(11, 4.2))
sns.barplot(x=t.index.astype(str), y=t["mean"]*100, ax=ax, color="#6c8ebf")
for i, (r, n) in enumerate(zip(t["mean"], t["size"])): ax.text(i, r*100, f"{n}", ha="center", va="bottom", fontsize=8)
ax.axhline(df.Revenue.mean()*100, color="#d6804a", ls="--", label="overall average"); ax.legend()
ax.set_xlabel("TrafficType id (label = number of sessions)"); ax.set_ylabel("Conversion (%)"); ax.set_title("V10. Conversion by traffic source (sources with >=100 sessions)")
save("v10_traffic")
""")
md("""
**V10 interpretation.** Traffic sources differ a lot: e.g. sources **8, 20, 2, 5 and 10** convert at ≈20-28 % while the large sources **1, 3 and 13** convert at only ≈6-11 %. Source 2 is the biggest channel and is also above average — an obvious candidate for budget reallocation, while low-converting high-volume sources deserve audience/landing-page review.
""")

code("""
# V11 - technical / geographic categories
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, c in zip(ax, ["OperatingSystems", "Browser", "Region"]):
    g = df.groupby(c).Revenue.agg(["mean", "size"]); g = g[g["size"] >= 100]
    sns.barplot(x=g.index.astype(str), y=g["mean"]*100, ax=a, color="#8fb996")
    a.axhline(df.Revenue.mean()*100, color="#d6804a", ls="--"); a.set_title(f"V11. Conversion by {c} (n>=100)"); a.set_ylabel("Conversion (%)")
save("v11_tech_geo")
""")
md("""
**V11 interpretation.** Operating system (≈11-18 %) and region (≈13-17 %) vary only modestly around the 15.6 % average. Browser varies more (≈5-20 % among groups with ≥100 sessions), but those groups are small and the permutation-importance analysis later shows these technical identifiers add almost nothing once behaviour is known.
""")

code("""
# V12 - engagement scatter coloured by outcome
sample = df.sample(4000, random_state=RS)
fig, ax = plt.subplots(figsize=(8, 5.5))
sns.scatterplot(data=sample, x=np.log1p(sample.ProductRelated), y=np.log1p(sample.ProductRelated_Duration),
                hue=sample.Revenue.map({0: "No purchase", 1: "Purchase"}), alpha=.55, s=18, palette={"No purchase": PALETTE[0], "Purchase": PALETTE[1]}, ax=ax)
ax.set_xlabel("log(1 + product pages)"); ax.set_ylabel("log(1 + seconds on product pages)"); ax.set_title("V12. Pages vs. time on product pages (4,000 random sessions)")
save("v12_scatter")
""")
md("""
**V12 interpretation.** Buyers (orange) are shifted toward the upper-right (more pages *and* more time) but overlap heavily with non-buyers, which explains why a single engagement variable is not enough and why non-linear models/combined features should help. The vertical stripe at 0 time on the left are the bounce-like single-page sessions.
""")

code("""
# V13 - outliers (boxplots of the skewed features) and conversion by engagement decile
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.boxplot(data=np.log1p(df[["Administrative_Duration","Informational_Duration","ProductRelated_Duration","PageValues"]]), ax=ax[0], color="#c9d6ea")
ax[0].set_title("V13a. Outliers after log1p (boxplots)")
dec = pd.qcut(df.ProductRelated_Duration.rank(method="first"), 10, labels=False) + 1
dd = df.groupby(dec).Revenue.mean()*100
ax[1].plot(dd.index, dd.values, "o-", color="#d6804a"); ax[1].set_xlabel("Decile of time on product pages"); ax[1].set_ylabel("Conversion (%)"); ax[1].set_title("V13b. Conversion rises with product-page time")
save("v13_outliers_deciles")
""")
md("""
**V13 interpretation.** Even after `log1p` many points remain beyond the whiskers – these are real long sessions, which supports keeping them. Conversion climbs steadily across deciles of product-page time (from ≈3 % in the lowest decile to ≈29 % in the top, with a small plateau in the middle), a broadly increasing pattern that a tree ensemble can exploit and that motivates the engineered features `AvgTimePerPage` and `ProductTimePerPage`.
""")
