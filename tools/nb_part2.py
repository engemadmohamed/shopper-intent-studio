# Builds cells for sections 4-8 (preprocessing, FE, modeling, evaluation, importance, clustering, export)
CELLS2 = []
def md(s): CELLS2.append(("md", s.strip("\n")))
def code(s): CELLS2.append(("code", s.strip("\n")))

md("""
## 4. Data Preparation & Feature Engineering

**Leakage-safe design**
1. The **stratified 80/20 train/test split happens first**. The test set is touched only for final reporting.
2. Row-wise feature engineering (`features.engineer`) is stateless, so it cannot leak.
3. Anything that *learns* from data (StandardScaler, OneHotEncoder, SMOTE, feature selection, PCA, calibration, decision threshold) is fitted **inside cross-validation folds / on the training set only**.
4. Hyper-parameters and the decision threshold are chosen with CV / out-of-fold predictions on the **training** data.

**Engineered features** (all justified by the EDA): `TotalPages`, `TotalDuration`, `AvgTimePerPage`, `ProductShare` (focus on products), `ProductTimePerPage` (reading depth), `BounceExitGap`, log-transforms of skewed durations/`PageValues`, and flags `HasPageValue`, `IsNewVisitor`, `IsPeakSeason` (Oct-Dec), `NearSpecialDay`, `SingleProductPage`.
""")

code("""
X = df[F.RAW_COLUMNS]; y = df["Revenue"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RS)
print(f"train={X_train.shape}  test={X_test.shape}  | purchase rate train={y_train.mean():.3%}  test={y_test.mean():.3%}")
E = F.engineer(X_train)
eng_corr = E[F.ENGINEERED_NUMERIC + F.ENGINEERED_BINARY].assign(Revenue=y_train.values).corr()["Revenue"].drop("Revenue").sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
eng_corr.plot.barh(color=["#d6804a" if v > 0 else "#6c8ebf" for v in eng_corr], ax=ax)
ax.set_title("V14. Correlation of engineered features with Revenue (train set)"); ax.set_xlabel("Pearson r")
save("v14_engineered_corr")
print("Total input columns to the model after encoding:", F.make_pipeline(LogisticRegression()).fit(X_train, y_train)[:-1].transform(X_train).shape[1])
""")

code("""
# Cross-validation helpers
cv5 = StratifiedKFold(5, shuffle=True, random_state=RS)
cv3 = StratifiedKFold(3, shuffle=True, random_state=RS)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1", "precision": "precision", "recall": "recall"}
POS_RATIO = float((y_train == 0).sum() / (y_train == 1).sum())
print("negative:positive ratio in train = %.2f" % POS_RATIO)

def cv_report(name, est, cv=cv5, X=X_train, y=y_train):
    t = time.time()
    r = cross_validate(est, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    out = {"model": name}
    for k in SCORING: out[k] = r[f"test_{k}"].mean(); out[k + "_std"] = r[f"test_{k}"].std()
    out["fit_time_s"] = time.time() - t
    return out
""")

md("""
## 5. Data-Mining Algorithms

We compare **six** approaches, from trivial baselines to boosted ensembles:

| Model | Role / justification |
|---|---|
| Dummy (stratified random) | floor: what a model with no information scores |
| Logistic Regression | strong, interpretable linear baseline (needs scaling → handled in the pipeline) |
| Decision Tree (depth 5) | transparent rule-based model, shows interaction structure |
| Random Forest | bagging ensemble, robust to outliers/skew, few assumptions |
| XGBoost | gradient boosting, state-of-the-art on tabular data, built-in regularisation |
| LightGBM | histogram-based gradient boosting, fast, good with sparse one-hot features |
""")

code("""
base_models = {
    "Dummy (stratified)": DummyClassifier(strategy="stratified", random_state=RS),
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "Decision Tree (d=5)": DecisionTreeClassifier(max_depth=5, random_state=RS),
    "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=RS),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, eval_metric="logloss", n_jobs=1, random_state=RS),
    "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, n_jobs=1, random_state=RS, verbose=-1),
}
baseline_rows = [cv_report(n, F.make_pipeline(m)) for n, m in base_models.items()]
baseline_cv = pd.DataFrame(baseline_rows).set_index("model")
baseline_cv[["roc_auc", "pr_auc", "f1", "precision", "recall", "fit_time_s"]].round(3).sort_values("pr_auc", ascending=False)
""")

md("""
### 5.1 Handling class imbalance (compared inside CV)
Three strategies on four models: **none**, **cost-sensitive learning** (`class_weight` / `scale_pos_weight`) and **SMOTE** (applied *after* preprocessing and *only on the training part of each fold* through an `imblearn` pipeline).
""")

code("""
def smote_pipeline(est):
    return ImbPipeline([("engineer", F.make_pipeline(est).steps[0][1]), ("prep", F.make_preprocessor()),
                        ("smote", SMOTE(random_state=RS)), ("clf", est)])
def weighted(name):
    if name == "Logistic Regression": return LogisticRegression(max_iter=3000, class_weight="balanced")
    if name == "Random Forest": return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=RS, class_weight="balanced_subsample")
    if name == "XGBoost": return XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, eval_metric="logloss", n_jobs=1, random_state=RS, scale_pos_weight=POS_RATIO)
    if name == "LightGBM": return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, n_jobs=1, random_state=RS, verbose=-1, scale_pos_weight=POS_RATIO)
from sklearn.base import clone
rows = []
for name in ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]:
    rows.append({**cv_report(name, F.make_pipeline(clone(base_models[name])), cv=cv3), "strategy": "none"})
    rows.append({**cv_report(name, F.make_pipeline(weighted(name)), cv=cv3), "strategy": "class weights"})
    rows.append({**cv_report(name, smote_pipeline(clone(base_models[name])), cv=cv3), "strategy": "SMOTE"})
imb = pd.DataFrame(rows).set_index(["model", "strategy"])[["pr_auc", "roc_auc", "f1", "precision", "recall"]].round(3)
imb
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
imb["pr_auc"].unstack().plot.bar(ax=ax[0], rot=15); ax[0].set_title("V15a. PR-AUC by imbalance strategy (3-fold CV)"); ax[0].set_ylim(0.5, 0.8)
imb["recall"].unstack().plot.bar(ax=ax[1], rot=15); ax[1].set_title("V15b. Recall at the default 0.5 threshold"); ax[1].set_ylabel("recall")
save("v15_imbalance_strategies")
""")

md("""
### 5.2 Hyper-parameter tuning
`RandomizedSearchCV` (3-fold stratified CV on the **training set**, objective = **PR-AUC / average precision**, the metric that best reflects the minority class). The imbalance strategy (`class_weight` / `scale_pos_weight`) is itself a searched hyper-parameter.
""")

code("""
from scipy.stats import loguniform, randint, uniform
spaces = {
 "Logistic Regression": (LogisticRegression(max_iter=3000),
    {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": [None, "balanced"]}, 10),
 "Decision Tree": (DecisionTreeClassifier(random_state=RS),
    {"clf__max_depth": randint(3, 9), "clf__min_samples_leaf": randint(5, 60), "clf__class_weight": [None, "balanced"]}, 10),
 "Random Forest": (RandomForestClassifier(n_jobs=1, random_state=RS),
    {"clf__n_estimators": [200, 300, 400], "clf__max_depth": [6, 8, 12, None], "clf__min_samples_leaf": [1, 3, 5, 10],
     "clf__max_features": ["sqrt", 0.3, 0.5], "clf__class_weight": [None, "balanced_subsample"]}, 10),
 "XGBoost": (XGBClassifier(eval_metric="logloss", n_jobs=1, random_state=RS),
    {"clf__n_estimators": randint(150, 450), "clf__learning_rate": loguniform(0.01, 0.15), "clf__max_depth": randint(2, 6),
     "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 10),
     "clf__reg_lambda": loguniform(1, 20), "clf__scale_pos_weight": [1, 2.3, POS_RATIO]}, 14),
 "LightGBM": (LGBMClassifier(subsample_freq=1, n_jobs=1, random_state=RS, verbose=-1),
    {"clf__n_estimators": randint(150, 450), "clf__learning_rate": loguniform(0.01, 0.15), "clf__num_leaves": randint(6, 40),
     "clf__min_child_samples": randint(10, 60), "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
     "clf__reg_lambda": loguniform(1, 20), "clf__scale_pos_weight": [1, 2.3, POS_RATIO]}, 14),
}
tuned, search_rows = {}, []
for name, (est, space, n_iter) in spaces.items():
    t = time.time()
    s = RandomizedSearchCV(F.make_pipeline(est), space, n_iter=n_iter, scoring="average_precision", cv=cv3, random_state=RS, n_jobs=1, refit=True)
    s.fit(X_train, y_train)
    tuned[name] = s.best_estimator_
    search_rows.append({"model": name, "cv_pr_auc (tuned)": s.best_score_, "time_s": time.time() - t,
                        "best_params": {k.replace("clf__", ""): (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}})
    print(f"{name:20s} CV PR-AUC={s.best_score_:.4f}  ({time.time()-t:.0f}s)")
search_df = pd.DataFrame(search_rows).set_index("model"); search_df
""")

md("""
### 5.3 Decision threshold
Models output probabilities; the default 0.5 cut-off is rarely optimal for a 16 % minority class. For each tuned model we obtain **out-of-fold** probabilities on the training set (5-fold) and choose the threshold that maximises **F1** – no test data involved.
""")

code("""
oof, thr = {}, {}
grid = np.linspace(0.05, 0.9, 86)
for name, pipe in tuned.items():
    oof[name] = cross_val_predict(clone(pipe), X_train, y_train, cv=cv5, method="predict_proba", n_jobs=1)[:, 1]
    f1s = [f1_score(y_train, oof[name] >= g) for g in grid]
    thr[name] = float(grid[int(np.argmax(f1s))])
print({k: round(v, 2) for k, v in thr.items()})
""")

md("""
## 6. Evaluation on the untouched test set
Metrics: ROC-AUC, PR-AUC (average precision), precision, recall, F1 at the tuned threshold, and the **false-alarm rate** (= false-positive rate: share of non-buyers flagged as buyers). Models are ranked by **cross-validated PR-AUC from training** (not by test score) to avoid selecting on the test set.
""")

code("""
def test_metrics(name, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {"model": name, "ROC-AUC": roc_auc_score(y_test, proba), "PR-AUC": average_precision_score(y_test, proba),
            "threshold": threshold, "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred), "false-alarm rate": fp / (fp + tn), "TP": tp, "FP": fp, "FN": fn, "TN": tn}
test_proba = {n: p.predict_proba(X_test)[:, 1] for n, p in tuned.items()}
rows = [test_metrics("Dummy (stratified)", DummyClassifier(strategy="stratified", random_state=RS).fit(X_train, y_train).predict_proba(X_test)[:, 1], 0.5)]
rows += [test_metrics(n, test_proba[n], thr[n]) for n in tuned]
results = pd.DataFrame(rows).set_index("model").join(search_df[["cv_pr_auc (tuned)"]])
results.sort_values("PR-AUC", ascending=False).round(3)
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
for n in tuned:
    fpr, tpr, _ = roc_curve(y_test, test_proba[n]); ax[0].plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(y_test, test_proba[n]):.3f})")
    p, r, _ = precision_recall_curve(y_test, test_proba[n]); ax[1].plot(r, p, label=f"{n} (AP={average_precision_score(y_test, test_proba[n]):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("False-positive rate"); ax[0].set_ylabel("True-positive rate"); ax[0].set_title("V16a. ROC curves (test set)"); ax[0].legend(loc="lower right")
ax[1].axhline(y_test.mean(), color="k", ls="--", lw=1, label="no-skill"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("V16b. Precision-Recall curves (test set)"); ax[1].legend(loc="upper right")
save("v16_roc_pr")
""")

code("""
# Final model choice: best CROSS-VALIDATED PR-AUC on the training set (no test peeking)
final_name = search_df["cv_pr_auc (tuned)"].idxmax()
print("Selected model:", final_name, "| tuned threshold =", round(thr[final_name], 2))
print(search_df.loc[final_name, "best_params"])
""")

md("""
### 6.1 Probability calibration
The app shows a *purchase probability*, so probabilities must be trustworthy. Class weighting inflates raw probabilities, so we wrap the selected pipeline in `CalibratedClassifierCV` (sigmoid, 5-fold, fitted on the training set only), re-derive the threshold from out-of-fold calibrated predictions and compare Brier scores.
""")

code("""
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
raw_final = tuned[final_name]
cal_final = CalibratedClassifierCV(clone(raw_final), method="sigmoid", cv=5).fit(X_train, y_train)
oof_cal = cross_val_predict(CalibratedClassifierCV(clone(raw_final), method="sigmoid", cv=5), X_train, y_train, cv=cv5, method="predict_proba", n_jobs=1)[:, 1]
thr_cal = float(grid[int(np.argmax([f1_score(y_train, oof_cal >= g) for g in grid]))])
p_raw, p_cal = test_proba[final_name], cal_final.predict_proba(X_test)[:, 1]
print(f"Brier score  raw={brier_score_loss(y_test, p_raw):.4f}   calibrated={brier_score_loss(y_test, p_cal):.4f}")
print(f"PR-AUC       raw={average_precision_score(y_test, p_raw):.4f}   calibrated={average_precision_score(y_test, p_cal):.4f}")
print(f"Threshold    raw={thr[final_name]:.2f}   calibrated={thr_cal:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for lab, p in [("raw", p_raw), ("calibrated", p_cal)]:
    fr, mp = calibration_curve(y_test, p, n_bins=10, strategy="quantile"); ax[0].plot(mp, fr, "o-", label=lab)
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_xlabel("Mean predicted probability"); ax[0].set_ylabel("Observed purchase rate"); ax[0].set_title("V17a. Reliability diagram (test)"); ax[0].legend()
ax[1].hist(p_cal[y_test == 0], bins=40, alpha=.7, label="No purchase", color=PALETTE[0]); ax[1].hist(p_cal[y_test == 1], bins=40, alpha=.7, label="Purchase", color=PALETTE[1])
ax[1].axvline(thr_cal, color="k", ls="--", label=f"threshold={thr_cal:.2f}"); ax[1].set_yscale("log"); ax[1].set_xlabel("Predicted purchase probability"); ax[1].set_title("V17b. Score distribution by true class"); ax[1].legend()
save("v17_calibration")
""")

code("""
# Deployment model = calibrated final pipeline @ threshold learned from OOF predictions
THRESHOLD = thr_cal
final_metrics = test_metrics(f"{final_name} (calibrated)", p_cal, THRESHOLD)
pred = (p_cal >= THRESHOLD).astype(int)
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[0], xticklabels=["No purchase", "Purchase"], yticklabels=["No purchase", "Purchase"])
ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Actual"); ax[0].set_title(f"V18a. Confusion matrix @ threshold {THRESHOLD:.2f}")
sns.heatmap(cm / cm.sum(1, keepdims=True), annot=True, fmt=".1%", cmap="Oranges", cbar=False, ax=ax[1], xticklabels=["No purchase", "Purchase"], yticklabels=["No purchase", "Purchase"])
ax[1].set_xlabel("Predicted"); ax[1].set_title("V18b. Row-normalised (recall / specificity)")
save("v18_confusion")
pd.Series({k: (round(v, 3) if isinstance(v, float) else int(v)) for k, v in final_metrics.items() if k != "model"})
""")

code("""
# Threshold trade-off (out-of-fold, training data)
pp, rr, tt = precision_recall_curve(y_train, oof_cal)
ff = 2 * pp * rr / (pp + rr + 1e-9)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(tt, pp[:-1], label="precision"); ax.plot(tt, rr[:-1], label="recall"); ax.plot(tt, ff[:-1], label="F1", lw=2.5)
ax.axvline(THRESHOLD, color="k", ls="--", label=f"chosen = {THRESHOLD:.2f}"); ax.set_xlabel("Decision threshold"); ax.set_title("V19. Precision / recall / F1 versus threshold (out-of-fold)"); ax.legend()
save("v19_threshold")
""")

md("""
### 6.2 Error analysis
Who does the model miss (false negatives) and whom does it wrongly flag (false positives)?
""")

code("""
T = X_test.copy(); T["y"] = y_test.values; T["proba"] = p_cal; T["pred"] = pred
T["outcome"] = np.select([(T.y == 1) & (T.pred == 1), (T.y == 0) & (T.pred == 1), (T.y == 1) & (T.pred == 0)], ["TP", "FP", "FN"], "TN")
print(T.outcome.value_counts().to_string())
cols = ["PageValues", "ProductRelated", "ProductRelated_Duration", "ExitRates", "BounceRates", "Administrative"]
print("\\nMean feature values by outcome:"); print(T.groupby("outcome")[cols + ["proba"]].mean().round(3).to_string())
T["has_pv"] = np.where(T.PageValues > 0, "PageValues > 0", "PageValues = 0")
seg_err = T.groupby("has_pv").apply(lambda g: pd.Series({"sessions": len(g), "buyers": int(g.y.sum()), "recall": recall_score(g.y, g.pred) if g.y.sum() else np.nan,
                                                        "precision": precision_score(g.y, g.pred) if g.pred.sum() else np.nan}))
print("\\nError by PageValues group:"); print(seg_err.round(3).to_string())
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
e = T.groupby("Month").apply(lambda g: pd.Series({"FN rate (of buyers)": (g.outcome == "FN").sum() / max(g.y.sum(), 1), "FP rate (of non-buyers)": (g.outcome == "FP").sum() / max((g.y == 0).sum(), 1)}))
e.reindex([m for m in F.MONTH_ORDER if m in e.index]).plot.bar(ax=ax[0], rot=0); ax[0].set_title("V20a. Error rates by month"); ax[0].legend(fontsize=8)
e2 = T.groupby("VisitorType").apply(lambda g: pd.Series({"FN rate": (g.outcome == "FN").sum() / max(g.y.sum(), 1), "FP rate": (g.outcome == "FP").sum() / max((g.y == 0).sum(), 1)}))
e2.plot.bar(ax=ax[1], rot=10); ax[1].set_title("V20b. Error rates by visitor type")
sns.boxplot(data=T, x="outcome", y="proba", order=["TN", "FP", "FN", "TP"], ax=ax[2], palette="Set2"); ax[2].set_title("V20c. Predicted probability by outcome")
save("v20_errors")
""")

md("## 7. Feature Importance, Feature Selection & Ablation")

code("""
from sklearn.inspection import permutation_importance
pi = permutation_importance(cal_final, X_test, y_test, scoring="average_precision", n_repeats=8, random_state=RS, n_jobs=1)
imp = pd.DataFrame({"feature": F.RAW_COLUMNS, "mean": pi.importances_mean, "std": pi.importances_std}).sort_values("mean")
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
ax[0].barh(imp.feature, imp["mean"], xerr=imp["std"], color="#6c8ebf"); ax[0].set_xlabel("Drop in PR-AUC when the feature is shuffled"); ax[0].set_title("V21a. Permutation importance (raw inputs, test set)")
# model-native importance at the engineered level
clf = raw_final.named_steps["clf"]; names = raw_final.named_steps["prep"].get_feature_names_out()
vals = np.abs(clf.coef_[0]) if hasattr(clf, "coef_") else clf.feature_importances_
nat = pd.Series(vals, index=names).sort_values(ascending=False).head(15)[::-1]
ax[1].barh(nat.index, nat.values, color="#d6804a"); ax[1].set_title(f"V21b. {final_name}: native importance (top 15 encoded features)")
save("v21_importance")
print(imp.sort_values("mean", ascending=False).round(4).head(8).to_string(index=False))
""")

code("""
# Feature-selection / reduction / ablation experiments with the selected algorithm and its tuned hyper-parameters
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
from sklearn.decomposition import PCA
best_clf = lambda: clone(raw_final.named_steps["clf"])
def with_step(step_name, step):
    base = F.make_pipeline(best_clf())
    return Pipeline(base.steps[:-1] + [(step_name, step), ("clf", best_clf())])
ENG = F.ENGINEERED_NUMERIC + F.ENGINEERED_BINARY
PV = ["PageValues", "LogPageValues", "HasPageValue"]
variants = {
    "A. Raw features only (no engineering)": F.make_pipeline(best_clf(), drop_features=ENG),
    "B. Full: raw + engineered (deployed set)": F.make_pipeline(best_clf()),
    "C. Full without PageValues family": F.make_pipeline(best_clf(), drop_features=PV),
    "D. SelectKBest mutual-info k=20": with_step("select", SelectKBest(mutual_info_classif, k=20)),
    "E. SelectKBest mutual-info k=40": with_step("select", SelectKBest(mutual_info_classif, k=40)),
    "F. SelectFromModel (RF importance >= median)": with_step("select", SelectFromModel(RandomForestClassifier(n_estimators=150, random_state=RS, n_jobs=1), threshold="median")),
    "G. L1-logistic selection": with_step("select", SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.1), threshold=1e-6)),
    "H. PCA (95% variance) on encoded features": with_step("pca", PCA(n_components=0.95, random_state=RS)),
}
fs_rows = []
for n, p in variants.items():
    r = cv_report(n, p, cv=cv5)
    pf = clone(p).fit(X_train, y_train); pt = pf.predict_proba(X_test)[:, 1]
    n_feat = pf[:-1].transform(X_train.head(5)).shape[1]
    fs_rows.append({"variant": n, "n_features": n_feat, "CV PR-AUC": r["pr_auc"], "CV ROC-AUC": r["roc_auc"], "test PR-AUC": average_precision_score(y_test, pt), "test ROC-AUC": roc_auc_score(y_test, pt)})
fs = pd.DataFrame(fs_rows).set_index("variant"); fs.round(3)
""")

code("""
fig, ax = plt.subplots(figsize=(10, 4.5))
fs[["CV PR-AUC", "test PR-AUC"]].plot.barh(ax=ax); ax.set_xlim(0.4, 0.8); ax.invert_yaxis()
ax.set_title("V22. Feature-set comparison (selected algorithm, tuned parameters)")
save("v22_feature_selection")
""")

md("## 8. Session Segmentation with K-Means")
code("""
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.decomposition import PCA
C_train = F.cluster_frame(X_train); sc = StandardScaler().fit(C_train); Z_train = sc.transform(C_train)
rows = []
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=RS).fit(Z_train)
    rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z_train, km.labels_, sample_size=4000, random_state=RS),
                 "davies_bouldin": davies_bouldin_score(Z_train, km.labels_), "calinski_harabasz": calinski_harabasz_score(Z_train, km.labels_)})
ksel = pd.DataFrame(rows).set_index("k")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(ksel.index, ksel.inertia, "o-"); ax[0].set_title("V23a. Elbow (inertia)"); ax[0].set_xlabel("k")
ax[1].plot(ksel.index, ksel.silhouette, "o-", color="#d6804a"); ax[1].set_title("V23b. Silhouette (higher = better)"); ax[1].set_xlabel("k")
ax[2].plot(ksel.index, ksel.davies_bouldin, "o-", color="#8fb996"); ax[2].set_title("V23c. Davies-Bouldin (lower = better)"); ax[2].set_xlabel("k")
save("v23_k_selection")
ksel.round(3)
""")
code("""
K = 5   # chosen k (see interpretation above)
km = KMeans(K, n_init=20, random_state=RS).fit(Z_train)
# stability: agreement between runs with different seeds
ari = [adjusted_rand_score(km.labels_, KMeans(K, n_init=10, random_state=s).fit(Z_train).labels_) for s in range(1, 6)]
# agreement with an alternative algorithm (Ward hierarchical clustering on a 3,000-session sample)
idx = np.random.RandomState(RS).choice(len(Z_train), 3000, replace=False)
hc = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Z_train[idx])
print("Seed stability (ARI, mean of 5 re-runs): %.3f" % np.mean(ari))
print("Agreement K-Means vs Ward hierarchical (ARI): %.3f" % adjusted_rand_score(km.labels_[idx], hc))
print("Silhouette K-Means: %.3f | Ward on same sample: %.3f" % (silhouette_score(Z_train, km.labels_, sample_size=4000, random_state=RS), silhouette_score(Z_train[idx], hc)))
""")
code("""
seg_pipe = Pipeline([("features", __import__("sklearn.preprocessing", fromlist=["FunctionTransformer"]).FunctionTransformer(F.cluster_frame)), ("scale", StandardScaler()), ("kmeans", KMeans(K, n_init=20, random_state=RS))]).fit(X_train)
all_seg = pd.Series(seg_pipe.predict(X), index=X.index, name="segment")
prof = X.assign(segment=all_seg, Revenue=y).groupby("segment").agg(
    sessions=("Revenue", "size"), conversion=("Revenue", "mean"), product_pages=("ProductRelated", "median"), product_seconds=("ProductRelated_Duration", "median"),
    bounce=("BounceRates", "median"), exit_rate=("ExitRates", "median"), page_values=("PageValues", "mean"), pct_new_visitors=("VisitorType", lambda s: (s == "New_Visitor").mean()))
prof["share"] = prof.sessions / prof.sessions.sum()
prof.round(3)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
Zall = seg_pipe[:-1].transform(X); pca = PCA(2, random_state=RS).fit(Zall); P = pca.transform(Zall)
sub = np.random.RandomState(RS).choice(len(P), 5000, replace=False)
sc_ = ax[0].scatter(P[sub, 0], P[sub, 1], c=all_seg.values[sub], cmap="Set2", s=10, alpha=.7); ax[0].set_title(f"V24a. Segments in PCA space ({pca.explained_variance_ratio_.sum():.0%} variance)"); ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend(*sc_.legend_elements(), title="segment")
cent = pd.DataFrame(seg_pipe.named_steps["kmeans"].cluster_centers_, columns=F.CLUSTER_FEATURES)
sns.heatmap(cent, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax[1]); ax[1].set_title("V24b. Segment centroids (z-scores)"); ax[1].set_ylabel("segment")
ax[2].bar(prof.index.astype(str), prof.conversion * 100, color="#d6804a")
for i, (c, s) in enumerate(zip(prof.conversion, prof.share)): ax[2].text(i, c * 100, f"{c:.1%}\\n({s:.0%} of traffic)", ha="center", va="bottom", fontsize=9)
ax[2].axhline(y.mean() * 100, color="k", ls="--"); ax[2].set_title("V24c. Conversion rate per segment"); ax[2].set_ylabel("%"); ax[2].set_xlabel("segment"); ax[2].set_ylim(0, prof.conversion.max() * 135)
save("v24_segments")
""")
