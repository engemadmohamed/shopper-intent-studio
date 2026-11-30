CELLS3 = []
def md(s): CELLS3.append(("md", s.strip("\n")))
def code(s): CELLS3.append(("code", s.strip("\n")))

code("""
# Segment names (assigned after inspecting the profile table above)
SEGMENT_NAMES = __SEGMENT_NAMES__
SEGMENT_DESC = __SEGMENT_DESC__
prof_named = prof.copy(); prof_named["name"] = [SEGMENT_NAMES[i] for i in prof_named.index]
prof_named.round(3)
""")

md("## 11. Export artifacts for the deployed application")
code("""
import sklearn, xgboost, lightgbm
def js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.ndarray,)): return o.tolist()
    return str(o)
joblib.dump(cal_final, "models/purchase_model.joblib", compress=3)
joblib.dump(seg_pipe, "models/segment_model.joblib", compress=3)
X_test.assign(Revenue=y_test.values).to_csv("models/test_set.csv", index=False)
cats = {c: X[c].astype(str).value_counts().index.tolist() for c in F.RAW_CATEGORICAL}
nums = {c: {"min": float(X[c].min()), "median": float(X[c].median()), "mean": float(X[c].mean()), "p95": float(X[c].quantile(.95)), "p99": float(X[c].quantile(.99)), "max": float(X[c].max())} for c in F.RAW_NUMERIC}
meta = {
  "model_name": final_name, "threshold": THRESHOLD, "test_metrics": final_metrics, "best_params": search_df.loc[final_name, "best_params"],
  "all_models_test": results.reset_index().to_dict("records"), "feature_sets": fs.reset_index().to_dict("records"),
  "permutation_importance": imp.sort_values("mean", ascending=False).to_dict("records"),
  "segments": {"k": K, "names": SEGMENT_NAMES, "descriptions": SEGMENT_DESC, "profile": prof.reset_index().to_dict("records"),
               "silhouette": float(ksel.loc[K, "silhouette"]), "seed_ari": float(np.mean(ari))},
  "categories": cats, "numeric_stats": nums, "train_purchase_rate": float(y_train.mean()), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
  "months_in_data": [m for m in F.MONTH_ORDER if m in X.Month.unique()],
  "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__},
}
json.dump(meta, open("models/meta.json", "w"), indent=2, default=js)
# round-trip sanity check: reload from disk and verify identical predictions on the test set
chk = joblib.load("models/purchase_model.joblib").predict_proba(X_test)[:, 1]
print("Reloaded model reproduces test predictions:", np.allclose(chk, p_cal))
print(sorted(os.listdir("models")))
""")
