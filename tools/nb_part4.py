# Markdown cells inserted AFTER the first code cell containing the marker; plus final sections appended.
INSERTS = []
def after(marker, text): INSERTS.append((marker, text.strip("\n")))
FINAL = []

after("baseline_rows = [cv_report", """
**Baseline interpretation (5-fold CV on the training set).** The dummy model scores a PR-AUC of 0.157, which is just the purchase rate, so it is the floor. A plain **logistic regression is already a strong baseline** (PR-AUC 0.692, ROC-AUC 0.915). Tree ensembles add roughly +0.05 PR-AUC (LightGBM 0.751, Random Forest 0.743, XGBoost 0.737), and the depth-5 decision tree (0.676) shows that a handful of rules already captures much of the signal. The remaining headroom is modest, which already hints that the feature set, not the algorithm, is the limiting factor.
""")
after('imb["recall"].unstack()', """
**Imbalance interpretation.** Ranking quality (PR-AUC / ROC-AUC) is almost unaffected by the strategy: for the boosted models none / class-weights / SMOTE differ by ≤0.01 PR-AUC, and *no resampling* is slightly better than SMOTE (LightGBM 0.744 vs 0.741 vs 0.737). For logistic regression, weighting even lowers PR-AUC (0.688 → 0.661). What the strategies really change is the **operating point**: class weights/SMOTE raise recall from ≈0.60 to ≈0.80 but cut precision from ≈0.73 to ≈0.57. Because a tuned decision threshold gives the same trade-off *without* distorting the data or the probabilities, SMOTE brings no benefit here; we keep mild class weighting only as a tuned hyper-parameter and set the threshold explicitly.
""")
after("search_df = pd.DataFrame(search_rows)", """
**Tuning interpretation.** Tuned **XGBoost** has the best cross-validated PR-AUC (0.753; shallow trees `max_depth=5`, slow `learning_rate≈0.018`, 310 trees, `scale_pos_weight=2.3`). Random Forest (0.750) and LightGBM (0.750) are within 0.003, i.e. well inside fold-to-fold noise, so the three ensembles are statistically indistinguishable. Tuning improved the default models by at most ≈0.02 PR-AUC, so the defaults were already close to the ceiling for this feature set. Logistic regression (0.690) and the tuned tree (0.707) remain clearly behind.
""")
after("results = pd.DataFrame(rows).set_index", """
**Test-set interpretation.** All tuned models beat the dummy by a wide margin (PR-AUC 0.70–0.76 vs 0.16). **XGBoost** is best (ROC-AUC 0.938, PR-AUC 0.756, F1 0.684) and the ranking agrees with the CV-based choice, which is reassuring (no selection on the test set). The three ensembles are practically tied (PR-AUC 0.753–0.756); logistic regression is only ≈0.035 PR-AUC behind, so most of the signal is almost linear in `PageValues` and the exit/bounce rates.
""")
after("fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))\nfor lab, p in", """
**Calibration interpretation.** Cost-sensitive weighting inflated the raw probabilities. Sigmoid calibration lowers the Brier score (0.0747 → 0.0698) while leaving the ranking untouched (PR-AUC 0.7564 → 0.7556), and the optimal F1 threshold moves from 0.47 to **0.26**. The deployed application therefore shows *calibrated* probabilities: "30 %" really means roughly 3 in 10 such sessions purchase.
""")
after("pd.Series({k: (round(v, 3) if isinstance(v, float)", """
**Confusion-matrix interpretation.** At the chosen threshold (0.26) the deployed model finds **290 of 382 buyers (recall 0.76)** with **precision 0.63** and a **false-alarm rate of 8.2 %** (168 of 2,059 non-buyers flagged). Of every 100 sessions flagged as likely buyers about 63 really buy, against a 15.6 % base rate, i.e. a ≈4× lift. The threshold is a business knob: lowering it finds more buyers at the cost of more false alarms (V19).
""")
after("seg_err = T.groupby", """
**Error-analysis interpretation.** The errors are concentrated in one place. For sessions with `PageValues = 0` the model finds only **9.7 % of the buyers** (72 buyers among 1,898 sessions), whereas for `PageValues > 0` recall is **91.3 %**. **False negatives** are engaged browsers (mean 54 product pages, ≈2,100 s) but with almost no page value (2.3 vs 34.8 for true positives) and a low predicted probability (0.11): they buy without touching the pages that generate page value, so nothing in the available features distinguishes them from window-shoppers. **False positives** have high page value (≈21), long sessions and low exit rates: sessions that look exactly like buyers but did not complete, i.e. probable **abandoned carts**, which is the most valuable group for remarketing. See V20 for the error rates by month and visitor type.
""")
after("from sklearn.inspection import permutation_importance", """
**Importance interpretation.** `PageValues` dominates: shuffling it drops PR-AUC by **0.546**, more than 10× any other feature (`Month` 0.048, `ExitRates` 0.042, `ProductRelated` 0.021, `Administrative` 0.020). Browser, OS, region and traffic-type identifiers contribute almost nothing once behaviour is known. The model-native importance on the encoded features (V21b) tells the same story.
""")
after("ENG = F.ENGINEERED_NUMERIC", """
**Feature-set interpretation.**
* **Feature engineering gave no measurable gain for the boosted model**: CV PR-AUC 0.756 (raw + engineered) vs 0.754 (raw only), test 0.756 vs 0.758. Trees already learn ratios and log-like effects themselves. We keep the engineered set because it helps the linear baseline and interpretability, but we report honestly that it is not a driver of accuracy.
* **Removing the PageValues family collapses performance**: CV PR-AUC falls from 0.756 to **0.383** (ROC-AUC 0.78). Predicting purchases from pure browsing behaviour is genuinely hard, and `PageValues` acts as a near-outcome signal (see limitations).
* **Feature selection works as a compression**: the 24 L1-selected features or the 40 RF-selected features match the full 80 (CV PR-AUC 0.749 / 0.755 vs 0.756); mutual-information k=20 loses ≈0.01 and **PCA** (28 components) is worse (0.721) and removes interpretability.
""")
after("ksel.round(3)", """
**Choosing k.** `k=2` has the highest silhouette (0.599) but merely separates the ≈6 % single-page bounce sessions from everything else, which is too coarse to act on. Among `k≥3`, **k=5 has the best Calinski-Harabasz (6,987) and Davies-Bouldin (0.865) scores and a silhouette (0.372) that essentially ties with k=3 (0.374)**, while giving one more business-relevant group (new-visitor explorers). We therefore use **k=5** on six behavioural features (log product pages, log total duration, bounce, exit, log page value, product share), standardised, with `n_init=20`. The target is *not* used for clustering; conversion is only used afterwards to profile the segments.
""")
after("print(\"Silhouette K-Means", """
**Cluster-quality interpretation.** K-Means is extremely stable (mean ARI **0.99** across seeds). The agreement with Ward hierarchical clustering on a 3,000-session sample is moderate-to-good (ARI **0.66**) and the silhouette is similar (K-Means 0.372 vs Ward 0.323), so the two algorithms find broadly the same structure. A silhouette of ≈0.37 means the segments are real but overlapping (behaviour is a continuum), which is typical for session data.
""")
after("prof.round(3)", """
**Segment interpretation (names are our labels).**

| Seg. | Name | Share | Conversion | Profile |
|---|---|---|---|---|
| 2 | **High-Intent Buyers** | 19 % | **59.5 %** | ≈33 product pages, ≈1,280 s, mean `PageValues` ≈30, lowest exit rate |
| 4 | **New-Visitor Explorers** | 11 % | 8.2 % | short sessions (≈8 product pages) spent mostly on **non-product (account/info) pages** (lowest product share, z≈-2.1), **37 % new visitors**, some page value |
| 0 | **Engaged Browsers** | 39 % | 7.3 % | long sessions (≈33 pages, ≈1,210 s) but almost no page value: comparing / researching |
| 3 | **Light Window-Shoppers** | 25 % | 1.8 % | very short (≈7 pages, ≈177 s), few clicks |
| 1 | **Bouncers** | 6 % | 0.4 % | single page, 0 s, bounce = exit = 20 % |

The segmentation separates conversion rates from 0.4 % to 59.5 % (a 150× spread) without ever seeing the target. The biggest **opportunity** is the 39 % of traffic that behaves like buyers in effort but not in outcome (*Engaged Browsers*).
""")

FINAL_MD = """
## 9. Key Insights (evidence-based and actionable)

1. **Page value is the single strongest purchase signal.** Sessions that touched a page with positive `PageValues` convert at 56 % vs 4 % (V6); shuffling it removes 0.55 PR-AUC, 10× any other feature (V21). *Action:* trigger live "high-intent" actions (assist chat, free-shipping nudge) as soon as a session reaches a value page.
2. **Without page value, purchase prediction is hard.** Dropping it takes CV PR-AUC from 0.756 to 0.383 (Section 7). *Action:* for early-session personalisation, build a separate "pre-checkout" model on behaviour only and set expectations accordingly.
3. **Seasonality does not follow traffic.** November converts at ≈25 % with ≈3.0k sessions, whereas May is the busiest month (≈3.3k sessions) but converts at only 11 % and February at 1.7 % (V4). *Action:* concentrate promotions and stock in Oct-Nov; use May traffic for audience building/remarketing rather than expecting sales.
4. **New visitors convert more than returning ones (25 % vs 14 %)** although returning visitors are 86 % of traffic (V5). *Action:* improve landing pages and first-purchase incentives for new visitors; give returning browsers a reason to decide (comparison tools, reminders).
5. **Traffic sources differ 4-5× in quality.** Sources 8, 20, 2, 5, 10 convert at ≈20-28 % while the large sources 1, 3, 13 convert at 6-11 % (V10). *Action:* reallocate acquisition budget toward high-converting sources; audit the landing pages of high-volume low-converting ones.
6. **Five behavioural segments separate conversion from 0.4 % to 59.5 %** without using the label (V24). *Action:* *Engaged Browsers* (39 % of traffic, 7.3 % conversion) are the largest remarketing opportunity; *Bouncers* (6 %) need technical/landing-page checks.
7. **Most model errors are "silent buyers" and "abandoned carts".** With `PageValues = 0` the model finds only 9.7 % of buyers, whereas high-page-value sessions that did not buy are likely abandoned carts (Section 6.2). *Action:* target high-score non-buyers with cart-recovery messages (the model's FP group is exactly that audience).
8. **Operating point is a business decision.** At threshold 0.26 the model catches 76 % of buyers with 63 % precision and an 8 % false-alarm rate; a lower threshold trades precision for reach (V19). *Action:* choose the threshold from the cost of an intervention vs the margin of a recovered sale.

## 10. Limitations and Future Work

### 10.1 Limitations
1. **Target-proximal feature (dataset).** `PageValues` is computed from pages on the path to the transaction, so it partly encodes the outcome. It is available only late in a session, which inflates offline scores for "early" prediction (PR-AUC 0.76 with it, 0.38 without).
2. **Small, single-site, single-year snapshot (dataset).** 12,205 unique sessions from one year; January and April are missing, only 1,908 purchases, and no user history, product, price, cart or device-level features. Month effects cannot be separated from one-off campaigns, and results may not transfer to another shop.
3. **Evaluation is a single random split + CV (evaluation).** Sessions are treated as i.i.d. in a random split, whereas production would predict *future* sessions (temporal drift). Differences between the three ensembles (≤0.003 PR-AUC) are within noise, so "XGBoost is best" is not a statistically strong claim.
4. **Feature engineering did not help trees and clustering is moderate (methods).** Silhouette ≈0.37 shows overlapping segments; K-Means assumes spherical clusters of standardised log-features, and the segments include `PageValues`, so they partly re-encode the outcome.
5. **Deployed app limits (deployment).** The app scores one session at a time or CSV batches of aggregated session features; it has no live tracking, no authentication, no drift monitoring, and the stored model is a static artefact.

### 10.2 Prioritised future improvements

| Priority | Improvement | Why needed | How to implement | Metric / experiment |
|---|---|---|---|---|
| **1 (high impact, feasible)** | **Time-aware evaluation + monitoring** | Random splits overstate real-world performance (limitation 3) | Sort sessions by date, train on earlier months and test on later ones (expanding-window CV); in the app log scores and compute PSI/KS drift per feature each week | PR-AUC / F1 on the forward-chaining folds vs random CV; alert if PSI > 0.2 |
| **2 (high impact, medium effort)** | **Early-session model without `PageValues`** | Late signal is useless for real-time personalisation (limitation 1) | Add clickstream-sequence features available after the first *n* page views (page-type counts, time to first product view, scroll/hover events) and train a sequence model (GRU) or gradient boosting on the first 3-5 events | Compare PR-AUC at *n* = 3, 5, 10 events against the 0.38 behaviour-only baseline; target ≥ 0.50 |
| **3 (medium impact, low effort)** | **Statistical model comparison and calibration upgrades** | Ensembles are tied within noise (limitation 3) | Repeated stratified 5×5 CV with paired corrected t-test / bootstrap CI on PR-AUC; compare sigmoid vs isotonic calibration and Brier decomposition | Report 95 % CI for ΔPR-AUC; adopt a model only if CI excludes 0 |
| **4 (medium impact, medium effort)** | **Richer data: user history, product, price and cart events** | Only session aggregates are available (limitation 2) | Join CRM / cart logs; add features such as previous purchases, cart value, discount shown, device; refit and re-profile segments | Offline PR-AUC lift vs current model; online A/B test of conversion uplift with the recommended nudge |
| **5 (medium impact, medium effort)** | **Better segmentation** | Overlapping clusters (limitation 4) | Compare Gaussian Mixture and HDBSCAN on behaviour-only features (without `PageValues`); check segment stability via bootstrap ARI | Silhouette / DBI, ARI stability ≥ 0.9, and a business test: variance of conversion across segments |
| **6 (low effort)** | **Scalable serving** | Single-process Streamlit app (limitation 5) | Move the model behind a FastAPI endpoint, containerise with Docker, add input schema validation and a model registry (MLflow) | p95 latency < 200 ms at 50 req/s; regression test that API and notebook predictions are identical |

## 12. Conclusion
A calibrated **XGBoost** model reaches **ROC-AUC 0.938 and PR-AUC 0.756** on an untouched test set (precision 0.63, recall 0.76, false-alarm rate 8 %), ≈4× better than chance at the top of the ranking. Honest ablations show that this performance depends on `PageValues`, that feature engineering adds little for tree models, and that SMOTE brings no advantage over threshold tuning. K-Means found five interpretable session segments with conversion between 0.4 % and 59.5 %. All trained artefacts are exported and served by the interactive Streamlit application in `app.py`.
"""
