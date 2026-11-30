"""Builds report/Data_Mining_Report.pdf from figures/ and models/meta.json."""
import json
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FD + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", FD + "DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

meta = json.load(open("models/meta.json"))
ACC = colors.HexColor("#d6804a")
NAVY = colors.HexColor("#1f3a5f")
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=9, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=7.8, leading=10.4, alignment=0, textColor=colors.HexColor("#444444"))
cap = ParagraphStyle("cap", parent=small, alignment=TA_CENTER, spaceAfter=8, fontName="DV-I")
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="DV-B", fontSize=14, textColor=NAVY, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="DV-B", fontSize=10.5, textColor=ACC, spaceBefore=7, spaceAfter=3)
title = ParagraphStyle("title", parent=ss["Title"], fontName="DV-B", fontSize=21, leading=26, textColor=NAVY, spaceAfter=4)
sub = ParagraphStyle("sub", parent=body, alignment=TA_CENTER, fontSize=10.5, textColor=colors.HexColor("#555555"))
cell = ParagraphStyle("cell", parent=body, fontSize=7.8, leading=10, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
H1 = lambda t: story.append(Paragraph(t, h1))
H2 = lambda t: story.append(Paragraph(t, h2))
def B(items):
    for t in items:
        story.append(Paragraph(t, bullet, bulletText="•"))
def FIG(path, caption, w=16.5):
    im = PILImage.open(path); r = im.height / im.width
    story.append(KeepTogether([Image(path, width=w * cm, height=w * r * cm), Paragraph(caption, cap)]))
def TABLE(rows, widths, header=True, align_right_from=1):
    data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef5"))]
    t.setStyle(TableStyle(st)); story.append(t); story.append(Spacer(1, 6))

tm = meta["test_metrics"]
am = {r["model"]: r for r in meta["all_models_test"]}
fs = {r["variant"]: r for r in meta["feature_sets"]}
seg = meta["segments"]
prof = {int(r["segment"]): r for r in seg["profile"]}
names = {int(k): v for k, v in seg["names"].items()}

# ------------------------------------------------------------------ title
story.append(Spacer(1, 1.2 * cm))
P("E-Commerce Purchase Prediction &amp; Behavior Mining", title)
P("Data Mining Final Project (AIE323) &middot; Project 6 &middot; Alamein International University", sub)
story.append(Spacer(1, 4))
P("Team members: <i>(add the six names and IDs here)</i> &nbsp;|&nbsp; Live application: <i>(paste public URL)</i> &nbsp;|&nbsp; Repository: <i>(paste GitHub URL)</i>", sub)
story.append(Spacer(1, 10))

H1("Executive summary")
P(f"We built an end-to-end data-mining application on the UCI <i>Online Shoppers Purchasing Intention</i> dataset (12,330 sessions; 12,205 after removing 125 exact duplicates). "
  f"A calibrated <b>{meta['model_name']}</b> classifier predicts whether a session ends in a purchase with <b>ROC-AUC {tm['ROC-AUC']:.3f}</b> and <b>PR-AUC {tm['PR-AUC']:.3f}</b> on an untouched test set "
  f"(precision {tm['precision']:.2f}, recall {tm['recall']:.2f}, F1 {tm['F1']:.2f}, false-alarm rate {tm['false-alarm rate']:.1%} at a threshold of {meta['threshold']:.2f}). "
  f"K-Means finds five behavioural session segments whose conversion rates range from 0.4% to 59.5%. The trained pipelines are served by an interactive Streamlit application "
  f"(single-session prediction with explanations, CSV batch scoring, segments, behaviour patterns, live model performance). "
  f"Honest ablations show that the performance depends strongly on the <i>PageValues</i> feature (PR-AUC drops to {fs['C. Full without PageValues family']['CV PR-AUC']:.2f} without it), "
  f"that feature engineering adds little for tree models, and that SMOTE brings no advantage over threshold tuning.")

# ------------------------------------------------------------------ 1 data
H1("1. Dataset understanding")
P("<b>Source:</b> UCI Machine Learning Repository, <i>Online Shoppers Purchasing Intention Dataset</i> (Sakar et al., 2019). Each row is one browsing session of a different user over one year. "
  "<b>Target:</b> <i>Revenue</i> (purchase / no purchase). <b>Task:</b> binary classification plus unsupervised session segmentation.")
TABLE([
    ["Group", "Attributes (type)", "Meaning"],
    ["Page counts & time", "Administrative, Informational, ProductRelated (+ _Duration) (numeric)", "Pages visited and seconds spent in three page categories"],
    ["Analytics", "BounceRates, ExitRates, PageValues, SpecialDay (numeric)", "Average bounce/exit rates, e-commerce page value, closeness to a special day"],
    ["Context", "Month, VisitorType (categorical); Weekend (boolean)", "Calendar and visitor information"],
    ["Technical ids", "OperatingSystems, Browser, Region, TrafficType (numeric ids)", "Treated as <b>categorical</b>: the numeric order has no meaning"],
    ["Target", "Revenue (boolean)", "15.6% of sessions end in a purchase (imbalance 1 : 5.4)"],
], [3.2, 7.2, 6.6])

# ------------------------------------------------------------------ 2 prep
H1("2. Data preparation and feature engineering")
TABLE([
    ["Issue", "Finding", "Decision and justification"],
    ["Missing values", "None", "Nothing to impute; encoders still handle unseen categories safely at inference."],
    ["Duplicates", "125 exact duplicates, <b>all non-purchases</b>", "Dropped: identical rows across train/test would inflate scores; they look like logging artefacts."],
    ["Outliers", "Heavy right tails (3-22% beyond 1.5 IQR)", "Kept: long sessions are genuine heavy shoppers. Handled with log1p features, scaling and robust tree models."],
    ["Encoding / scaling", "4 id columns, Month, VisitorType", "One-hot (rare categories pooled), StandardScaler for numeric features, inside the pipeline."],
    ["Leakage control", "-", "Stratified 80/20 split first; every learned step (scaling, encoding, SMOTE, selection, calibration, threshold) fitted on training folds only."],
], [3.0, 5.0, 9.0])
P("<b>Engineered features</b> (stateless row-wise, so leak-free): TotalPages, TotalDuration, AvgTimePerPage, ProductShare, ProductTimePerPage, BounceExitGap, log-transforms of durations and PageValues, and flags "
  "HasPageValue, IsNewVisitor, IsPeakSeason (Oct-Dec), NearSpecialDay, SingleProductPage. The same code (<font name='DV-I'>features.py</font>) is used for training and for the deployed app, guaranteeing that preprocessing at inference matches training.")

# ------------------------------------------------------------------ 3 EDA
H1("3. Exploratory data analysis (selected findings; 24 figures in the notebook)")
FIG("figures/v04_month.png", "Figure 1. Traffic and conversion by month: November converts at 25% while May, the busiest month, converts at 11%.", 13.5)
FIG("figures/v06_pagevalues.png", "Figure 2. PageValues: sessions with a positive page value convert at 56% versus 4% (14x).", 13.5)
B(["<b>Imbalance:</b> only 15.6% of sessions purchase, so accuracy is misleading and PR-AUC / recall / F1 are used.",
   "<b>Correlation:</b> PageValues is by far the strongest correlate of Revenue (r = 0.49); ExitRates (-0.20) and BounceRates (-0.15) are negative; counts and durations are weakly positive (0.07-0.16).",
   "<b>Visitors:</b> new visitors convert at 25% versus 14% for returning visitors (who are 86% of the traffic); weekends convert slightly better (17.5% vs 15.1%).",
   "<b>Engagement:</b> buyers view about twice as many product pages (median 29 vs 16) and spend about twice as long on them (median 1,110 s vs 526 s), but the distributions overlap heavily.",
   "<b>Special days:</b> sessions close to a special day convert less (3-8% vs 16.7%), probably confounded with low-conversion months.",
   "<b>Traffic sources:</b> sources 8, 20, 2, 5 and 10 convert at 20-28% whereas the large sources 1, 3 and 13 convert at only 6-11%."])

# ------------------------------------------------------------------ 4 methods
H1("4. Methods")
P("Six approaches were compared with the same leak-free pipeline: a stratified random <b>Dummy</b> baseline, <b>Logistic Regression</b> (interpretable linear baseline), a depth-5 <b>Decision Tree</b> (transparent rules), "
  "<b>Random Forest</b> (bagging), <b>XGBoost</b> and <b>LightGBM</b> (gradient boosting, state of the art on tabular data). Imbalance handling (none, class weights, SMOTE inside the CV folds) was compared, "
  "then each model was tuned with randomised search (3-fold stratified CV, objective PR-AUC), the decision threshold was chosen to maximise F1 on <b>out-of-fold training predictions</b>, and the selected model was probability-calibrated (sigmoid, 5-fold). "
  "The final model was chosen by cross-validated PR-AUC, never by test results.")
FIG("figures/v15_imbalance_strategies.png", "Figure 3. Imbalance strategies (3-fold CV). Ranking quality is unchanged; class weights and SMOTE only move the operating point (recall up, precision down).", 13.5)

# ------------------------------------------------------------------ 5 results
H1("5. Results")
rows = [["Model (tuned)", "CV PR-AUC", "Test ROC-AUC", "Test PR-AUC", "Precision", "Recall", "F1", "False-alarm rate"]]
for n in ["Dummy (stratified)", "Logistic Regression", "Decision Tree", "Random Forest", "LightGBM", "XGBoost"]:
    r = am[n]
    cv = "-" if r.get("cv_pr_auc (tuned)") in (None, "nan") or str(r.get("cv_pr_auc (tuned)")) == "nan" else f"{float(r['cv_pr_auc (tuned)']):.3f}"
    rows.append([n, cv, f"{r['ROC-AUC']:.3f}", f"{r['PR-AUC']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['F1']:.3f}", f"{r['false-alarm rate']:.3f}"])
rows.append([f"<b>{meta['model_name']} + calibration (deployed)</b>", "-", f"<b>{tm['ROC-AUC']:.3f}</b>", f"<b>{tm['PR-AUC']:.3f}</b>", f"<b>{tm['precision']:.3f}</b>", f"<b>{tm['recall']:.3f}</b>", f"<b>{tm['F1']:.3f}</b>", f"<b>{tm['false-alarm rate']:.3f}</b>"])
TABLE(rows, [4.6, 1.8, 2.0, 2.0, 1.7, 1.5, 1.3, 2.1])
P("The three ensembles are statistically indistinguishable (PR-AUC 0.753-0.756, differences within fold noise); logistic regression is only about 0.035 PR-AUC behind, so most of the signal is near-linear in PageValues and the exit/bounce rates. "
  "Calibration reduces the Brier score from 0.0747 to 0.0698 without changing the ranking, so the probabilities shown in the app can be read as real probabilities. "
  f"At the chosen threshold the model finds {int(tm['TP'])} of {int(tm['TP'] + tm['FN'])} buyers with {int(tm['FP'])} false alarms among {int(tm['FP'] + tm['TN'])} non-buyers.")
FIG("figures/v16_roc_pr.png", "Figure 4. ROC and precision-recall curves of the tuned models on the test set.", 15.5)
FIG("figures/v21_importance.png", "Figure 5. Permutation importance (left) and native XGBoost importance (right): PageValues dominates.", 15.5)

H2("Error analysis")
P("Errors concentrate where <i>PageValues = 0</i>: there the model recovers only 9.7% of buyers (72 buyers in 1,898 sessions), versus 91.3% when PageValues &gt; 0. "
  "False negatives are engaged browsers with almost no page value (2.3 vs 34.8 for true positives) who simply buy without passing through value pages. "
  "False positives have high page value and long sessions and are most likely abandoned carts, an audience that is valuable for remarketing.")
FIG("figures/v20_errors.png", "Figure 6. Error rates by month and visitor type, and predicted probability by outcome.", 15.5)

H2("Feature engineering, selection and ablation (selected algorithm, tuned parameters)")
rows = [["Feature set", "# features", "CV PR-AUC", "Test PR-AUC"]]
for v, r in fs.items():
    rows.append([v, int(r["n_features"]), f"{r['CV PR-AUC']:.3f}", f"{r['test PR-AUC']:.3f}"])
TABLE(rows, [9.0, 2.2, 2.6, 2.6])
B(["Engineered features give no measurable gain for the boosted model (0.756 vs 0.754), because trees learn ratios and log effects themselves; they are kept for the linear baseline and interpretability.",
   "Removing the PageValues family collapses PR-AUC to 0.38: predicting purchases from browsing behaviour alone is genuinely hard.",
   "Selecting 24 features (L1) or 40 features (RF importance) matches the full 80-feature set; PCA (28 components) is worse (0.721) and removes interpretability."])

# ------------------------------------------------------------------ 6 segmentation
H1("6. Session segmentation (K-Means)")
P("K-Means was run on six standardised behavioural features (log product pages, log total duration, bounce, exit, log page value, product share); the target was not used. "
  "k = 2 has the highest silhouette (0.60) but only separates the 6% bounce sessions. Among k &ge; 3, <b>k = 5</b> has the best Calinski-Harabasz (6,987) and Davies-Bouldin (0.865) scores and a silhouette (0.372) tied with k = 3 (0.374). "
  f"The solution is very stable (mean ARI {seg['seed_ari']:.2f} across seeds) and agrees reasonably with Ward hierarchical clustering (ARI 0.66; silhouette 0.372 vs 0.323). "
  "A silhouette of 0.37 means that segments are real but overlapping, which is typical of behavioural data.")
rows = [["Segment", "Share", "Conversion", "Median product pages", "Median product sec.", "Mean page value", "% new visitors"]]
for i in sorted(prof, key=lambda k: -prof[k]["conversion"]):
    r = prof[i]
    rows.append([names[i], f"{r['share']:.0%}", f"{r['conversion']:.1%}", f"{r['product_pages']:.0f}", f"{r['product_seconds']:.0f}", f"{r['page_values']:.1f}", f"{r['pct_new_visitors']:.0%}"])
TABLE(rows, [4.0, 1.6, 2.1, 2.6, 2.5, 2.3, 2.0])
FIG("figures/v24_segments.png", "Figure 7. Segments in PCA space, centroid z-scores and conversion rate per segment (segment numbers: 0 Engaged Browsers, 1 Bouncers, 2 High-Intent Buyers, 3 Light Window-Shoppers, 4 New-Visitor Explorers).", 17)

# ------------------------------------------------------------------ 7 insights
H1("7. Key insights and recommended actions")
B(["<b>1. Page value is the strongest purchase signal</b> (56% vs 4% conversion; removes 0.55 PR-AUC when shuffled). Trigger live help or incentives as soon as a session reaches a value page.",
   "<b>2. Without page value, prediction is hard</b> (PR-AUC 0.38). Build a separate early-session model for real-time personalisation.",
   "<b>3. Seasonality does not follow traffic:</b> November converts at 25%, May has the most traffic but only 11%. Concentrate promotions and stock in Oct-Nov; use May traffic for audience building.",
   "<b>4. New visitors convert more</b> (25% vs 14%) although returning visitors are 86% of traffic. Improve first-visit landing pages and incentives; give returning browsers a reason to decide.",
   "<b>5. Traffic-source quality varies 4-5x:</b> reallocate acquisition budget from sources 1, 3, 13 (6-11%) to sources 8, 20, 2, 5, 10 (20-28%) and audit low-converting landing pages.",
   "<b>6. Engaged Browsers (39% of traffic, 7.3% conversion)</b> are the largest remarketing opportunity; Bouncers (6%) need landing-page/technical checks.",
   "<b>7. Model false positives are likely abandoned carts:</b> target high-score non-buyers with cart-recovery messages.",
   "<b>8. The threshold is a business decision:</b> choose it from the cost of an intervention versus the margin of a recovered sale (the app has a live threshold slider)."])

# ------------------------------------------------------------------ 8 deployment
H1("8. Deployment")
P("The Streamlit application (<font name='DV-I'>app.py</font>) loads the real trained artefacts (<font name='DV-I'>models/purchase_model.joblib</font>, <font name='DV-I'>segment_model.joblib</font>) and the real dataset. "
  "<b>Features:</b> (1) manual session entry with presets, input validation, probability gauge, segment assignment, recommended action and a what-if explanation of the top drivers; "
  "(2) CSV batch scoring with template download, validation of columns/values, probability histogram, segment chart and download of the scored file (accuracy metrics are computed if the file has a Revenue column); "
  "(3) segment explorer; (4) interactive behaviour-pattern charts; (5) live model performance on the held-out test set with a threshold slider, ROC/PR curves, confusion matrix and ablation charts. "
  "Preprocessing is part of the same scikit-learn pipeline used in training, identifiers are normalised to the training types, and invalid inputs produce clear error messages instead of crashes. "
  "Public link: <i>(paste Streamlit Community Cloud URL)</i>; setup instructions are in the repository README.")

# ------------------------------------------------------------------ 9 limitations
H1("9. Limitations and Future Work")
H2("9.1 Limitations")
B(["<b>Target-proximal feature (dataset).</b> PageValues is computed from pages on the path to the transaction and is available only late in a session; offline PR-AUC is 0.76 with it and 0.38 without it, so the headline score overstates early-prediction ability.",
   "<b>Small single-site snapshot (dataset).</b> 12,205 unique sessions from one shop and one year, with January and April missing, 1,908 purchases, and no user history, product, price or cart information; month effects cannot be separated from campaigns and results may not transfer.",
   "<b>Evaluation design (evaluation).</b> A random split treats sessions as i.i.d., whereas production predicts future sessions (drift). The three ensembles differ by at most 0.003 PR-AUC, which is within noise, so 'XGBoost is best' is a weak claim.",
   "<b>Methods.</b> Feature engineering did not help trees; clusters overlap (silhouette 0.37), K-Means assumes spherical clusters, and the segments include PageValues so they partly re-encode the outcome.",
   "<b>Application.</b> No live tracking, authentication or drift monitoring; the model is a static artefact and explanations are what-if analyses, not causal statements."])
H2("9.2 Prioritised future improvements")
TABLE([
    ["#", "Improvement (priority by impact / feasibility)", "Why needed", "How to implement", "Metric / experiment that proves its value"],
    ["1", "<b>Time-aware evaluation and drift monitoring</b> (high impact, low effort)", "Random splits overstate real performance (limitation 3).",
     "Sort sessions by date; expanding-window validation (train on earlier months, test on later ones). In the app log scores and compute PSI / KS drift per feature weekly.",
     "PR-AUC and F1 on forward-chaining folds vs random CV; alert when PSI &gt; 0.2."],
    ["2", "<b>Early-session model without PageValues</b> (high impact, medium effort)", "Late signals cannot drive real-time personalisation (limitation 1).",
     "Add clickstream features available after the first n page views (page-type counts, time to first product view, interaction events) and train gradient boosting or a GRU on the first 3-5 events.",
     "PR-AUC at n = 3, 5, 10 events versus the 0.38 behaviour-only baseline; target &ge; 0.50."],
    ["3", "<b>Statistical model comparison and calibration upgrade</b> (medium impact, low effort)", "Ensembles are tied within noise (limitation 3).",
     "Repeated stratified 5x5 CV with corrected paired t-test / bootstrap CIs; compare sigmoid vs isotonic calibration.",
     "95% CI of the PR-AUC difference excludes 0; lower Brier score / expected calibration error."],
    ["4", "<b>Richer data: user history, cart, price, device</b> (medium impact, medium effort)", "Only session aggregates are available (limitation 2).",
     "Join CRM and cart-event logs; add previous purchases, cart value, discounts shown, device; refit and re-profile segments.",
     "Offline PR-AUC lift; online A/B test of conversion uplift for the recommended nudge."],
    ["5", "<b>Better segmentation</b> (medium impact, medium effort)", "Overlapping clusters (limitation 4).",
     "Compare Gaussian mixtures and HDBSCAN on behaviour-only features (no PageValues); bootstrap stability.",
     "Silhouette / DBI, ARI stability &ge; 0.9 and between-segment variance in conversion."],
    ["6", "<b>Scalable serving</b> (low effort)", "Single-process Streamlit app (limitation 5).",
     "Expose the pipeline through FastAPI in a Docker container; add schema validation and a model registry (MLflow).",
     "p95 latency &lt; 200 ms at 50 req/s; regression test that API and notebook predictions are identical."],
], [0.6, 3.6, 3.0, 5.6, 4.2])

H1("10. Reproducibility and references")
P("All code, the executed notebook, the trained artefacts and pinned requirements are in the repository (random seed 42). The notebook regenerates every figure, table and model file used in this report. "
  "Software: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) + ".")
P("<b>References.</b> Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. <i>Neural Computing and Applications</i>, 31, 6893-6908. "
  "Chen, T. &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD. Pedregosa et al. (2011). Scikit-learn: Machine learning in Python. JMLR 12.", small)


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("DV", 7.5); canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.1 * cm, "AIE323 Data Mining - Project 6: E-Commerce Purchase Prediction & Behavior Mining")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}"); canvas.restoreState()

doc = SimpleDocTemplate("report/Data_Mining_Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Data Mining Final Project - E-Commerce Purchase Prediction & Behavior Mining", author="AIE323 team")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("report written")
