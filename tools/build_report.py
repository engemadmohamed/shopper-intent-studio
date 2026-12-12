"""Builds report/Data_Mining_Report.pdf in the style of the course proposal document
(numbered sections, red level-1 headings, blue level-2 headings, grid tables, blue captions,
double page border, blue page numbers). Numbers come from models/meta.json."""
import json
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

FD = "/usr/share/fonts/truetype/crosextra/"
pdfmetrics.registerFont(TTFont("Cal", FD + "Carlito-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Cal-B", FD + "Carlito-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Cal-I", FD + "Carlito-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Cal-BI", FD + "Carlito-BoldItalic.ttf"))
pdfmetrics.registerFontFamily("Cal", normal="Cal", bold="Cal-B", italic="Cal-I", boldItalic="Cal-BI")

meta = json.load(open("models/meta.json"))
RED, BLUE, CAPBLUE = colors.HexColor("#E00000"), colors.HexColor("#1F6FB5"), colors.HexColor("#1F5C99")
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Cal", fontSize=10.5, leading=14, spaceAfter=6)
cap = ParagraphStyle("cap", parent=body, fontName="Cal-B", fontSize=9, textColor=CAPBLUE, alignment=TA_CENTER, spaceAfter=10)
note = ParagraphStyle("note", parent=body, fontSize=8.8, leading=11.5, textColor=colors.HexColor("#333333"))
h1 = ParagraphStyle("h1", parent=body, fontName="Cal-B", fontSize=20, leading=24, textColor=RED, spaceBefore=12, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=body, fontName="Cal-B", fontSize=14, leading=18, textColor=BLUE, spaceBefore=9, spaceAfter=5)
title = ParagraphStyle("title", parent=h1, fontSize=26, leading=31, alignment=TA_CENTER, spaceAfter=6)
sub = ParagraphStyle("sub", parent=body, fontSize=12, alignment=TA_CENTER, leading=16)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.2, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Cal-B")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
H1 = lambda t: story.append(Paragraph(t, h1))
H2 = lambda t: story.append(Paragraph(t, h2))
def B(items):
    for t in items:
        story.append(Paragraph(t, bullet, bulletText="•"))
def FIG(path, caption, w=15.5):
    im = PILImage.open(path); r = im.height / im.width
    story.append(KeepTogether([Image(path, width=w * cm, height=w * r * cm), Paragraph(caption, cap)]))
def TABLE(rows, widths):
    data = [[Paragraph(str(c), cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    story.append(t); story.append(Spacer(1, 7))

tm = meta["test_metrics"]
am = {r["model"]: r for r in meta["all_models_test"]}
fs = {r["variant"]: r for r in meta["feature_sets"]}
seg = meta["segments"]
prof = {int(r["segment"]): r for r in seg["profile"]}
names = {int(k): v for k, v in seg["names"].items()}
APP = "https://shopperintentstudio.streamlit.app/"
REPO = "https://github.com/engemadmohamed/shopper-intent-studio"

# ===================================================== 1
P("E-Commerce Purchase Prediction &amp; Behavior Mining", title)
P("Data Mining Final Project (AIE323) · Project 6 · Alamein International University", sub)
story.append(Spacer(1, 8))
H1("1. Title, Description &amp; Related Work")
H2("1.1 Project Title")
P("<b>Shopper Intent Studio</b> is an end-to-end data mining application for online retail. It predicts whether a browsing session will end in a purchase, "
  "groups sessions into behavioural segments, and exposes both through a public interactive web application.")
H2("1.2 The Real Problem and Who Suffers From It")
P("Only about 15.6% of online shopping sessions end in a purchase. Online shops therefore pay to attract many visitors who leave without buying, and they cannot tell "
  "in time which visitors deserve help or an incentive. <b>Marketing and e-commerce teams</b> suffer from budget spent on low-quality traffic, undifferentiated treatment of very "
  "different visitors, and no per-session estimate of purchase intent. <b>Visitors</b> suffer from generic experiences that ignore what they are trying to do.")
P("<b>Our answer:</b> a calibrated purchase-probability model, five interpretable visitor segments with a suggested action each, and evidence-based findings, "
  "all delivered in one deployed application (objectives BR1–BR3 in Section 3).")
H2("1.3 Main Features")
TABLE([
    ["Component", "Main features"],
    ["C1 – Data preparation", "Duplicate removal, leakage-safe stratified split, feature engineering and encoding in one reusable pipeline (features.py)."],
    ["C2 – Purchase prediction", "Six algorithms compared, hyper-parameter tuning, imbalance handling, probability calibration and an F1-optimal decision threshold."],
    ["C3 – Visitor segmentation", "K-Means (k = 5) on standardised behavioural features, profiles and a recommended action per segment."],
    ["C4 – Insights", "Eight evidence-based, actionable findings about seasonality, traffic sources, visitor types and page value."],
    ["C5 – Web application", "Single-session prediction with what-if explanation, CSV batch scoring, segment explorer, behaviour charts and live model performance."],
], [4.2, 12.4])
H2("1.4 Related Work")
H2("1.4.1 Existing Approaches and Their Limitations")
TABLE([
    ["Approach", "What it does", "Limitations"],
    ["Web-analytics dashboards (for example Google Analytics)", "Report traffic, conversion rate and funnels per channel, page and period.",
     "Descriptive aggregates; they do not give a calibrated purchase probability per session or learn visitor segments from behaviour."],
    ["Sakar et al. (2019), the dataset's original study", "Introduced this dataset and predicted purchase intention in real time with multilayer-perceptron and LSTM networks.",
     "A research study, not a deployed tool; it does not provide an interactive application, segment actions or a threshold and calibration analysis for business use."],
    ["Our solution", "Calibrated purchase probability, five behavioural segments, insights and a deployed app with batch scoring.",
     "Session-level aggregates only; depends strongly on PageValues (Section 11)."],
], [4.2, 6.0, 6.4])
H2("1.4.2 Comparison Table")
P("Yes = supported, Partial = supported for part of the task, No = not part of the described scope. The comparison is based on the publicly described purpose of each approach; actual "
  "capabilities depend on configuration.", note)
TABLE([
    ["Capability", "Analytics dashboards", "Sakar et al. (2019)", "Shopper Intent Studio (ours)"],
    ["Conversion reporting by month, channel, visitor type", "Yes", "No", "Yes"],
    ["Per-session purchase prediction", "No", "Yes", "Yes"],
    ["Calibrated probabilities and tuned decision threshold", "No", "No", "Yes"],
    ["Behavioural visitor segments with actions", "Partial", "No", "Yes"],
    ["Batch scoring of uploaded sessions", "No", "No", "Yes"],
    ["Interactive public application", "Yes", "No", "Yes"],
], [6.4, 3.4, 3.4, 3.4])

# ===================================================== 2
H1("2. Team")
P("All six members understand the whole project and are prepared for individual questions on any part of it.")
TABLE([
    ["No.", "ID", "Name"],
    ["1", "23101425", "Emadaldin Mohamed Emad Aref"],
    ["2", "23101517", "Youssef Mohamed Moharm"],
    ["3", "23101518", "Youssef Mohammed Elbasosy"],
    ["4", "23101477", "Marwan Tamer"],
    ["5", "21100810", "Mohamed Essam Mohamed"],
    ["6", "23101870", "Adel Sobhy Abdelaziz"],
], [1.6, 3.4, 11.6])

# ===================================================== 3
H1("3. Objectives &amp; Requirements Coverage")
H2("3.1 Business Objectives")
TABLE([
    ["ID", "Business objective", "Measurement"],
    ["BR1", "Identify high-intent sessions so that the shop can act on them.", f"Calibrated model reaches ROC-AUC {tm['ROC-AUC']:.3f} and PR-AUC {tm['PR-AUC']:.3f} on an untouched test set (baseline PR-AUC 0.158)."],
    ["BR2", "Understand which visitors, months and sources convert.", "Five segments with conversion 0.4%–59.5%; at least five evidence-based, actionable findings (Section 9)."],
    ["BR3", "Make the results usable without code.", "A public web application that runs the real trained models on manual input or CSV files."],
], [1.5, 6.2, 8.9])
H2("3.2 Course Requirements Traceability")
TABLE([
    ["Requirement from the project brief", "Where it is satisfied"],
    ["Dataset understanding: source, attributes, types, target", "Section 4.1"],
    ["EDA: at least 10 visualizations with written interpretations", "Section 5 and the notebook (24 visualizations, V1–V24)"],
    ["Data preparation: missing values, duplicates, outliers, encoding, scaling, no leakage", "Section 4.2"],
    ["Feature engineering and feature selection / reduction", "Sections 4.3 and 7.4"],
    ["At least three algorithms including a baseline (K-Means for sessions)", "Section 6 (six classifiers) and Section 8"],
    ["Evaluation, tuning, comparison, error analysis", "Section 7"],
    ["At least five evidence-based, actionable insights", "Section 9 (eight insights)"],
    ["Deployment: interactive app with real models, validation, public link, repository", "Sections 10 and 12"],
    ["Limitations and Future Work (3+ limitations, 3+ improvements with plan and metric)", "Section 11"],
], [10.2, 6.4])

# ===================================================== 4
H1("4. Dataset Understanding &amp; Preparation")
H2("4.1 Dataset")
P("<b>Source:</b> UCI Machine Learning Repository, <i>Online Shoppers Purchasing Intention Dataset</i> (Sakar et al., 2019). Each of the 12,330 rows is one browsing session of a different user "
  "over one year. <b>Target:</b> <i>Revenue</i> (purchase / no purchase). <b>Task:</b> binary classification and unsupervised session segmentation.")
TABLE([
    ["Group", "Attributes (type)", "Meaning"],
    ["Page counts and time", "Administrative, Informational, ProductRelated and their _Duration (numeric)", "Pages visited and seconds spent in three page categories"],
    ["Analytics", "BounceRates, ExitRates, PageValues, SpecialDay (numeric)", "Average bounce / exit rates, e-commerce page value, closeness to a special day"],
    ["Context", "Month, VisitorType (categorical); Weekend (boolean)", "Calendar and visitor information"],
    ["Technical ids", "OperatingSystems, Browser, Region, TrafficType (numeric ids)", "Treated as categorical: the numeric order has no meaning"],
    ["Target", "Revenue (boolean)", "15.6% of sessions end in a purchase (imbalance 1 : 5.4)"],
], [3.2, 7.2, 6.2])
FIG("figures/v01_class_balance.png", "Figure 1 – Class balance of the target (V1)", 12)
H2("4.2 Data Preparation")
TABLE([
    ["Issue", "Finding", "Decision and justification"],
    ["Missing values", "None", "Nothing to impute; encoders still handle unseen categories at inference."],
    ["Duplicates", "125 exact duplicates, all non-purchases", "Dropped: identical rows in train and test would inflate scores; they look like logging artefacts."],
    ["Outliers", "Heavy right tails (3–22% beyond 1.5 IQR)", "Kept: long sessions are genuine heavy shoppers. Handled with log1p features, scaling and robust tree models."],
    ["Encoding and scaling", "4 id columns, Month, VisitorType", "One-hot (rare categories pooled) and StandardScaler inside the pipeline."],
    ["Leakage control", "–", "Stratified 80/20 split first; every learned step (scaling, encoding, SMOTE, selection, calibration, threshold) is fitted on training folds only."],
], [3.2, 4.6, 8.8])
H2("4.3 Feature Engineering")
P("All engineered features are stateless and row-wise, so they cannot leak: TotalPages, TotalDuration, AvgTimePerPage, ProductShare, ProductTimePerPage, BounceExitGap, log-transforms of durations "
  "and PageValues, and the flags HasPageValue, IsNewVisitor, IsPeakSeason (Oct–Dec), NearSpecialDay and SingleProductPage. The same code (features.py) is used for training and by the deployed app, "
  "so preprocessing at inference is identical to training.")
FIG("figures/architecture.png", "Figure 2 – System architecture: one shared pipeline for training and for the web application", 15.5)

# ===================================================== 5
H1("5. Exploratory Data Analysis")
P("The notebook contains 24 visualizations with written interpretations (index below). The most important findings are summarised here.")
FIG("figures/v04_month.png", "Figure 3 – Traffic and conversion by month (V4): November converts at 25%, May (busiest) at 11%", 12.5)
FIG("figures/v06_pagevalues.png", "Figure 4 – PageValues versus outcome (V6): 56% conversion with a positive page value versus 4%", 12.5)
B(["<b>Correlation (V3):</b> PageValues is by far the strongest correlate of Revenue (r = 0.49); ExitRates (−0.20) and BounceRates (−0.15) are negative.",
   "<b>Visitors (V5):</b> new visitors convert at 25% versus 14% for returning visitors (86% of traffic); weekends convert slightly better (17.5% vs 15.1%).",
   "<b>Engagement (V8):</b> buyers view about twice as many product pages (median 29 vs 16) and spend about twice as long on them (1,110 s vs 526 s), with heavy overlap.",
   "<b>Special days (V9):</b> sessions close to a special day convert less (3–8% vs 16.7%), probably confounded with low-conversion months.",
   "<b>Traffic sources (V10):</b> sources 8, 20, 2, 5 and 10 convert at 20–28%; the large sources 1, 3 and 13 convert at only 6–11%."])
TABLE([
    ["Visualization", "Topic", "Visualization", "Topic"],
    ["V1", "Class balance", "V13", "Outliers and conversion by time decile"],
    ["V2", "Distributions of numeric features", "V14", "Engineered features vs target"],
    ["V3", "Correlation heatmap", "V15", "Imbalance strategies"],
    ["V4", "Conversion by month", "V16", "ROC and PR curves"],
    ["V5", "Visitor type and weekend", "V17", "Calibration"],
    ["V6", "PageValues", "V18", "Confusion matrices"],
    ["V7", "Bounce and exit rates", "V19", "Threshold trade-off"],
    ["V8", "Engagement intensity", "V20", "Error analysis"],
    ["V9", "Special day", "V21", "Feature importance"],
    ["V10", "Traffic sources", "V22", "Feature-set comparison"],
    ["V11", "Technical and geographic ids", "V23", "Choosing k for K-Means"],
    ["V12", "Pages vs time scatter", "V24", "Segments"],
], [2.4, 5.9, 2.4, 5.9])

# ===================================================== 6
H1("6. Data Mining Algorithms")
P("Six approaches were compared inside the same leak-free pipeline, from trivial baselines to boosted ensembles. Imbalance handling (none, class weights, SMOTE applied only inside training folds) was compared; "
  "each model was tuned by randomised search (3-fold stratified CV, objective PR-AUC); the decision threshold was chosen to maximise F1 on out-of-fold training predictions; the selected model was "
  "probability-calibrated (sigmoid, 5-fold). The final model was chosen by cross-validated PR-AUC, never by test results.")
TABLE([
    ["Algorithm", "Role and justification"],
    ["Dummy (stratified)", "Floor: what a model without information scores (PR-AUC equals the purchase rate)."],
    ["Logistic Regression", "Strong interpretable linear baseline; needs scaling, handled in the pipeline."],
    ["Decision Tree (depth 5)", "Transparent rules that expose interactions."],
    ["Random Forest", "Bagging ensemble, robust to outliers and skew."],
    ["XGBoost", "Regularised gradient boosting, strong on tabular data; selected and deployed."],
    ["LightGBM", "Histogram-based boosting, fast, good with sparse one-hot features."],
    ["K-Means (and Ward hierarchical for comparison)", "Unsupervised segmentation of sessions (Section 8)."],
], [5.2, 11.4])
FIG("figures/v15_imbalance_strategies.png", "Figure 5 – Imbalance strategies (V15): ranking quality is unchanged; they only move the operating point", 14)

# ===================================================== 7
H1("7. Evaluation, Tuning &amp; Interpretation")
H2("7.1 Test-Set Results")
rows = [["Model (tuned)", "CV PR-AUC", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "False-alarm rate"]]
for n in ["Dummy (stratified)", "Logistic Regression", "Decision Tree", "Random Forest", "LightGBM", "XGBoost"]:
    r = am[n]; cv = r.get("cv_pr_auc (tuned)")
    cv = "–" if cv is None or str(cv) == "nan" else f"{float(cv):.3f}"
    rows.append([n, cv, f"{r['ROC-AUC']:.3f}", f"{r['PR-AUC']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['F1']:.3f}", f"{r['false-alarm rate']:.3f}"])
rows.append([f"<b>{meta['model_name']} + calibration (deployed)</b>", "–", f"<b>{tm['ROC-AUC']:.3f}</b>", f"<b>{tm['PR-AUC']:.3f}</b>", f"<b>{tm['precision']:.3f}</b>", f"<b>{tm['recall']:.3f}</b>", f"<b>{tm['F1']:.3f}</b>", f"<b>{tm['false-alarm rate']:.3f}</b>"])
TABLE(rows, [4.4, 1.9, 1.8, 1.8, 1.8, 1.6, 1.4, 1.9])
P("The three ensembles are statistically indistinguishable (PR-AUC 0.753–0.756, within fold noise); logistic regression is only about 0.035 PR-AUC behind, so most of the signal is almost linear in PageValues "
  "and the exit/bounce rates. Calibration lowers the Brier score from 0.0747 to 0.0698 without changing the ranking, so the probabilities shown in the app can be read as probabilities. "
  f"At the chosen threshold ({meta['threshold']:.2f}) the model finds {int(tm['TP'])} of {int(tm['TP'] + tm['FN'])} buyers with {int(tm['FP'])} false alarms among {int(tm['FP'] + tm['TN'])} non-buyers.")
FIG("figures/v16_roc_pr.png", "Figure 6 – ROC and precision–recall curves of the tuned models on the test set (V16)", 15)
H2("7.2 Error Analysis")
P("Errors concentrate where PageValues = 0: there the model recovers only 9.7% of buyers (72 buyers in 1,898 sessions) versus 91.3% when PageValues &gt; 0. False negatives are engaged browsers with almost no "
  "page value (2.3 vs 34.8 for true positives) who buy without passing through value pages. False positives have high page value and long sessions and are most likely abandoned carts, a valuable remarketing audience.")
FIG("figures/v20_errors.png", "Figure 7 – Error rates by month and visitor type, and predicted probability by outcome (V20)", 15)
H2("7.3 Feature Importance")
FIG("figures/v21_importance.png", "Figure 8 – Permutation importance (left) and native XGBoost importance (right) (V21)", 15)
H2("7.4 Feature Selection and Ablation")
rows = [["Feature set", "# features", "CV PR-AUC", "Test PR-AUC"]]
for v, r in fs.items():
    rows.append([v, int(r["n_features"]), f"{r['CV PR-AUC']:.3f}", f"{r['test PR-AUC']:.3f}"])
TABLE(rows, [9.0, 2.2, 2.7, 2.7])
B(["Engineered features give no measurable gain for the boosted model (0.756 vs 0.754): trees learn ratios and log effects themselves. They are kept for the linear baseline and interpretability.",
   "Removing the PageValues family collapses PR-AUC to 0.38: predicting purchases from browsing behaviour alone is genuinely hard.",
   "Selecting 24 features (L1) or 40 features (RF importance) matches the full 80-feature set; PCA (28 components) is worse (0.721) and removes interpretability."])

# ===================================================== 8
H1("8. Session Segmentation (K-Means)")
P("K-Means was run on six standardised behavioural features (log product pages, log total duration, bounce, exit, log page value, product share); the target was not used. k = 2 has the highest silhouette "
  "(0.60) but only separates the 6% bounce sessions. Among k ≥ 3, <b>k = 5</b> has the best Calinski-Harabasz (6,987) and Davies-Bouldin (0.865) scores and a silhouette (0.372) tied with k = 3 (0.374). "
  f"The solution is very stable (mean ARI {seg['seed_ari']:.2f} across seeds) and agrees reasonably with Ward hierarchical clustering (ARI 0.66; silhouette 0.372 vs 0.323). "
  "A silhouette of 0.37 means the segments are real but overlapping, which is typical for behavioural data.")
rows = [["Segment", "Share", "Conversion", "Median product pages", "Median product sec.", "Mean page value", "% new visitors"]]
for i in sorted(prof, key=lambda k: -prof[k]["conversion"]):
    r = prof[i]
    rows.append([names[i], f"{r['share']:.0%}", f"{r['conversion']:.1%}", f"{r['product_pages']:.0f}", f"{r['product_seconds']:.0f}", f"{r['page_values']:.1f}", f"{r['pct_new_visitors']:.0%}"])
TABLE(rows, [4.2, 1.6, 2.2, 2.6, 2.4, 2.0, 1.6])
FIG("figures/v24_segments.png", "Figure 9 – Segments in PCA space, centroid z-scores and conversion per segment (0 Engaged Browsers, 1 Bouncers, 2 High-Intent Buyers, 3 Light Window-Shoppers, 4 New-Visitor Explorers) (V24)", 16.5)

# ===================================================== 9
H1("9. Key Insights &amp; Recommended Actions")
TABLE([
    ["#", "Insight (evidence)", "Recommended action"],
    ["1", "Page value is the strongest purchase signal: 56% vs 4% conversion; shuffling it removes 0.55 PR-AUC (V6, V21).", "Trigger live help or incentives as soon as a session reaches a value page."],
    ["2", "Without page value, prediction is hard: PR-AUC falls from 0.756 to 0.383 (Section 7.4).", "Build a separate early-session model for real-time personalisation."],
    ["3", "Seasonality does not follow traffic: November 25% (≈3.0k sessions); May busiest (≈3.3k) but 11% (V4).", "Concentrate promotions and stock in Oct–Nov; use May traffic for audience building."],
    ["4", "New visitors convert more (25% vs 14%) although returning visitors are 86% of traffic (V5).", "Improve first-visit landing pages and incentives; give returning browsers a reason to decide."],
    ["5", "Traffic-source quality varies 4–5×: sources 8, 20, 2, 5, 10 convert 20–28%; sources 1, 3, 13 only 6–11% (V10).", "Reallocate acquisition budget; audit low-converting landing pages."],
    ["6", "Five segments span 0.4%–59.5% conversion; Engaged Browsers are 39% of traffic at 7.3% (V24).", "Target Engaged Browsers with remarketing; check landing pages for Bouncers."],
    ["7", "Most model errors are silent buyers (recall 9.7% when PageValues = 0) and likely abandoned carts (Section 7.2).", "Send cart-recovery messages to high-score non-buyers."],
    ["8", "The operating point is a business decision: at threshold 0.26 recall 0.76, precision 0.63, false-alarm rate 8% (V19).", "Choose the threshold from the cost of an intervention versus the margin of a recovered sale."],
], [0.8, 9.0, 6.8])

# ===================================================== 10
H1("10. Deployment")
P(f"The Streamlit application (app.py) loads the real trained artefacts (models/purchase_model.joblib and models/segment_model.joblib) and the real dataset. Public application: <b>{APP}</b>")
TABLE([
    ["Tab", "Features", "Real computation"],
    ["Predict a session", "Manual entry with presets, validation, probability gauge, segment, suggested action, what-if explanation.", "Calibrated XGBoost pipeline and K-Means pipeline on the entered session."],
    ["Batch CSV scoring", "Template download, column and value validation, histogram, segment chart, scored CSV download; metrics if Revenue is present.", "Scores every uploaded row."],
    ["Visitor segments", "Segment profile table, PCA scatter, conversion chart, feature comparison, actions.", "Segments from the K-Means pipeline."],
    ["Behaviour patterns", "Interactive conversion by month, visitor type, source and others; distributions and correlations.", "Computed live from the dataset."],
    ["Model performance", "Threshold slider, ROC / PR curves, confusion matrix, model and ablation tables.", "Predictions on the held-out test set."],
    ["About and limits", "Data, method, limitations and software versions.", "–"],
], [3.2, 8.4, 5.0])
B(["<b>Input validation:</b> missing or negative values, rates outside [0, 1], unknown months or visitor types, inconsistent page/duration values; errors are shown instead of crashes.",
   "<b>Training/inference consistency:</b> engineering, scaling and encoding are part of one scikit-learn pipeline; identifiers are normalised to the training types.",
   "<b>Robustness:</b> if the saved models cannot be loaded because of different library versions, the app rebuilds them from the data with the saved hyper-parameters and shows a notice."])

# ===================================================== 11
H1("11. Limitations and Future Work")
H2("11.1 Limitations")
B(["<b>Target-proximal feature (dataset).</b> PageValues is computed from pages on the path to the transaction and is available only late in a session; PR-AUC is 0.76 with it and 0.38 without it, so the headline score overstates early-prediction ability.",
   "<b>Small single-site snapshot (dataset).</b> 12,205 unique sessions from one shop and one year, January and April missing, 1,908 purchases, and no user history, product, price or cart data; month effects cannot be separated from campaigns and results may not transfer.",
   "<b>Evaluation design (evaluation).</b> A random split treats sessions as independent, whereas production predicts future sessions (drift). The three ensembles differ by at most 0.003 PR-AUC, within noise, so 'XGBoost is best' is a weak claim.",
   "<b>Methods.</b> Feature engineering did not help trees; clusters overlap (silhouette 0.37), K-Means assumes spherical clusters, and the segments include PageValues so they partly re-encode the outcome.",
   "<b>Application.</b> No live tracking, authentication or drift monitoring; the model is a static artefact and explanations are what-if analyses, not causal statements."])
H2("11.2 Prioritised Future Improvements")
TABLE([
    ["#", "Improvement (impact / feasibility)", "Why needed", "How to implement", "Metric / experiment"],
    ["1", "<b>Time-aware evaluation and drift monitoring</b> (high / low effort)", "Random splits overstate real performance.",
     "Sort sessions by date; expanding-window validation; log scores in the app and compute PSI / KS drift per feature weekly.",
     "PR-AUC and F1 on forward-chaining folds vs random CV; alert when PSI &gt; 0.2."],
    ["2", "<b>Early-session model without PageValues</b> (high / medium)", "Late signals cannot drive real-time personalisation.",
     "Add clickstream features available after the first n page views and train gradient boosting or a GRU on the first 3–5 events.",
     "PR-AUC at n = 3, 5, 10 events versus the 0.38 baseline; target ≥ 0.50."],
    ["3", "<b>Statistical comparison and calibration upgrade</b> (medium / low)", "Ensembles are tied within noise.",
     "Repeated stratified 5×5 CV with corrected paired t-test or bootstrap CIs; compare sigmoid and isotonic calibration.",
     "95% CI of the PR-AUC difference excludes 0; lower Brier score."],
    ["4", "<b>Richer data: history, cart, price, device</b> (medium / medium)", "Only session aggregates are available.",
     "Join CRM and cart-event logs; add previous purchases, cart value, discounts shown, device; refit and re-profile segments.",
     "Offline PR-AUC lift; online A/B test of conversion uplift."],
    ["5", "<b>Better segmentation</b> (medium / medium)", "Overlapping clusters.",
     "Compare Gaussian mixtures and HDBSCAN on behaviour-only features; bootstrap stability.",
     "Silhouette / DBI, ARI stability ≥ 0.9, between-segment conversion variance."],
    ["6", "<b>Scalable serving</b> (low effort)", "Single-process Streamlit app.",
     "Expose the pipeline through FastAPI in Docker; add schema validation and a model registry.",
     "p95 latency &lt; 200 ms at 50 req/s; identical predictions to the notebook."],
], [0.6, 3.4, 2.6, 5.9, 4.1])

# ===================================================== 12
H1("12. Repository, Deployment &amp; Evidence")
TABLE([
    ["Required item", "Link / evidence"],
    ["Public application", APP],
    ["GitHub repository", REPO],
    ["Jupyter notebook", "Data_Mining_Project.ipynb in the repository (complete, executed workflow with 24 visualizations)"],
    ["Source code and models", "app.py, features.py, models/ (calibrated XGBoost, K-Means, metadata, held-out test set)"],
    ["Setup instructions", "README.md: local run, retraining and deployment steps; requirements.txt and requirements-pinned.txt"],
    ["Recorded demonstration", "3–5 minutes following DEMO_SCRIPT.md (to be attached by the team)"],
], [4.6, 12.0])
P("<b>Reproducibility.</b> Random seed 42 everywhere. Software versions: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) + ".", note)
P("<b>References.</b> Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. "
  "<i>Neural Computing and Applications</i>, 31, 6893–6908. Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD. Pedregosa et al. (2011). Scikit-learn: Machine learning in Python. JMLR 12.", note)


def frame(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(colors.black)
    canvas.setLineWidth(3.2); canvas.rect(0.9 * cm, 0.9 * cm, w - 1.8 * cm, h - 1.8 * cm)
    canvas.setLineWidth(0.8); canvas.rect(1.12 * cm, 1.12 * cm, w - 2.24 * cm, h - 2.24 * cm)
    canvas.setFont("Cal-B", 10); canvas.setFillColor(CAPBLUE)
    canvas.drawCentredString(w / 2, 1.55 * cm, str(doc.page))
    canvas.restoreState()

doc = SimpleDocTemplate("report/Data_Mining_Report.pdf", pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.0 * cm, bottomMargin=2.3 * cm,
                        title="Data Mining Final Project - E-Commerce Purchase Prediction & Behavior Mining", author="AIE323 team")
doc.build(story, onFirstPage=frame, onLaterPages=frame)
print("report written")
