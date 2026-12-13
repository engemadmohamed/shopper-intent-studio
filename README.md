# 🛒 Shopper Intent Studio — E-Commerce Purchase Prediction & Behavior Mining

Data Mining Final Project (AIE323) · **Project 6** · UCI *Online Shoppers Purchasing Intention* dataset

| | |
|---|---|
| **Live app** | https://shopperintentstudio.streamlit.app/ |
| **Notebook** | [`Data_Mining_Project.ipynb`](Data_Mining_Project.ipynb) (full workflow, executed, with outputs) |
| **Report** | [`report/Data_Mining_Report.pdf`](report/Data_Mining_Report.pdf) |
| **Presentation** | [`presentation/Shopper_Intent_Studio_Presentation.pptx`](presentation/Shopper_Intent_Studio_Presentation.pptx) (25 slides, includes the team slide) |
| **Demo script** | [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) (3–5 min recorded demonstration) |

## What it does
* **Predicts** the probability that a browsing session ends in a purchase (manual entry or CSV batch scoring).
* **Segments** sessions into 5 behavioural groups with K-Means and suggests an action per group.
* **Explores** conversion patterns (month, visitor type, traffic source, …) with interactive charts.
* **Evaluates** the model live on a held-out test set (threshold slider, ROC/PR curves, confusion matrix, ablations).
* **Bonus 1 — Smart Data Mining Assistant** (`🤖 Ask the data`): ask questions in English or Arabic; Gemini (function calling) or a built-in engine answers **only from tools that compute on the real data and models**, with the evidence shown under each answer and a one-click verification against independent computations.
* **Bonus 2 — What-If simulator** (`🔁 What-if simulator`): change a session's inputs, apply a change to all test sessions, or move the decision threshold; the real model is re-run and original vs modified results are compared with charts.

Details, verified questions and demonstrated scenarios: [`BONUS.md`](BONUS.md) · Arabic explanation: [`docs/BONUS_AR.md`](docs/BONUS_AR.md).

## Headline results (held-out test set, 2,441 sessions)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | False-alarm rate |
|---|---|---|---|---|---|---|
| Dummy (stratified) | 0.504 | 0.158 | 0.164 | 0.165 | 0.164 | 0.156 |
| Logistic Regression (tuned) | 0.926 | 0.721 | 0.636 | 0.730 | 0.680 | 0.078 |
| Random Forest (tuned) | 0.932 | 0.753 | 0.646 | 0.717 | 0.680 | 0.073 |
| LightGBM (tuned) | 0.938 | 0.753 | 0.619 | 0.754 | 0.680 | 0.086 |
| **XGBoost (tuned, calibrated) — deployed** | **0.938** | **0.756** | **0.633** | **0.759** | **0.690** | **0.082** |

Without `PageValues` the same pipeline falls to PR-AUC ≈ 0.38 (see report, "Limitations").

## Repository layout
```
├── app.py                      # Streamlit application (uses the real trained models)
├── features.py                 # shared feature engineering + preprocessing (training AND inference)
├── analytics.py                # bonus: evidence tools computed from the real data/models
├── assistant.py                # bonus 1: Smart Data Mining Assistant (Gemini + built-in engine)
├── whatif.py                   # bonus 2: what-if analysis engine
├── tests/                      # pytest suite for the bonus features
├── BONUS.md                    # bonus documentation (verified questions, scenarios)
├── Data_Mining_Project.ipynb   # complete workflow: EDA → preprocessing → models → evaluation → segmentation → export
├── models/
│   ├── purchase_model.joblib   # calibrated XGBoost pipeline (engineer → scale/encode → model)
│   ├── segment_model.joblib    # K-Means pipeline (k = 5)
│   ├── meta.json               # threshold, metrics, importances, segment profiles, category lists
│   └── test_set.csv            # held-out test sessions (never used for training/tuning)
├── data/online_shoppers_intention.csv
├── figures/                    # all 24 visualisations exported by the notebook
├── report/Data_Mining_Report.pdf
├── tools/                      # scripts that generate the notebook & report
├── requirements.txt            # app runtime (minimum versions)
├── requirements-pinned.txt     # exact versions used for training
└── requirements-dev.txt        # + notebook dependencies
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Any recent Python (3.11–3.14) works. If your library versions differ from the ones used for training (`requirements-pinned.txt`), the app automatically rebuilds the models from the data at start-up (a few seconds, same method and hyper-parameters) and shows a notice. Always run `python -m pip install -r requirements.txt` and `python -m streamlit run app.py` with the same Python.

### AI assistant key (optional)
The assistant uses Google Gemini when `GEMINI_API_KEY` is set (free key: <https://aistudio.google.com/apikey>). Locally: `export GEMINI_API_KEY=...`; on Streamlit Cloud: **Settings → Secrets** → `GEMINI_API_KEY = "..."` (see `.streamlit/secrets.toml.example`). Without a key the assistant uses its built-in engine, so the app always works.

### Run the tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

### Re-train everything / re-run the notebook
```bash
pip install -r requirements-dev.txt
jupyter nbconvert --to notebook --execute --inplace Data_Mining_Project.ipynb   # ≈ 8 min on 1 CPU
```
The last notebook cell rewrites the files in `models/`.

## Deploy publicly (Streamlit Community Cloud — free)
1. Create a GitHub repository and push this folder (the `models/` and `data/` files are small, < 2 MB, so no Git LFS is needed):
   ```bash
   git init && git add . && git commit -m "Data mining final project"
   git branch -M main && git remote add origin https://github.com/<user>/<repo>.git && git push -u origin main
   ```
2. Go to <https://share.streamlit.io>, sign in with GitHub → **Create app** → choose the repo, branch `main`, main file `app.py`.
3. Under **Advanced settings** choose **Python 3.12**, then **Deploy**. The first build takes a few minutes.
4. Copy the public URL into the table at the top of this README and into your report/presentation. Open it once before the discussion to make sure it is awake (free apps sleep after inactivity).

## CSV format for batch scoring
One row per session with these columns: `Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay, Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend` (+ optional `Revenue` to compute accuracy). A template can be downloaded inside the app. Inputs are validated (missing/negative values, rates outside [0,1], unknown months or visitor types) and errors are shown instead of crashing.

## Methodology in brief
* **Cleaning:** 125 exact duplicates removed (all were non-purchases); no missing values; outliers kept (log-transformed features).
* **Leakage control:** stratified 80/20 split first; scaling, one-hot encoding, SMOTE, feature selection, calibration and the decision threshold are fitted inside training folds only; the test set is used once for reporting.
* **Feature engineering:** totals, ratios, log transforms and flags (`features.py`). Ablation shows they do not improve tree models (documented honestly).
* **Algorithms:** Dummy, Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM; imbalance handling compared (none / class weights / SMOTE); randomized-search tuning on PR-AUC; sigmoid calibration; F1-optimal threshold from out-of-fold predictions.
* **Segmentation:** K-Means on six standardised behavioural features, k = 5 chosen by silhouette / Davies-Bouldin / Calinski-Harabasz; compared with Ward hierarchical clustering.

## Team
| No. | ID | Name |
|---|---|---|
| 1 | 23101425 | Emadaldin Mohamed Emad Aref |
| 2 | 23101517 | Youssef Mohamed Moharm |
| 3 | 23101518 | Youssef Mohammed Elbasosy |
| 4 | 23101477 | Marwan Tamer |
| 5 | 21100810 | Mohamed Essam Mohamed |
| 6 | 23101870 | Adel Sobhy Abdelaziz |

## Reference
Sakar, C.O., Polat, S.O., Katircioglu, M., Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31, 6893–6908.
