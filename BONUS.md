# Bonus features — Smart Data Mining Assistant & What-If Analysis

Both features are tabs of the deployed Streamlit app (`🤖 Ask the data (AI assistant)` and `🔁 What-if simulator`).
They use **the same trained models and data as the rest of the app**: the calibrated XGBoost pipeline
(`models/purchase_model.joblib`), the K-Means segmentation (`models/segment_model.joblib`), the cleaned dataset,
the held-out test set and the results saved by the notebook (`models/meta.json`).

| File | Role |
|---|---|
| `analytics.py` | Evidence layer: 11 analysis "tools" that compute answers from the real data/models (conversion by group, buyers vs non-buyers, correlation, permutation importance, live test-set metrics at any threshold, ablations, segments, single-session prediction, what-if). |
| `assistant.py` | Bonus 1. Gemini (Google AI Studio) with function calling over those tools, plus a built-in engine that needs no API key. Every answer shows its evidence. Includes `verification_checks()`. |
| `whatif.py` | Bonus 2. Applies changes (scale / add / set) to one session or to all 2,441 test sessions, re-runs the model and compares; sensitivity curves; threshold trade-off. |
| `tests/` | 25 automated tests (`python -m pytest -q`), including the verification of the assistant's answers and the what-if scenarios. |

## Task 1 — Smart Data Mining Assistant

**How it works.** The user types a question (English or Arabic). The assistant never answers from memory:

1. **Gemini engine** (when `GEMINI_API_KEY` is set): Gemini receives the question and the list of tools
   (function declarations). It decides which tools to call (e.g. `conversion_by(dimension="Month")`), the app runs
   them in Python on the real data/model, sends the results back, and Gemini writes the answer using only those
   numbers (system prompt: *"Never state a figure … that is not in a tool result"*). Model: `gemini-flash-latest`
   (change with `GEMINI_MODEL`).
2. **Built-in engine** (no key, or if Gemini fails): a keyword/regex intent router (English + Arabic keywords) picks
   the same tools, and a template turns the result into an answer. Questions it cannot map get a "cannot answer"
   message with examples, never an invented result.

Under every answer an **Evidence** panel lists the tool calls and their raw JSON results, so each number can be checked.

**Verified questions** (button *Run verification checks* in the app, and `tests/test_assistant.py`). Each value is
compared with an independent computation (direct pandas / scikit-learn call, or the value saved by the notebook):

| # | Question | Assistant's answer (key numbers) | Independent check | Match |
|---|---|---|---|---|
| 1 | Which month has the highest conversion rate? | **November, 25.5 %** (2,982 sessions); lowest February 1.7 %; overall 15.6 % | `data.groupby("Month").Revenue.mean()` → Nov, 0.2549 | ✅ |
| 2 | How accurate is the deployed model on the test set? | ROC-AUC **0.938**, PR-AUC **0.756**, precision 0.633, recall **0.759**, F1 0.690 at threshold 0.26 (TP 290, FP 168, FN 92, TN 1891) | `average_precision_score` on a direct model call; notebook's `meta.json` test metrics | ✅ |
| 3 | What are the most important features? | **PageValues** (PR-AUC drop 0.546) ≫ Month (0.048) > ExitRates (0.042) | notebook's permutation importance | ✅ |
| 4 | Do new or returning visitors buy more? | New visitors **24.9 %** vs returning 14.1 % | pandas groupby | ✅ |
| 5 | How do buyers differ from non-buyers on PageValues? | mean **27.3** for buyers vs 2.0 for non-buyers (13.6×) | pandas mean | ✅ |
| 6 | What if a typical session had PageValues = 25? | probability **2.2 % → 78.8 %**, segment Engaged Browsers → High-Intent Buyers | direct `predict_proba` | ✅ |

All 8 checks match (two questions are checked on two numbers each).

## Task 2 — What-If Analysis

The tab has three simulators, each re-running the real model and showing original vs modified results:

1. **One session** — start from a preset or a real test session; sliders for PageValues, ExitRates, BounceRates,
   SpecialDay, product/administrative pages and time, and selectors for Month, VisitorType, TrafficType, Weekend.
   Shows original vs modified probability (bar chart + threshold), verdict flip, segment change, and a
   **sensitivity curve** of the probability as one feature sweeps its range.
2. **All test sessions** — apply up to two changes (scale / add / set) to all 2,441 held-out sessions. Shows predicted
   buyers, expected purchases (sum of probabilities), mean probability, a probability histogram (before vs after),
   segment sizes, a **segment-migration matrix** and mean probability per segment. When page counts change, the
   duration is scaled too (keeps time per page) so sessions stay realistic; rates are clipped to their valid range.
3. **Decision threshold** (analysis setting) — compare two thresholds: precision, recall, F1, false alarms, flagged sessions,
   plus the precision/recall/F1 curve.

**Demonstrated scenarios** (also live in the *📌 Demonstrated scenarios* sub-tab and tested in `tests/test_whatif.py`):

| Scenario | Original → modified | Interpretation |
|---|---|---|
| **A.** A typical session reaches a value page (PageValues 0 → 25) | probability **2.2 % → 78.8 %**; *unlikely → likely* buyer; segment Engaged Browsers → **High-Intent Buyers** | PageValues is by far the strongest feature; a page value means the visitor reached pages that normally precede a transaction. |
| **B.** Exit rate of every test session −30 % | predicted buyers **458 → 483 (+25)**; expected purchases 387.7 → 405.3; 58 sessions change segment (mostly Light Window-Shoppers → Engaged Browsers) | ExitRates matters (3rd most important) but much less than PageValues: a modest, broad lift. |
| **C.** The same sessions happen in November | predicted buyers **458 → 538 (+80)**; expected purchases 387.7 → 475.5; **0** sessions change segment | Seasonality learned from the data (Nov converts at 25.5 %). Month is not a clustering feature, so segments do not move. |
| **D.** Threshold 0.26 → 0.50 (setting) | precision **0.633 → 0.709**, recall **0.759 → 0.652**, flagged sessions 458 → 351, false alarms 168 → 102, missed buyers 92 → 133 | Stricter threshold = fewer, more reliable flags but more missed buyers. Choose by the cost of the action. |

**Causation caveat.** These are the model's predictions. The model learned associations from one year of one shop's
sessions, so "if the exit rate fell, buyers would rise" means *sessions with lower exit rates were more often
purchases*, not that lowering exit rates causes purchases. The app shows this warning on the simulator tab and under
every what-if answer.

## Configuration (Gemini key)

* Locally: `export GEMINI_API_KEY=...` (from <https://aistudio.google.com/apikey>) then `streamlit run app.py`.
* Streamlit Community Cloud: app → **Settings → Secrets**, paste
  ```toml
  GEMINI_API_KEY = "your-key"
  # GEMINI_MODEL = "gemini-2.5-flash"   # optional; if a model is not found (404) the app tries
  #                                      # gemini-flash-latest, gemini-2.5-flash, gemini-2.0-flash, then any Flash model your key can use
  ```
* A visitor can also paste a key in the tab's *Assistant engine* box (kept only in their browser session).
* Without a key the assistant still works with the built-in engine, so the demo never breaks.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 25 tests: assistant verification, routing, Gemini tool loop (mocked), what-if scenarios
```
