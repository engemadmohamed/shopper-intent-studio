# 3–5 minute demo script

1. **(0:00–0:30) Intro** – Project 6, dataset, goal: predict purchase probability and understand visitor behaviour.
2. **(0:30–1:30) Predict tab** – pick preset "High-intent shopper": show gauge, segment, suggested action and the what-if bar chart. Switch to "Bounce" and show the drop. Enter `ProductRelated=0` with a positive duration to show input validation.
3. **(1:30–2:20) Batch tab** – click "Try it with 300 test sessions": show metrics, probability histogram, segment chart, download scored CSV. Mention validation errors for bad files.
4. **(2:20–3:00) Segments tab** – five segments, conversion 0.4%–59.5%, explain Engaged Browsers opportunity.
5. **(3:00–3:30) Behaviour patterns** – group by Month, then TrafficType.
6. **(3:30–4:30) Model performance** – move the threshold slider (precision/recall trade-off), show ROC/PR, ablation chart (PageValues dependence).
7. **(4:30–5:00) Limitations & future work** – PageValues dependence, single-site data, time-aware evaluation, early-session model.

## Bonus demo (+2 min)

8. **AI assistant tab** – click 3 example questions: *Which month has the highest conversion rate?* (Nov 25.5 %), *How accurate is the deployed model?* (PR-AUC 0.756, recall 0.759), *What are the most important features?* (PageValues). Open **Evidence** under an answer; ask one question in Arabic; click **Run verification checks** (8/8 match).
9. **What-if tab** – *One session*: typical session, move PageValues 0 → 25 (2.2 % → 78.8 %, segment becomes High-Intent Buyers), show the sensitivity curve. *All test sessions*: ExitRates × 0.7 (458 → 483 predicted buyers), then Month = Nov (458 → 538, no segment change). *Decision threshold*: 0.26 → 0.50 (precision 0.633 → 0.709, recall 0.759 → 0.652). Say: predictions are associations, not causation.
