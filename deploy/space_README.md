---
title: ShelfSense
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# ShelfSense — Retail Demand & Inventory Intelligence

Live demo of an end-to-end retail platform:

- **Demand forecasting** — LightGBM, walk-forward validated (−39% MAE vs seasonal-naive)
- **Stockout detection** — rare-event classifier, ROC-AUC 0.81 (catches 71% of stockouts)
- **Anomaly detection** — IsolationForest, ROC-AUC 0.80
- **Promo uplift** — regression-adjusted A/B (+95% lift, with confidence interval)
- **Store segmentation** — PCA + KMeans archetypes on a map
- **SHAP** reason-codes + a **Claude**-generated daily store briefing

⚠️ Running on **synthetic** retail data (clearly labelled in-app). The models, pipeline,
and code are production-shaped — the synthetic generator just stands in for proprietary
store data. Full source on GitHub.
