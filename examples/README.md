# Customer Return Prediction

How likely is another purchase within a fixed horizon? A LightGBM classifier with sigmoid calibration estimates a probability from purchase frequency and recency.

The original classifier settings and contrast function are preserved. Contrast is the difference in mean scores between positive and negative outcomes. ROC AUC assesses ranking and the Brier score assesses probability error. In the seeded simulation the scores are 0.180, 0.740 and 0.200 respectively.

The example assumes a 550-day follow-up and complete labels. Training observations must finish follow-up before the chronological test cutoff. Five-fold calibration takes place inside training. The historical eligibility rules, feature engineering and exact label definition are not reproduced.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python model.py
python -m pytest -q
```

This standalone reconstruction uses generated data only. All reported metrics describe the simulation. The historical dataset, database connections, fitted model files and operational configuration are excluded.
