# Churn prediction audio streaming

Predict, at the cutoff date of 2018-11-20, whether a user will visit the "Cancellation Confirmation" page within the following 10 days. Metric: balanced accuracy.

## Versions

| Version | Folder | Approach | Kaggle |
|---|---|---|---|
| V1 | `v1/` | HistGradientBoosting + CatBoost + LogisticRegression ensemble, ~145 features, threshold tuned on time-based validation | 0.697 |
| V3 | `v3/` | Single LightGBM, 60 selected features, 0.5 threshold, daily cutoffs + event-level propensity model | 0.70705 |

## Data

The Kaggle files (`train.parquet`, `test.parquet`, `example_submission.csv`) are not in the repo. To run our files, either put them next to the scripts, or point to their folder:

```bash
export CHURN_DATA_DIR=/path/to/data      # PowerShell: $env:CHURN_DATA_DIR="..."
pip install -r requirements.txt
```

## Running V1

```bash
cd v1
python build_features.py                                                   # ~5 min
python compare_models.py HistGradientBoosting CatBoost LogisticRegression   # ~5 min
python train_final.py                                                      # -> output/submission.csv
```

Running `python compare_models.py` without arguments compares all 11 models tested (slower).

## Running V3

```bash
cd v3
python build_features.py      # ~25 min (34 daily cutoffs)
python event_propensity.py    # ~10 min
python train_final.py         # -> output/submission.csv
```

`user_cv.py` holds the reference validation (unseen users, same date);
`compare_models.py` holds the model comparison on time-based validation.

## Key points

- **Target**: built by placing synthetic cutoff dates in the training period; features
  only use events before the cutoff.
- **Leakage avoided**: the `Cancel` / `Cancellation Confirmation` pages are never used as
  features; test user `1261737` groups all logged-out events -> predicted 0.
- **Gateway pages**: Cancel only ever follows Downgrade, Roll Advert, Settings or
  Thumbs Down, with a conversion rate that depends on the free/paid level.
- **Location removed**: city and state only add noise.
- **Cumulative counts removed**: test users have a longer history than training snapshots.
- **0.5 threshold** (V3): with a class-weighted model, this is the balanced-accuracy
  optimum, even though the test set holds far more churners (~40%) than training (~5%).
