# kaggle_competition_churn: churn prediction on music-streaming logs

Predict, at the cutoff date of 2018-11-20, whether a user will visit the
"Cancellation Confirmation" page within the following 10 days.
Metric: balanced accuracy.

**Final model**: a single class-weighted LightGBM on 60 selected features,
threshold 0.5, average of 5 random seeds, with a weight of 2 on the largest
user group.

| Validation (unseen users) | Kaggle public |
|---|---|
| BA 0.7189, AUC 0.7847 | 0.71610 |

## Data

The Kaggle files (`train.parquet`, `test.parquet`, `example_submission.csv`)
are not in the repo. Either put them in `notebooks/src/`, or point to their
folder:

```bash
export CHURN_DATA_DIR=/path/to/data      # PowerShell: $env:CHURN_DATA_DIR="..."
pip install -r requirements.txt
```

## Running

```bash
cd notebooks/src
python build_features.py        # ~25 min
python event_propensity.py      # ~10 min
python markov_mixture.py        # ~15 min
python typed_hazard.py          # ~5 min
python structural_features.py   # ~5 min
python train_final.py           # -> output/submission.csv
python validate.py              # optional: user-grouped validation (~10 min)
```

| File | Role |
|---|---|
| `build_features.py` | One row per (user, cutoff): a daily cutoff from 2018-10-08 to 2018-11-10 for training, 2018-11-20 for the test users |
| `event_propensity.py` | Event-level model: probability of clicking Cancel right after each gateway page, for each user |
| `markov_mixture.py` | Finds 4 user types without labels (mixture of Markov chains) |
| `typed_hazard.py` | Gateway -> Cancel conversion rates per user type |
| `structural_features.py` | Each user's time between sessions and expected number of sessions in the next 10 days |
| `modeling.py` | Shared code: loading the tables, feature selection, model settings, group weights |
| `train_final.py` | Trains the final model and writes the submission |
| `validate.py` | Validation on unseen users |

The code follows flake8 and pydocstyle.

`notebooks/exploration.ipynb` shows the main findings with charts (target,
gateway pages, train/test differences, demographics, user types, scores).
To rerun it, set `CHURN_DATA_DIR` and run the scripts up to
`markov_mixture.py` first (it
reads the user types from `notebooks/src/output/`).

## Method

- **Target**: the training logs are cut at daily cutoff dates. Features
  only use the events before the cutoff; the target is a cancellation in
  the 10 days after it. Users who already cancelled are removed.
- **Gateway pages**: Cancel is only ever clicked right after Downgrade,
  Roll Advert, Settings or Thumbs Down, with a conversion rate that depends
  on the free / paid level. Many features are "hazards": visits to these
  pages x their conversion rate.
- **Rates, not counts**: test users have a longer history (~45 days) than
  the training snapshots (~33 days), so cumulative counts are removed and
  only rates per day / per song and fixed recent windows are kept.
- **User types without labels**: the data come from the EventSim
  simulator, where each user type has its own page-to-page transition
  matrix. An EM mixture of Markov chains on each user's transitions finds 4
  types, using no target and no row index. The riskiest type converts 3-4x
  more often on the same pages.
- **Session rate**: each simulated user has their own mean time between
  sessions; it is estimated with censoring (the ongoing gap counts) and
  turned into an expected number of sessions over the next 10 days.
- **Event-level propensity**: a classifier trained on every gateway visit
  predicts how likely each user is to cancel after each gateway page.
- **Feature selection**: the 60 features with the highest gain in a first
  LightGBM, out of 235 candidates.
- **Group weight**: users of the largest type (~75% of users), where
  churners are the hardest to separate, get a sample weight of 2.
- **Model**: LightGBM with small, strongly regularised trees (7 leaves,
  600 trees, `reg_lambda=50`), class-weighted, threshold 0.5. With
  balanced class weights, 0.5 is the balanced-accuracy optimum even though
  the test set holds far more churners (~40%) than training (~5%).

## Validation

Users are split in 5 groups (GroupKFold on userId): the model is trained
on every snapshot of 4 groups and validated on the users left out, at the
cutoffs 2018-11-06 to 2018-11-10. Feature selection is redone inside each
fold. This mimics the Kaggle test: users never seen in training.

## No leakage

- The `Cancel` / `Cancellation Confirmation` pages are never used as
  features, not even as "the page after a gateway".
- Out-of-fold features (event propensity, per-type hazard) are predicted
  by models trained without the user's own events.
- Test features only use the test logs, which stop at the cutoff.
- The row index and `sessionId` reveal which simulation block a user comes
  from; following our teacher's advice we do not use them (`sessionId` is
  only used to know which events belong to the same session).
- Test user `1261737` groups all logged-out events and is predicted 0.
- The 7 gateway conversion rates are computed on the whole training file.
  Each rate pools hundreds of cancellations, so one user's own target
  barely moves it; the test is not affected.

## What did not work

Location and other demographics (pure noise), separate models per user
type, per-type thresholds, more user types (6), bigger trees (31-63
leaves), CatBoost and model ensembles, transition and survival features.
