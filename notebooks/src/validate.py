"""Validation that looks like the real test: other users, same date.

The Kaggle test holds users never seen in training. So we split the
users in 5 groups (GroupKFold on userId): we train on every snapshot of
4 groups and validate on the users left out, at the latest cutoffs
(2018-11-06 to 2018-11-10, the closest history to the test).

Feature selection is done inside each fold, without the validation
users. The balanced accuracy is computed for each validation cutoff at
the 0.5 threshold, then averaged.

Usage: python validate.py   (after the feature scripts)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from modeling import (FINAL_PARAMS, group_weights, load_data, make_model,
                      select_features, top_k_features)

warnings.filterwarnings("ignore")
VALID_CUTOFFS = pd.date_range("2018-11-06", "2018-11-10", freq="1D")
SEEDS = [0, 1, 2, 3, 4]


def main():
    """Print the validation AUC and balanced accuracy of the model."""
    tr, _ = load_data()
    X = select_features(tr)
    y = tr.target.to_numpy()
    weights = group_weights(tr)
    is_valid = tr.cutoff.isin(VALID_CUTOFFS).to_numpy()
    pred = np.full(len(tr), np.nan)
    folds = GroupKFold(5).split(X, y, tr.userId.to_numpy())
    for k, (i_train, i_valid) in enumerate(folds):
        i_valid = i_valid[is_valid[i_valid]]
        cols = top_k_features(X.iloc[i_train], y[i_train])
        probs = []
        for seed in SEEDS:
            model = make_model(FINAL_PARAMS, random_state=seed)
            model.fit(X.iloc[i_train][cols], y[i_train],
                      sample_weight=weights[i_train])
            probs.append(model.predict_proba(X.iloc[i_valid][cols])[:, 1])
        pred[i_valid] = np.mean(probs, axis=0)
        print(f"fold {k + 1}/5 done", flush=True)

    scores = []
    for day in VALID_CUTOFFS:
        m = (tr.cutoff == day).to_numpy()
        scores.append(balanced_accuracy_score(y[m], pred[m] >= 0.5))
    print(f"AUC = {roc_auc_score(y[is_valid], pred[is_valid]):.4f}")
    print(f"balanced accuracy = {np.mean(scores):.4f} "
          f"(std over cutoffs {np.std(scores):.3f})")


if __name__ == "__main__":
    main()
