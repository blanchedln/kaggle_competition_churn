"""Train the final model and write the submission.

One LightGBM on the 60 most useful features, threshold 0.5, average of
5 random seeds. The users of the largest group (found without labels by
markov_mixture.py) get a weight of 2.

Why the threshold is 0.5: the model is class-weighted (is_unbalance),
so 0.5 is the balanced-accuracy optimum whatever the share of churners
in the test set (which looks much higher than in the training set).

Usage (in this order):
    python build_features.py
    python event_propensity.py
    python markov_mixture.py
    python typed_hazard.py
    python structural_features.py
    python train_final.py      -> output/submission.csv
"""
import warnings

import numpy as np
import pandas as pd

from build_features import DATA, OUT
from modeling import (FINAL_PARAMS, group_weights, load_data, make_model,
                      select_features, top_k_features)

warnings.filterwarnings("ignore")
THRESHOLD = 0.5
SEEDS = [0, 1, 2, 3, 4]


def main():
    """Train on all the training snapshots and predict the test users."""
    tr, te = load_data()
    X_tr, X_te = select_features(tr), select_features(te)
    y = tr.target.to_numpy()

    cols = top_k_features(X_tr, y)
    pd.Series(cols, name="feature").to_csv(OUT / "selected_features.csv",
                                           index=False)
    print("top 10 features:", cols[:10])

    weights = group_weights(tr)
    probs = []
    for seed in SEEDS:
        model = make_model(FINAL_PARAMS, random_state=seed)
        model.fit(X_tr[cols], y, sample_weight=weights)
        probs.append(model.predict_proba(X_te[cols])[:, 1])
    p_test = np.mean(probs, axis=0)

    pred = pd.DataFrame({"id": te.userId.astype(str),
                         "target": (p_test >= THRESHOLD).astype(int)})
    sub_ids = pd.read_csv(DATA / "example_submission.csv").id.astype(str)
    sub = pd.DataFrame({"id": sub_ids}).merge(pred, on="id", how="left")
    # The placeholder user 1261737 has no logged-in events -> 0
    sub["target"] = sub.target.fillna(0).astype(int)
    sub.to_csv(OUT / "submission.csv", index=False)
    print(f"submission.csv: {len(sub)} rows, "
          f"{sub.target.mean():.1%} predicted churners")


if __name__ == "__main__":
    main()
