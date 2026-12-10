"""Shared helpers: load the feature tables and build the LightGBM model."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from build_features import OUT

# Feature blocks made by the other scripts, merged on (userId, cutoff)
BLOCKS = ["propensity", "mix", "typed", "structural"]

# Parameters used to SELECT the features (the V3 model)
SELECTION_PARAMS = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=15,
    min_child_samples=300, subsample=0.7, subsample_freq=1,
    colsample_bytree=0.5, reg_lambda=10, is_unbalance=True, n_jobs=-1,
    verbose=-1, random_state=42)

# Parameters of the final model (small trees, strong regularisation),
# chosen with tune_v9.py on the user-grouped validation
FINAL_PARAMS = dict(
    SELECTION_PARAMS, n_estimators=600, num_leaves=7,
    colsample_bytree=0.3, reg_lambda=50.0, min_split_gain=0.01)

TOP_K = 60                # number of features kept
MAIN_GROUP_WEIGHT = 2.0   # sample weight of the largest user group


def load_data():
    """Load the train and test tables with all the feature blocks."""
    tr = pd.read_parquet(OUT / "train_features.parquet")
    te = pd.read_parquet(OUT / "test_features.parquet")
    for name in BLOCKS:
        tr = tr.merge(pd.read_parquet(OUT / f"{name}_train.parquet"),
                      on=["userId", "cutoff"], how="left")
        te = te.merge(pd.read_parquet(OUT / f"{name}_test.parquet"),
                      on="userId", how="left")
    return tr, te


def select_features(df):
    """Drop the ids and the features that grow with the history length.

    Test users have ~45 days of history against ~33 for the training
    snapshots, so cumulative counts would be 1.6x bigger in the test.
    We keep rates (per day / per song) and fixed windows instead.
    """
    cumul = [c for c in df.columns if c.startswith("n_")]
    cumul += ["listen_hours", "artist_diversity", "days_observed"]
    # +10 days in the test just because the cutoff is later
    cumul += ["account_age_days"]
    # Maxima over all sessions grow with the number of sessions
    cumul += ["max_ads_in_session", "max_thumbs_down_in_session"]
    drop = [c for c in cumul if c in df.columns]
    drop += [c for c in ("userId", "cutoff", "target") if c in df.columns]
    out = df.drop(columns=drop)
    # Only keep the "new user" information (less than 10 days observed)
    out["days_observed_cap10"] = df.days_observed.clip(upper=10)
    return out.astype("float32")


def make_model(params=None, **kwargs):
    """Return a class-weighted LightGBM classifier."""
    params = dict(SELECTION_PARAMS if params is None else params)
    params.update(kwargs)
    return LGBMClassifier(**params)


def top_k_features(X, y, k=TOP_K):
    """Return the k features with the highest gain in a LightGBM."""
    model = make_model()
    model.fit(X, y)
    gain = pd.Series(model.booster_.feature_importance("gain"), X.columns)
    return list(gain.sort_values(ascending=False).index[:k])


def group_weights(df):
    """Give MAIN_GROUP_WEIGHT to the users of the largest group.

    The groups are the user types found by markov_mixture.py (without
    any label). The largest group holds ~75% of the users and is the
    one where churners are the hardest to separate.
    """
    mix = df[[f"mix_{k}" for k in range(4)]].fillna(0.25).to_numpy()
    group = mix.argmax(axis=1)
    main_group = np.bincount(group).argmax()
    return np.where(group == main_group, MAIN_GROUP_WEIGHT, 1.0)
