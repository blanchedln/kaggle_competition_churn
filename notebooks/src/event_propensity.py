"""Event-level propensity model.

Faced with the same gateway page, some users cancel 2 to 6 times more
often than others. So we learn this at the event level:

1. Take every visit of a gateway page in the training logs (~675,000
   events, ~4,200 followed by a Cancel).
2. For each one, take the user's features at the start of that day
   (daily snapshot of build_features.py) and the event context (page,
   level, rank in the session).
3. A classifier learns P(Cancel right after | user, page, context).
4. For each (user, cutoff) we predict the propensity for each gateway
   at the current level, and a hazard = recent visits x propensity.

No leakage: the propensity of a training user is predicted by a model
trained WITHOUT any of their events (5 folds of users). For the test
(other users) the model is trained on the whole training set.

Outputs: output/propensity_train.parquet, output/propensity_test.parquet
Usage: python event_propensity.py   (after build_features.py)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import build_features as bf
from build_features import OUT
from modeling import select_features

warnings.filterwarnings("ignore")
N_FOLDS = 5
MAX_NEG = 300_000  # keep only part of the negatives (speed), reweighted


def gateway_events(tr):
    """Return one row per gateway visit, with its label and context."""
    g = tr[tr.page.isin(bf.GATEWAYS)].copy()
    sess_key = g.userId.astype(str) + "_" + g.sessionId.astype(str)
    g["rank_in_session"] = g.groupby([sess_key, g.page.astype(str)],
                                     observed=True).cumcount() + 1
    g["label"] = (g.next_page == "LEAK").astype("int8")
    g["day"] = g.time.dt.normalize()
    g["ev_page"] = g.page.astype(str)
    g["ev_paid"] = (g["level"].astype(str) == "paid").astype("int8")
    return g[["userId", "time", "day", "ev_page", "ev_paid",
              "rank_in_session", "itemInSession", "hour", "label"]]


def event_matrix(ev, feats):
    """Add the event context columns to the user features."""
    X = feats.copy()
    for p in bf.GATEWAYS:
        X[f"ev_is_{bf.slug(p)}"] = (ev.ev_page.to_numpy() == p) \
            .astype("float32")
    X["ev_paid"] = ev.ev_paid.to_numpy()
    X["ev_rank_in_session"] = np.minimum(ev.rank_in_session.to_numpy(), 10)
    X["ev_item_in_session"] = ev.itemInSession.to_numpy()
    X["ev_hour"] = ev.hour.to_numpy()
    return X.astype("float32")


def event_model():
    """Return the event-level classifier."""
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
        min_samples_leaf=200, l2_regularization=10, random_state=42)


def propensity_features(model, snap, X_snap):
    """Predict the propensity for each gateway in a typical context."""
    out = pd.DataFrame(index=snap.index)
    paid_now = snap.is_paid_now.to_numpy()
    hazard = np.zeros(len(snap))
    for p in bf.GATEWAYS:
        ev = pd.DataFrame({"ev_page": p, "ev_paid": paid_now,
                           "rank_in_session": 1, "itemInSession": 60,
                           "hour": 12}, index=snap.index)
        prob = model.predict_proba(event_matrix(ev, X_snap))[:, 1]
        if p == "Downgrade":  # only paid users can see this page
            prob = np.where(paid_now == 1, prob, 0)
        out[f"prop_{bf.slug(p)}"] = prob
        hazard += prob * snap[f"{bf.slug(p)}_last14d_per_day"].to_numpy()
    prop_cols = [f"prop_{bf.slug(p)}" for p in bf.GATEWAYS]
    out["prop_mean"] = out[prop_cols].mean(axis=1)
    out["hazard_prop"] = hazard
    out["p_churn10_prop"] = 1 - np.exp(-10 * hazard)
    return out


def main():
    """Train the event model and save the propensity features."""
    snap = pd.read_parquet(OUT / "train_features.parquet")
    test = pd.read_parquet(OUT / "test_features.parquet")
    X_snap, X_test = select_features(snap), select_features(test)

    print("Gateway events...")
    tr = bf.load(bf.DATA / "train.parquet")
    ev = gateway_events(tr)
    del tr
    # User features at the start of the event's day (or the last
    # snapshot before it: snapshots stop on 2018-11-10)
    ev["day"] = ev.day.astype("datetime64[us]")
    snap["cutoff"] = snap.cutoff.astype("datetime64[us]")
    ev = ev[ev.day >= snap.cutoff.min()].sort_values("day")
    key = snap[["userId", "cutoff"]].reset_index() \
        .rename(columns={"index": "row"}).sort_values("cutoff")
    ev = pd.merge_asof(ev, key, left_on="day", right_on="cutoff",
                       by="userId", direction="backward")
    ev = ev.dropna(subset=["row"])
    ev["row"] = ev.row.astype(int)
    print(f"{len(ev)} events, {ev.label.sum()} followed by a Cancel")

    # Keep part of the negatives, with a weight to stay calibrated
    rng = np.random.default_rng(42)
    neg = ev.index[ev.label == 0]
    keep_neg = rng.choice(neg, size=min(MAX_NEG, len(neg)), replace=False)
    ev = ev.loc[np.sort(np.r_[ev.index[ev.label == 1], keep_neg])]
    weight = np.where(ev.label == 1, 1.0, len(neg) / len(keep_neg))
    X_ev = event_matrix(
        ev, X_snap.iloc[ev.row.to_numpy()].reset_index(drop=True))
    y_ev = ev.label.to_numpy()

    # Out-of-fold predictions for the training users
    users = snap.userId.unique()
    fold_of_user = pd.Series(np.arange(len(users)) % N_FOLDS,
                             index=rng.permutation(users))
    ev_fold = fold_of_user.reindex(ev.userId).to_numpy()
    snap_fold = fold_of_user.reindex(snap.userId).to_numpy()
    parts = []
    for k in range(N_FOLDS):
        model = event_model()
        fit = ev_fold != k
        model.fit(X_ev[fit], y_ev[fit], sample_weight=weight[fit])
        idx = np.where(snap_fold == k)[0]
        parts.append(propensity_features(model, snap.iloc[idx],
                                         X_snap.iloc[idx]))
        print(f"  fold {k + 1}/{N_FOLDS} done", flush=True)
    prop_train = pd.concat(parts).sort_index()
    prop_train.insert(0, "cutoff", snap.cutoff)
    prop_train.insert(0, "userId", snap.userId)
    prop_train.to_parquet(OUT / "propensity_train.parquet", index=False)

    # Test: model trained on all the training events
    model = event_model()
    model.fit(X_ev, y_ev, sample_weight=weight)
    prop_test = propensity_features(model, test, X_test)
    prop_test.insert(0, "userId", test.userId)
    prop_test.to_parquet(OUT / "propensity_test.parquet", index=False)
    print("saved:", prop_train.shape, prop_test.shape)


if __name__ == "__main__":
    main()
