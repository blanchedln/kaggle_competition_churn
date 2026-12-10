"""Churn hazard per user type.

The gateway -> Cancel conversion rate is estimated separately for each
user type found by markov_mixture.py. The same Roll Advert visit is
worth 3-4 times more for a "risky" type than for a "calm" one.

For each snapshot:
hazard_typed = sum over k of P(type = k) x sum over the gateway visits
of conv_k(page, level).

The conv_k of a training user are learnt WITHOUT their own events
(5 folds of users). For the test, they are learnt on the whole train.

Outputs: output/typed_train.parquet, output/typed_test.parquet
Usage: python typed_hazard.py   (after markov_mixture.py)
"""
import warnings

import numpy as np
import pandas as pd

import build_features as bf
from build_features import OUT
from markov_mixture import K

warnings.filterwarnings("ignore")
N_FOLDS = 5
PRIOR_N = 200  # smoothing of conv_k towards the global rate (in visits)
MIX_COLS = [f"mix_{k}" for k in range(K)]


def gateway_events(path):
    """Return the gateway visits with a flag 'followed by Cancel'."""
    df = bf.load(path)
    g = df[df.page.isin(bf.GATEWAYS)]
    return pd.DataFrame({
        "userId": g.userId.to_numpy(),
        "time": g.time.to_numpy(),
        "key": (g.page.astype(str) + "|" + g["level"].astype(str))
        .to_numpy(),
        "leak": (g.next_page == "LEAK").to_numpy()})


def conv_by_type(ev, type_prob):
    """Estimate the conversion rate of each (page|level) for each type."""
    w = type_prob.reindex(ev.userId).to_numpy()
    global_rate = ev.groupby("key").leak.mean()
    out = {}
    for k in range(K):
        d = pd.DataFrame({"key": ev.key, "w": w[:, k],
                          "wl": w[:, k] * ev.leak})
        s = d.groupby("key")[["w", "wl"]].sum()
        out[k] = (s.wl + PRIOR_N * global_rate) / (s.w + PRIOR_N)
    return pd.DataFrame(out)


def features(ev, mix, cutoff, users, conv):
    """Compute the typed hazard features at one cutoff."""
    e = ev[(ev.time < cutoff) & ev.userId.isin(users)]
    W = conv.reindex(e.key).to_numpy()
    out = pd.DataFrame(index=users)
    P = mix.reindex(users)[MIX_COLS].to_numpy()
    for name, days in (("hist", None), ("14d", 14), ("7d", 7)):
        if days is None:
            keep = np.ones(len(e), bool)
        else:
            keep = (e.time >= cutoff - pd.Timedelta(days=days)).to_numpy()
        S = pd.DataFrame(W[keep], index=e.userId[keep]) \
            .groupby(level=0).sum().reindex(users).fillna(0).to_numpy()
        hazard = (S * P).sum(axis=1)
        out[f"hazard_typed_{name}"] = hazard if days is None \
            else hazard / days
    # Per day over the observed history
    first = ev[ev.time < cutoff].groupby("userId").time.min().reindex(users)
    days_obs = ((cutoff - first).dt.total_seconds() / 86400) \
        .clip(lower=1).fillna(1).to_numpy()
    out["hazard_typed_hist"] = out.hazard_typed_hist / days_obs
    out["p_typed_14d"] = 1 - np.exp(-10 * out.hazard_typed_14d)
    # Mean conversion of the user's type (does not depend on activity)
    out["type_risk"] = P @ conv.mean(axis=0).to_numpy()
    return out


def main():
    """Compute and save the typed hazard features."""
    ev = gateway_events(bf.DATA / "train.parquet")
    mix_tr = pd.read_parquet(OUT / "mix_train.parquet")
    # Type of each user = probabilities at their last snapshot
    type_prob = mix_tr.sort_values("cutoff").groupby("userId")[MIX_COLS] \
        .last()
    users = np.array(sorted(type_prob.index))
    fold = pd.Series(np.random.default_rng(0).permutation(len(users))
                     % N_FOLDS, index=users)
    convs = [conv_by_type(ev[ev.userId.map(fold) != f], type_prob)
             for f in range(N_FOLDS)]
    conv_all = conv_by_type(ev, type_prob)
    print("conversion per type:\n", conv_all.round(4))

    parts = []
    for c in sorted(mix_tr.cutoff.unique()):
        c = pd.Timestamp(c)
        mc = mix_tr[mix_tr.cutoff == c].set_index("userId")
        for f in range(N_FOLDS):
            u = mc.index[mc.index.map(fold) == f].to_numpy()
            df = features(ev, mc, c, u, convs[f]).assign(cutoff=c)
            parts.append(df.rename_axis("userId").reset_index())
    pd.concat(parts).to_parquet(OUT / "typed_train.parquet", index=False)

    ev_test = gateway_events(bf.DATA / "test.parquet")
    mix_te = pd.read_parquet(OUT / "mix_test.parquet").set_index("userId")
    features(ev_test, mix_te, bf.TEST_CUTOFF, mix_te.index.to_numpy(),
             conv_all).rename_axis("userId").reset_index() \
        .to_parquet(OUT / "typed_test.parquet", index=False)
    print("typed hazard features saved")


if __name__ == "__main__":
    main()
