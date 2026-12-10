"""Features based on how the EventSim simulator generates the data.

In EventSim:
- each user has their own mean time between sessions beta_u, so a
  long silence does not mean "leaving", only that beta_u is large;
- a user can only cancel DURING a session, right after a gateway page.

So P(churn in 10 days) ~ 1 - exp(-future_sessions x c_session), with
future_sessions ~ 10 days / (beta_u + 30 min + session length) and
c_session = sum over gateways of (visits per session x conversion).

beta_u is estimated with an exponential maximum likelihood WITH
censoring (the gap since the last session counts as a gap that is "at
least that long"), smoothed towards the population value.

Outputs: output/structural_train.parquet, output/structural_test.parquet
Usage: python structural_features.py
"""
import warnings

import numpy as np
import pandas as pd

import build_features as bf
from build_features import OUT

warnings.filterwarnings("ignore")
K_GAPS = 3   # smoothing of beta_u (weight of the prior, in gaps)
K_SESS = 3   # smoothing of the per-session values (in sessions)


def hours(delta):
    """Convert a time difference to hours."""
    return delta.dt.total_seconds() / 3600


def sessions_table(df, conv):
    """Return one row per session (start, end, level, songs, hazard)."""
    df = df[~df.page.isin(bf.LEAK_PAGES)]
    lvl = df["level"].astype(str)
    is_gw = df.page.isin(bf.GATEWAYS).to_numpy()
    w = np.zeros(len(df))
    keys = pd.MultiIndex.from_arrays([df.page.astype(str)[is_gw],
                                      lvl[is_gw]])
    w[is_gw] = conv.reindex(keys).fillna(0).to_numpy()
    d = pd.DataFrame({"userId": df.userId.to_numpy(),
                      "sessionId": df.sessionId.to_numpy(),
                      "time": df.time.to_numpy(),
                      "paid": (lvl == "paid").to_numpy(),
                      "song": (df.page == "NextSong").to_numpy(),
                      "w": w})
    s = d.groupby(["userId", "sessionId"]).agg(
        start=("time", "min"), end=("time", "max"), paid=("paid", "last"),
        songs=("song", "sum"), csum=("w", "sum")).reset_index()
    return s.sort_values(["userId", "start"])


def priors(s):
    """Compute the population values used for the smoothing."""
    s = s.sort_values(["userId", "start"]).copy()
    gap = hours(s.start - s.groupby("userId").end.shift()) - 0.5
    p = {"beta": gap.clip(lower=0).median(),
         "dur": hours(s.end - s.start).mean()}
    for lvl, flag in (("paid", True), ("free", False)):
        p[f"songs_{lvl}"] = s[s.paid == flag].songs.mean()
        p[f"c_{lvl}"] = s[s.paid == flag].csum.mean()
    return p


def features_at(s, cutoff, users, prior):
    """Compute the structural features at one cutoff."""
    s = s[s.start < cutoff].copy()
    s["end"] = s.end.clip(upper=cutoff)
    s["prev_end"] = s.groupby("userId").end.shift()
    # Gap in hours, without the fixed 30 minutes
    s["gap"] = (hours(s.start - s.prev_end) - 0.5).clip(lower=0)
    s["dur_h"] = hours(s.end - s.start)
    g = s.groupby("userId")
    out = pd.DataFrame(index=users)
    n_gaps = g.gap.count().reindex(users).fillna(0)
    sum_gaps = g.gap.sum().reindex(users).fillna(0)
    last_end = g.end.max().reindex(users)
    open_gap = (hours(cutoff - last_end) - 0.5).clip(lower=0).fillna(0)
    # Censored MLE: (observed gaps + ongoing gap) / number of gaps
    out["beta_h"] = ((sum_gaps + open_gap + K_GAPS * prior["beta"])
                     / (n_gaps + K_GAPS))
    out["beta_h_uncens"] = ((sum_gaps + K_GAPS * prior["beta"])
                            / (n_gaps + K_GAPS))
    out["open_gap_over_beta"] = open_gap / out.beta_h
    dur = g.dur_h.mean().reindex(users).fillna(prior["dur"])
    out["exp_sessions_10d"] = 240 / (out.beta_h + 0.5 + dur)
    paid_now = g.paid.last().reindex(users).fillna(False).to_numpy()
    for lvl, flag in (("paid", True), ("free", False)):
        sub = s[s.paid == flag].groupby("userId")
        n = sub.size().reindex(users).fillna(0)
        songs = sub.songs.sum().reindex(users).fillna(0)
        csum = sub.csum.sum().reindex(users).fillna(0)
        prior_songs = K_SESS * prior[f"songs_{lvl}"]
        out[f"songs_per_sess_{lvl}"] = (songs + prior_songs) / (n + K_SESS)
        out[f"c_sess_{lvl}"] = ((csum + K_SESS * prior[f"c_{lvl}"])
                                / (n + K_SESS))
    out["c_sess_now"] = np.where(paid_now, out.c_sess_paid, out.c_sess_free)
    out["exp_cancels_10d"] = out.exp_sessions_10d * out.c_sess_now
    out["p_struct"] = 1 - np.exp(-out.exp_cancels_10d)
    out["p_struct_uncens"] = 1 - np.exp(
        -240 / (out.beta_h_uncens + 0.5 + dur) * out.c_sess_now)
    return out


def main():
    """Compute and save the structural features."""
    snap = pd.read_parquet(OUT / "train_features.parquet",
                           columns=["userId", "cutoff"])
    tr = bf.load(bf.DATA / "train.parquet")
    conv = bf.gateway_conversion(tr, before=bf.TEST_CUTOFF)
    s = sessions_table(tr, conv)
    del tr
    prior = priors(s)
    parts = []
    for c in sorted(snap.cutoff.unique()):
        c = pd.Timestamp(c)
        u = snap.userId[snap.cutoff == c].to_numpy()
        df = features_at(s, c, u, prior).assign(cutoff=c)
        parts.append(df.rename_axis("userId").reset_index())
    pd.concat(parts).to_parquet(OUT / "structural_train.parquet",
                                index=False)

    te = bf.load(bf.DATA / "test.parquet")
    users = pd.read_parquet(OUT / "test_features.parquet",
                            columns=["userId"]).userId.to_numpy()
    features_at(sessions_table(te, conv), bf.TEST_CUTOFF, users, prior) \
        .rename_axis("userId").reset_index() \
        .to_parquet(OUT / "structural_test.parquet", index=False)
    print("structural features saved")


if __name__ == "__main__":
    main()
