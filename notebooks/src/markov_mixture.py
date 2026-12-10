"""Find the user types WITHOUT labels: a mixture of Markov chains.

The data come from the EventSim simulator, where each user type has its
own page -> next page transition matrix. We model each user as a
sequence of transitions (page, level) -> next page, drawn from one of K
unknown matrices. The EM algorithm estimates the K matrices and, for
each user, P(type = k | their transitions). No target and no row index
are used, only the behaviour.

The matrices are learnt on the training logs; for each snapshot the
type probabilities only use the transitions BEFORE the cutoff.

Outputs: output/mix_train.parquet, output/mix_test.parquet
Usage: python markov_mixture.py
"""
import warnings

import numpy as np
import pandas as pd

import build_features as bf
from build_features import OUT

warnings.filterwarnings("ignore")
K = 4          # number of user types
SEEDS = 5      # random starts of EM (we keep the best likelihood)
ALPHA = 0.5    # smoothing of the transition matrices
N_ITER = 150


def transitions(path):
    """Return one row per (page, level) -> next page transition."""
    df = pd.read_parquet(path, columns=["userId", "ts", "page", "sessionId",
                                        "itemInSession", "auth", "level"])
    df = df[(df.auth == "Logged In") & (df.userId != bf.PLACEHOLDER_USER)]
    df = df.sort_values(["userId", "ts", "itemInSession"], kind="stable")
    page = df.page.astype(str).to_numpy()
    same = (df.userId.eq(df.userId.shift(-1))
            & df.sessionId.eq(df.sessionId.shift(-1))).to_numpy()
    nxt = np.where(same, np.roll(page, -1), "END")
    # Transitions from or to the Cancel pages are removed (target)
    keep = (~np.isin(page, bf.LEAK_PAGES)) & (~np.isin(nxt, bf.LEAK_PAGES))
    return pd.DataFrame({
        "userId": df.userId.to_numpy()[keep],
        "time": pd.to_datetime(df.ts.to_numpy()[keep], unit="ms"),
        "src": page[keep],
        "lvl": df.level.astype(str).to_numpy()[keep],
        "nxt": nxt[keep]})


def encode(t, src_ix, tgt_ix):
    """Give each transition a column number in the count matrix."""
    s = t.src.map(src_ix).to_numpy()
    g = t.nxt.map(tgt_ix).to_numpy()
    paid = (t.lvl == "paid").to_numpy().astype(int)
    ok = ~(pd.isna(s) | pd.isna(g))
    code = (s[ok].astype(int) * 2 + paid[ok]) * len(tgt_ix) \
        + g[ok].astype(int)
    return code, ok


def count_matrix(codes, user_ix, n_users, n_cols):
    """Count the transitions of each user (users x transitions)."""
    counts = np.bincount(user_ix * n_cols + codes,
                         minlength=n_users * n_cols)
    return counts.reshape(n_users, n_cols).astype(np.float32)


def posterior(C, pi, log_theta):
    """Return P(type = k | transitions) for each user."""
    L = C @ log_theta.T + np.log(pi)
    L -= L.max(axis=1, keepdims=True)
    R = np.exp(L)
    return R / R.sum(axis=1, keepdims=True)


def em(C, n_src, n_tgt, rng):
    """Fit the mixture with EM; return weights, log matrices, likelihood."""
    R = rng.dirichlet(np.ones(K), size=C.shape[0])
    for _ in range(N_ITER):
        # M step: type weights and smoothed transition matrices
        pi = R.mean(axis=0)
        theta = (R.T @ C).reshape(K, n_src, n_tgt) + ALPHA
        theta /= theta.sum(axis=2, keepdims=True)
        log_theta = np.log(theta).reshape(K, -1)
        # E step: probability of each type for each user
        L = C @ log_theta.T + np.log(pi)
        m = L.max(axis=1, keepdims=True)
        R = np.exp(L - m)
        s = R.sum(axis=1, keepdims=True)
        R /= s
        loglik = (m[:, 0] + np.log(s[:, 0])).sum()
    return pi, log_theta, loglik


def main():
    """Fit the mixture and save the type probabilities."""
    t = transitions(bf.DATA / "train.parquet")
    src_ix = {p: i for i, p in enumerate(sorted(t.src.unique()))}
    tgt_ix = {p: i for i, p in enumerate(sorted(t.nxt.unique()))}
    n_src, n_tgt = 2 * len(src_ix), len(tgt_ix)
    n_cols = n_src * n_tgt
    codes, ok = encode(t, src_ix, tgt_ix)
    t = t[ok]
    t["code"] = codes
    users = np.array(sorted(t.userId.unique()))
    user_ix = pd.Series(np.arange(len(users)), index=users)
    t["u"] = t.userId.map(user_ix).to_numpy()
    C = count_matrix(t.code.to_numpy(), t.u.to_numpy(), len(users), n_cols)

    best = None
    for seed in range(SEEDS):
        pi, log_theta, loglik = em(C, n_src, n_tgt,
                                   np.random.default_rng(seed))
        print(f"seed {seed}: loglik {loglik:,.0f}  pi {np.round(pi, 3)}",
              flush=True)
        if best is None or loglik > best[2]:
            best = (pi, log_theta, loglik)
    pi, log_theta, _ = best
    cols = [f"mix_{k}" for k in range(K)]

    # Training snapshots: only the transitions before each cutoff
    snap = pd.read_parquet(OUT / "train_features.parquet",
                           columns=["userId", "cutoff"])
    parts = []
    for c in sorted(snap.cutoff.unique()):
        c = pd.Timestamp(c)
        e = t[t.time < c]
        Cc = count_matrix(e.code.to_numpy(), e.u.to_numpy(), len(users),
                          n_cols)
        u = snap.userId[snap.cutoff == c].to_numpy()
        rows = user_ix.reindex(u).to_numpy()
        df = pd.DataFrame(posterior(Cc, pi, log_theta)[rows], columns=cols)
        df["userId"] = u
        df["cutoff"] = c
        df["mix_n_trans"] = Cc.sum(axis=1)[rows]
        parts.append(df)
    pd.concat(parts).to_parquet(OUT / "mix_train.parquet", index=False)

    # Test users (the test logs stop at the cutoff)
    tt = transitions(bf.DATA / "test.parquet")
    tcodes, tok = encode(tt, src_ix, tgt_ix)
    tt = tt[tok]
    test_users = pd.read_parquet(OUT / "test_features.parquet",
                                 columns=["userId"]).userId.to_numpy()
    test_ix = pd.Series(np.arange(len(test_users)), index=test_users)
    m = tt.userId.isin(test_ix.index).to_numpy()
    Ct = count_matrix(tcodes[m], tt.userId[m].map(test_ix).to_numpy(),
                      len(test_users), n_cols)
    out = pd.DataFrame(posterior(Ct, pi, log_theta), columns=cols)
    out["userId"] = test_users
    out["mix_n_trans"] = Ct.sum(axis=1)
    out.to_parquet(OUT / "mix_test.parquet", index=False)
    print("test type shares:", out[cols].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
