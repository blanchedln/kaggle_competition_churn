"""
Type d'utilisateur retrouvé SANS étiquette et SANS l'index : mélange de chaînes de Markov.

EventSim génère chaque utilisateur avec une matrice de transitions page -> page propre à sa
"config" (son type). On modélise un utilisateur comme une suite de transitions
(page, niveau) -> page suivante, issue d'une des K matrices inconnues ; l'algorithme EM
estime à la fois les K matrices et, pour chaque utilisateur, P(type = k | ses transitions).
Aucune cible, aucun index : uniquement le comportement.

Les matrices sont apprises sur les historiques du train (jusqu'au 20/11) ; pour chaque
snapshot, la probabilité de type est recalculée avec les seules transitions AVANT le cutoff.
Sorties : output/mix_train.parquet, output/mix_test.parquet
"""
import warnings
import numpy as np
import pandas as pd
import build_features as bf
from compare_models import OUT

warnings.filterwarnings("ignore")
K = 4
SEEDS = 5
ALPHA = 0.5          # lissage de Dirichlet des matrices


def transitions(path):
    df = pd.read_parquet(path, columns=["userId", "ts", "page", "sessionId", "itemInSession", "auth", "level"])
    df = df[(df.auth == "Logged In") & (df.userId != bf.PLACEHOLDER_USER)]
    df = df.sort_values(["userId", "ts", "itemInSession"], kind="stable")
    page = df.page.astype(str).to_numpy()
    same = (df.userId.eq(df.userId.shift(-1)) & df.sessionId.eq(df.sessionId.shift(-1))).to_numpy()
    nxt = np.where(same, np.roll(page, -1), "END")
    keep = ~np.isin(page, list(bf.LEAK_PAGES)) & ~np.isin(nxt, list(bf.LEAK_PAGES))
    return pd.DataFrame({"userId": df.userId.to_numpy()[keep], "time": pd.to_datetime(df.ts.to_numpy()[keep], unit="ms"),
                         "src": page[keep], "lvl": df.level.astype(str).to_numpy()[keep], "nxt": nxt[keep]})


def encode(t, src_ix, tgt_ix):
    s = t.src.map(src_ix).to_numpy(); g = t.nxt.map(tgt_ix).to_numpy()
    lv = (t.lvl == "paid").to_numpy().astype(int)
    ok = ~(pd.isna(s) | pd.isna(g))
    return ((s[ok].astype(int) * 2 + lv[ok]) * len(tgt_ix) + g[ok].astype(int)), ok


def count_matrix(codes, uidx, n_users, n_cols):
    return np.bincount(uidx * n_cols + codes, minlength=n_users * n_cols).reshape(n_users, n_cols).astype(np.float32)


def loglik(C, logth):
    return C @ logth.T                                  # (users, K)


def em(C, n_src2, n_tgt, rng, iters=150):
    n = C.shape[0]
    R = rng.dirichlet(np.ones(K), size=n)
    for it in range(iters):
        pi = R.mean(0)
        th = (R.T @ C).reshape(K, n_src2, n_tgt) + ALPHA
        th /= th.sum(2, keepdims=True)
        logth = np.log(th).reshape(K, -1)
        L = loglik(C, logth) + np.log(pi)
        m = L.max(1, keepdims=True)
        R = np.exp(L - m); s = R.sum(1, keepdims=True); R /= s
        ll = (m[:, 0] + np.log(s[:, 0])).sum()
    return pi, logth, ll, R


def posterior(C, pi, logth):
    L = loglik(C, logth) + np.log(pi)
    L -= L.max(1, keepdims=True)
    R = np.exp(L); return R / R.sum(1, keepdims=True)


def main():
    t = transitions(bf.DATA / "train.parquet")
    srcs = sorted(t.src.unique()); tgts = sorted(t.nxt.unique())
    src_ix = {p: i for i, p in enumerate(srcs)}; tgt_ix = {p: i for i, p in enumerate(tgts)}
    n_src2, n_tgt = 2 * len(srcs), len(tgts); n_cols = n_src2 * n_tgt
    codes, ok = encode(t, src_ix, tgt_ix)
    t = t[ok]; t["code"] = codes
    users = np.array(sorted(t.userId.unique())); uix = pd.Series(np.arange(len(users)), index=users)
    t["u"] = t.userId.map(uix).to_numpy()
    C = count_matrix(t.code.to_numpy(), t.u.to_numpy(), len(users), n_cols)
    best = None
    for sd in range(SEEDS):
        pi, logth, ll, R = em(C, n_src2, n_tgt, np.random.default_rng(sd))
        print(f"seed {sd}: loglik {ll:,.0f}  pi {np.round(pi, 3)}", flush=True)
        if best is None or ll > best[2]: best = (pi, logth, ll, R)
    pi, logth, _, R = best
    np.savez(OUT / "mix_params.npz", pi=pi, logth=logth)

    snap = pd.read_parquet(OUT / "train_features.parquet", columns=["userId", "cutoff"])
    cols = [f"mix_{k}" for k in range(K)]
    parts = []
    for c in sorted(snap.cutoff.unique()):
        c = pd.Timestamp(c)
        e = t[t.time < c]
        Cc = count_matrix(e.code.to_numpy(), e.u.to_numpy(), len(users), n_cols)
        P = posterior(Cc, pi, logth)
        u = snap.userId[snap.cutoff == c].to_numpy()
        df = pd.DataFrame(P[uix.reindex(u).to_numpy()], columns=cols); df["userId"] = u; df["cutoff"] = c
        df["mix_n_trans"] = Cc.sum(1)[uix.reindex(u).to_numpy()]
        parts.append(df)
    pd.concat(parts).to_parquet(OUT / "mix_train.parquet", index=False)
    tt = transitions(bf.DATA / "test.parquet")
    tcodes, tok = encode(tt, src_ix, tgt_ix); tt = tt[tok]
    tu = pd.read_parquet(OUT / "test_features.parquet", columns=["userId"]).userId.to_numpy()
    tix = pd.Series(np.arange(len(tu)), index=tu)
    m = tt.userId.isin(tix.index).to_numpy()
    Ct = count_matrix(tcodes[m], tt.userId[m].map(tix).to_numpy(), len(tu), n_cols)
    out = pd.DataFrame(posterior(Ct, pi, logth), columns=cols); out["userId"] = tu; out["mix_n_trans"] = Ct.sum(1)
    out.to_parquet(OUT / "mix_test.parquet", index=False)
    print("test type mix:", out[cols].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
