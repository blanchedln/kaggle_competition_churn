"""
Hazard "typé" : conversion passerelle -> Cancel estimée PAR TYPE (types du mélange de
Markov, trouvés sans étiquette). Un même passage sur Roll Advert vaut ~10x plus pour un type
"risqué" que pour un type "calme". Pour chaque snapshot :
  hazard_typed_X = Σ_k P(type=k | transitions avant cutoff) × Σ_{visites passerelle dans X} conv_k(page, niveau)
Les conv_k sont apprises HORS-FOLD par utilisateur (5 folds) pour le train ; sur tout le
train pour le test.
Sorties : output/typed_train.parquet, output/typed_test.parquet
"""
import warnings
import numpy as np
import pandas as pd
import build_features as bf
from compare_models import OUT
from markov_mixture import K
warnings.filterwarnings("ignore")
N_FOLDS = 5
PRIOR_N = 200     # lissage des conv_k vers la conv globale (en nombre de visites)


def gateway_events(path):
    df = bf.load(path)
    g = df[df.page.isin(bf.GATEWAYS)]
    return pd.DataFrame({"userId": g.userId.to_numpy(), "time": g.time.to_numpy(),
                         "key": (g.page.astype(str) + "|" + g["level"].astype(str)).to_numpy(),
                         "leak": (g.next_page == "LEAK").to_numpy()})


def conv_by_type(ev, R_user):
    w = R_user.reindex(ev.userId).to_numpy()                      # (events, K)
    out = {}
    glob = ev.groupby("key").leak.mean()
    for k in range(K):
        d = pd.DataFrame({"key": ev.key, "w": w[:, k], "wl": w[:, k] * ev.leak})
        s = d.groupby("key")[["w", "wl"]].sum()
        out[k] = (s.wl + PRIOR_N * glob) / (s.w + PRIOR_N)
    return pd.DataFrame(out)                                        # index key, columns k


def feats(ev, mix, cutoff, users, conv):
    e = ev[(ev.time < cutoff) & ev.userId.isin(users)]
    W = conv.reindex(e.key).to_numpy()                              # (events, K)
    out = pd.DataFrame(index=users)
    M = mix.reindex(users)[[f"mix_{k}" for k in range(K)]].to_numpy()
    for name, days in (("hist", None), ("14d", 14), ("7d", 7)):
        m = np.ones(len(e), bool) if days is None else (e.time >= cutoff - pd.Timedelta(days=days)).to_numpy()
        S = pd.DataFrame(W[m], index=e.userId[m]).groupby(level=0).sum().reindex(users).fillna(0).to_numpy()
        h = (S * M).sum(1)
        out[f"hazard_typed_{name}"] = h if days is None else h / days
    # par jour sur l'historique observé
    first = ev[ev.time < cutoff].groupby("userId").time.min().reindex(users)
    days_obs = ((cutoff - first).dt.total_seconds() / 86400).clip(lower=1).fillna(1).to_numpy()
    out["hazard_typed_hist"] = out.hazard_typed_hist / days_obs
    out["p_typed_14d"] = 1 - np.exp(-10 * out.hazard_typed_14d)
    # conv moyenne attendue pour ce type (indépendante de l'activité)
    out["type_risk"] = M @ conv.mean(0).to_numpy()
    return out


def main():
    ev = gateway_events(bf.DATA / "train.parquet")
    mix_tr = pd.read_parquet(OUT / "mix_train.parquet")
    cols = [f"mix_{k}" for k in range(K)]
    # posterior "plein historique" pour estimer conv_k : dernier cutoff dispo de chaque user
    R_user = mix_tr.sort_values("cutoff").groupby("userId")[cols].last()
    users = np.array(sorted(R_user.index))
    fold = pd.Series(np.random.default_rng(0).permutation(len(users)) % N_FOLDS, index=users)
    convs = [conv_by_type(ev[ev.userId.map(fold) != f], R_user) for f in range(N_FOLDS)]
    conv_all = conv_by_type(ev, R_user)
    print("conv par type :\n", conv_all.round(4))
    parts = []
    for c in sorted(mix_tr.cutoff.unique()):
        c = pd.Timestamp(c)
        mc = mix_tr[mix_tr.cutoff == c].set_index("userId")
        for f in range(N_FOLDS):
            u = mc.index[mc.index.map(fold) == f].to_numpy()
            parts.append(feats(ev, mc, c, u, convs[f]).assign(cutoff=c).rename_axis("userId").reset_index())
    pd.concat(parts).to_parquet(OUT / "typed_train.parquet", index=False)
    evt = gateway_events(bf.DATA / "test.parquet")
    mt = pd.read_parquet(OUT / "mix_test.parquet").set_index("userId")
    feats(evt, mt, bf.TEST_CUTOFF, mt.index.to_numpy(), conv_all).rename_axis("userId").reset_index() \
        .to_parquet(OUT / "typed_test.parquet", index=False)
    snap = pd.read_parquet(OUT / "train_features.parquet", columns=["userId", "cutoff", "target"])
    m = snap.merge(pd.read_parquet(OUT / "typed_train.parquet"), on=["userId", "cutoff"])
    from sklearn.metrics import roc_auc_score
    for col in ["hazard_typed_hist", "hazard_typed_14d", "hazard_typed_7d", "p_typed_14d", "type_risk"]:
        print(f"{col:20s} AUC={roc_auc_score(m.target, m[col]):.4f}")


if __name__ == "__main__":
    main()
