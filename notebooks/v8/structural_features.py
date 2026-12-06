"""
Features "structurelles" dérivées du code d'EventSim (le simulateur qui a généré les données).

Dans EventSim :
- chaque utilisateur a son propre temps moyen entre sessions beta_u (tiré au hasard à la
  création) : écart entre sessions = Exp(beta_u) + 30 min ; être silencieux ne veut PAS dire
  "en train de partir", juste que beta_u est grand (processus sans mémoire) ;
- on ne peut résilier que PENDANT une session, juste après une page passerelle, avec une
  probabilité qui dépend du niveau (free/paid) et du type d'utilisateur.
Donc P(churn en 10 j) ≈ 1 - exp(-N_sessions_futures × c_session), avec
  N_sessions_futures ≈ 10 jours / (beta_u + 30 min + durée de session)
  c_session = Σ_passerelles (visites par session au niveau actuel) × conv(page, niveau).
beta_u est estimé par maximum de vraisemblance exponentiel AVEC censure (l'écart en cours
depuis la dernière activité compte comme un écart "au moins aussi long"), lissé vers la
moyenne de la population.

Sorties : output/structural_train.parquet, output/structural_test.parquet
"""
import warnings
import numpy as np
import pandas as pd
import build_features as bf
from compare_models import OUT

warnings.filterwarnings("ignore")
K_GAPS = 3        # lissage de beta_u : poids du prior en nombre d'écarts
K_SESS = 3        # lissage des visites par session (en nombre de sessions)


def sessions_table(df, conv):
    df = df[~df.page.isin(bf.LEAK_PAGES)]
    lvl = df["level"].astype(str)
    is_gw = df.page.isin(bf.GATEWAYS).to_numpy()
    w = np.zeros(len(df))
    key = pd.MultiIndex.from_arrays([df.page.astype(str)[is_gw], lvl[is_gw]])
    w[is_gw] = conv.reindex(key).fillna(0).to_numpy()
    d = pd.DataFrame({"userId": df.userId.to_numpy(), "sessionId": df.sessionId.to_numpy(),
                      "time": df.time.to_numpy(), "paid": (lvl == "paid").to_numpy(),
                      "song": (df.page == "NextSong").to_numpy(), "w": w})
    s = d.groupby(["userId", "sessionId"]).agg(start=("time", "min"), end=("time", "max"),
                                               paid=("paid", "last"), songs=("song", "sum"),
                                               csum=("w", "sum")).reset_index()
    return s.sort_values(["userId", "start"])


def features_at(s, cutoff, users, prior):
    s = s[s.start < cutoff].copy()
    s["end"] = s.end.clip(upper=cutoff)
    s["prev_end"] = s.groupby("userId").end.shift()
    gap = (s.start - s.prev_end).dt.total_seconds() / 3600 - 0.5          # heures, sans les 30 min
    s["gap"] = gap.clip(lower=0)
    s["dur_h"] = (s.end - s.start).dt.total_seconds() / 3600
    g = s.groupby("userId")
    out = pd.DataFrame(index=users)
    n_gaps = g.gap.count().reindex(users).fillna(0)
    sum_gaps = g.gap.sum().reindex(users).fillna(0)
    last_end = g.end.max().reindex(users)
    open_gap = ((cutoff - last_end).dt.total_seconds() / 3600 - 0.5).clip(lower=0).fillna(0)
    # MLE exponentielle censurée : (somme des écarts + écart en cours) / nombre d'écarts observés
    out["beta_h"] = (sum_gaps + open_gap + K_GAPS * prior["beta"]) / (n_gaps + K_GAPS)
    out["beta_h_uncens"] = (sum_gaps + K_GAPS * prior["beta"]) / (n_gaps + K_GAPS)
    out["open_gap_over_beta"] = open_gap / out.beta_h
    dur = g.dur_h.mean().reindex(users).fillna(prior["dur"])
    out["exp_sessions_10d"] = 240 / (out.beta_h + 0.5 + dur)
    paid_now = g.paid.last().reindex(users).fillna(False).to_numpy()
    for L, flag in (("paid", True), ("free", False)):
        sub = s[s.paid == flag].groupby("userId")
        n = sub.size().reindex(users).fillna(0)
        out[f"songs_per_sess_{L}"] = (sub.songs.sum().reindex(users).fillna(0) + K_SESS * prior[f"songs_{L}"]) / (n + K_SESS)
        out[f"c_sess_{L}"] = (sub.csum.sum().reindex(users).fillna(0) + K_SESS * prior[f"c_{L}"]) / (n + K_SESS)
    out["c_sess_now"] = np.where(paid_now, out.c_sess_paid, out.c_sess_free)
    out["exp_cancels_10d"] = out.exp_sessions_10d * out.c_sess_now
    out["p_struct"] = 1 - np.exp(-out.exp_cancels_10d)
    # variante : nombre de sessions futures ~ Poisson -> même formule ; variante sans censure
    out["p_struct_uncens"] = 1 - np.exp(-240 / (out.beta_h_uncens + 0.5 + dur) * out.c_sess_now)
    return out


def priors(s):
    s = s.sort_values(["userId", "start"]).copy()
    gap = (s.start - s.groupby("userId").end.shift()).dt.total_seconds() / 3600 - 0.5
    p = {"beta": gap.clip(lower=0).median(), "dur": ((s.end - s.start).dt.total_seconds() / 3600).mean()}
    for L, flag in (("paid", True), ("free", False)):
        p[f"songs_{L}"] = s[s.paid == flag].songs.mean()
        p[f"c_{L}"] = s[s.paid == flag].csum.mean()
    return p


def main():
    snap = pd.read_parquet(OUT / "train_features.parquet", columns=["userId", "cutoff", "target"])
    tr = bf.load(bf.DATA / "train.parquet")
    conv = bf.gateway_conversion(tr, before=bf.TEST_CUTOFF)
    s = sessions_table(tr, conv); del tr
    pr = priors(s); print("priors:", {k: round(v, 4) for k, v in pr.items()})
    parts = []
    for c in sorted(snap.cutoff.unique()):
        c = pd.Timestamp(c)
        u = snap.userId[snap.cutoff == c].to_numpy()
        parts.append(features_at(s, c, u, pr).assign(cutoff=c).rename_axis("userId").reset_index())
    f = pd.concat(parts); f.to_parquet(OUT / "structural_train.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    m = snap.merge(f, on=["userId", "cutoff"])
    for col in ["p_struct", "p_struct_uncens", "exp_sessions_10d", "c_sess_now"]:
        print(f"{col:18s} AUC={roc_auc_score(m.target, m[col]):.4f}")
    te = bf.load(bf.DATA / "test.parquet")
    users = pd.read_parquet(OUT / "test_features.parquet", columns=["userId"]).userId.to_numpy()
    features_at(sessions_table(te, conv), bf.TEST_CUTOFF, users, pr).rename_axis("userId").reset_index() \
        .to_parquet(OUT / "structural_test.parquet", index=False)
    print("structural features écrites")


if __name__ == "__main__":
    main()
