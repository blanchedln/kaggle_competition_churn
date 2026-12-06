"""
Modèle "propension" au niveau de l'ÉVÉNEMENT (indice du binôme : face à une même page
passerelle, certains utilisateurs résilient 2 à 6x plus souvent que d'autres).

1. On prend chaque visite d'une page passerelle (Downgrade, Roll Advert, Settings,
   Thumbs Down) du train : ~675 000 événements, dont ~4 200 suivis d'un Cancel.
2. Pour chacun, les features de l'utilisateur AU DÉBUT DE CE JOUR-LÀ (snapshot quotidien
   de build_features.py) + le contexte de l'événement (page, niveau, rang dans la session).
3. Un classifieur apprend P(Cancel juste après | utilisateur, page, contexte).
4. Pour chaque (utilisateur, cutoff), on prédit sa propension face à chaque passerelle,
   au niveau actuel, puis un hazard = Σ fréquence récente × propension.

Anti-fuite : la propension d'un utilisateur du train est prédite par un modèle entraîné
SANS aucun de ses événements (GroupKFold par userId). Pour le test (autres utilisateurs),
on utilise un modèle entraîné sur tout le train.

Sorties : output/propensity_train.parquet, output/propensity_test.parquet
Usage   : python event_propensity.py   (après build_features.py)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import build_features as bf
from compare_models import OUT, select_features

warnings.filterwarnings("ignore")
N_FOLDS = 5
MAX_NEG = 300_000      # sous-échantillonnage des négatifs (vitesse), compensé par un poids


def gateway_events(tr: pd.DataFrame) -> pd.DataFrame:
    g = tr[tr.page.isin(bf.GATEWAYS)].copy()
    sess_key = g.userId.astype(str) + "_" + g.sessionId.astype(str)
    g["rank_in_session"] = g.groupby([sess_key, g.page.astype(str)], observed=True).cumcount() + 1
    g["label"] = (g.next_page == "LEAK").astype("int8")
    g["day"] = g.time.dt.normalize()
    g["ev_page"] = g.page.astype(str)
    g["ev_paid"] = (g["level"].astype(str) == "paid").astype("int8")
    return g[["userId", "time", "day", "ev_page", "ev_paid", "rank_in_session", "itemInSession",
              "hour", "label"]]


def event_matrix(ev: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    X = feats.copy()
    for p in bf.GATEWAYS:
        X[f"ev_is_{bf.slug(p)}"] = (ev.ev_page.to_numpy() == p).astype("float32")
    X["ev_paid"] = ev.ev_paid.to_numpy()
    X["ev_rank_in_session"] = np.minimum(ev.rank_in_session.to_numpy(), 10)
    X["ev_item_in_session"] = ev.itemInSession.to_numpy()
    X["ev_hour"] = ev.hour.to_numpy()
    return X.astype("float32")


def model():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                                          min_samples_leaf=200, l2_regularization=10,
                                          random_state=42)


def propensity_features(m, snap: pd.DataFrame, Xs: pd.DataFrame) -> pd.DataFrame:
    """Propension prédite face à chaque passerelle, au niveau actuel, contexte « typique »."""
    out = pd.DataFrame(index=snap.index)
    paid_now = snap.is_paid_now.to_numpy()
    hazard = np.zeros(len(snap))
    for p in bf.GATEWAYS:
        ev = pd.DataFrame({"ev_page": p, "ev_paid": paid_now, "rank_in_session": 1,
                           "itemInSession": 60, "hour": 12}, index=snap.index)
        prob = m.predict_proba(event_matrix(ev, Xs))[:, 1]
        if p == "Downgrade":                       # page réservée aux abonnés payants
            prob = np.where(paid_now == 1, prob, 0)
        out[f"prop_{bf.slug(p)}"] = prob
        hazard += prob * snap[f"{bf.slug(p)}_last14d_per_day"].to_numpy()
    out["prop_mean"] = out[[f"prop_{bf.slug(p)}" for p in bf.GATEWAYS]].mean(axis=1)
    out["hazard_prop"] = hazard
    out["p_churn10_prop"] = 1 - np.exp(-10 * hazard)
    return out


def main():
    snap = pd.read_parquet(OUT / "train_features.parquet")
    test = pd.read_parquet(OUT / "test_features.parquet")
    Xs, Xt = select_features(snap), select_features(test)

    print("Événements passerelles...")
    tr = bf.load(bf.DATA / "train.parquet")
    ev = gateway_events(tr)
    del tr
    # Features de l'utilisateur au début du jour de l'événement (snapshot du jour, ou le
    # dernier disponible avant : les snapshots s'arrêtent au 10/11)
    ev["day"] = ev.day.astype("datetime64[us]")
    snap["cutoff"] = snap.cutoff.astype("datetime64[us]")
    ev = ev[ev.day >= snap.cutoff.min()].sort_values("day")
    key = snap[["userId", "cutoff"]].reset_index().rename(columns={"index": "row"}) \
        .sort_values("cutoff")
    ev = pd.merge_asof(ev, key, left_on="day", right_on="cutoff", by="userId",
                       direction="backward").dropna(subset=["row"])
    ev["row"] = ev.row.astype(int)
    print(f"{len(ev)} événements, {ev.label.sum()} suivis d'un Cancel")

    # Sous-échantillonnage des négatifs pour la vitesse (poids pour rester calibré)
    rng = np.random.default_rng(42)
    neg = ev.index[ev.label == 0]
    keep_neg = rng.choice(neg, size=min(MAX_NEG, len(neg)), replace=False)
    ev = ev.loc[np.sort(np.r_[ev.index[ev.label == 1], keep_neg])]
    w_neg = len(neg) / len(keep_neg)
    weight = np.where(ev.label == 1, 1.0, w_neg)
    Xe = event_matrix(ev, Xs.iloc[ev.row.to_numpy()].reset_index(drop=True))
    ye = ev.label.to_numpy()

    # --- OOF par utilisateur pour le train ------------------------------------
    users = snap.userId.unique()
    fold_of_user = pd.Series(np.arange(len(users)) % N_FOLDS,
                             index=rng.permutation(users))
    ev_fold = fold_of_user.reindex(ev.userId).to_numpy()
    snap_fold = fold_of_user.reindex(snap.userId).to_numpy()
    parts = []
    for k in range(N_FOLDS):
        m = model()
        m.fit(Xe[ev_fold != k], ye[ev_fold != k], sample_weight=weight[ev_fold != k])
        idx = np.where(snap_fold == k)[0]
        parts.append(propensity_features(m, snap.iloc[idx], Xs.iloc[idx]))
        print(f"  fold {k + 1}/{N_FOLDS} ok", flush=True)
    prop_train = pd.concat(parts).sort_index()
    prop_train.insert(0, "cutoff", snap.cutoff)
    prop_train.insert(0, "userId", snap.userId)
    prop_train.to_parquet(OUT / "propensity_train.parquet", index=False)

    # --- Test : modèle sur tout le train --------------------------------------
    m = model()
    m.fit(Xe, ye, sample_weight=weight)
    prop_test = propensity_features(m, test, Xt)
    prop_test.insert(0, "userId", test.userId)
    prop_test.to_parquet(OUT / "propensity_test.parquet", index=False)
    print("propensions écrites :", prop_train.shape, prop_test.shape)


if __name__ == "__main__":
    main()
