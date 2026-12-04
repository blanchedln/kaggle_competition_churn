"""
Construit le dataset d'entraînement et de test pour la compétition churn (audio streaming).

Tâche : à une date de coupure (cutoff), prédire si un utilisateur va visiter
"Cancellation Confirmation" dans les 10 jours qui suivent.
  - test  : cutoff = 2018-11-20, on prédit le churn du 20 au 30 novembre.
  - train : on ne dispose que des logs, donc on RECRÉE la même situation en
            plaçant plusieurs cutoffs "fictifs" dans la période (snapshots).
            Pour chaque snapshot : features calculées UNIQUEMENT avec les
            événements avant le cutoff, cible = annulation dans les 10 jours après.

Sorties (dossier output/) :
  - train_features.parquet : une ligne par (userId, cutoff), colonne `target`
  - test_features.parquet  : une ligne par userId du test (cutoff 2018-11-20)

Usage : python build_features.py
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# Dossier contenant train.parquet, test.parquet et example_submission.csv
# (par défaut : à côté des scripts ; sinon variable d'environnement CHURN_DATA_DIR)
DATA = Path(os.environ.get("CHURN_DATA_DIR", Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "output"
HORIZON = pd.Timedelta(days=10)
TEST_CUTOFF = pd.Timestamp("2018-11-20")
LOGS_START = pd.Timestamp("2018-10-01")
# Fenêtre d'historique avant chaque cutoff (None = tout l'historique).
# Testé : une fenêtre fixe de 20 jours supprime le décalage de longueur d'historique
# train/test, mais fait perdre de l'info (BA 0.676 vs 0.693) et le test reste prédit à ~43 %
# de churners -> ce n'était pas un artefact : la population du test est plus à risque.
# On garde donc tout l'historique, et les features dépendant de sa longueur sont retirées
# dans compare_models.select_features.
LOOKBACK = None
# Cutoffs du train : tous les 5 jours ; le dernier doit laisser 10 jours de futur observable
TRAIN_CUTOFFS = pd.date_range("2018-10-11", "2018-11-10", freq="5D")

# Pages "passerelles" : les seules pages après lesquelles on observe un clic sur Cancel
GATEWAYS = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]
# Pages qui SONT la cible -> jamais utilisées comme features (fuite)
LEAK_PAGES = ["Cancel", "Cancellation Confirmation"]
# Placeholder du test : toutes les lignes "Logged Out"/"Guest" ont cet id
PLACEHOLDER_USER = "1261737"

PAGES = [
    "NextSong", "Thumbs Up", "Thumbs Down", "Home", "Add to Playlist", "Roll Advert",
    "Add Friend", "Logout", "Downgrade", "Settings", "Help", "Upgrade", "About",
    "Save Settings", "Error", "Submit Upgrade", "Submit Downgrade",
]


def slug(page: str) -> str:
    return page.lower().replace(" ", "_")


# --------------------------------------------------------------------------- #
# Chargement / nettoyage
# --------------------------------------------------------------------------- #
COLS = ["userId", "ts", "page", "level", "gender", "location", "userAgent",
        "registration", "sessionId", "itemInSession", "length", "artist", "auth"]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=COLS)
    # Événements anonymes (non connectés) : inutilisables et absents du train
    df = df[(df.auth != "Logged Out") & (df.auth != "Guest") & (df.userId != PLACEHOLDER_USER)]
    df = df.drop(columns="auth")
    df["time"] = pd.to_datetime(df.ts, unit="ms")
    df = df.sort_values(["userId", "ts", "itemInSession"], kind="stable").reset_index(drop=True)

    # Page suivante dans la MÊME session (ou "END" si la session s'arrête)
    same_user = df.userId.eq(df.userId.shift(-1))
    same_sess = same_user & df.sessionId.eq(df.sessionId.shift(-1))
    df["next_page"] = df.page.shift(-1).where(same_sess, "END")
    # Si la page suivante est Cancel on ne doit pas l'utiliser comme "réaction" (fuite)
    df.loc[df.next_page.isin(LEAK_PAGES), "next_page"] = "LEAK"
    df["page"] = df.page.astype("category")
    df["level"] = df.level.astype("category")
    df["hour"] = df.time.dt.hour.astype("int8")
    df["weekday"] = df.time.dt.weekday.astype("int8")
    return df


def user_agent_features(ua: pd.Series) -> pd.DataFrame:
    ua = ua.fillna("")
    os_ = np.select(
        [ua.str.contains("iPhone|iPad"), ua.str.contains("Android"), ua.str.contains("Windows"),
         ua.str.contains("Macintosh"), ua.str.contains("Linux")],
        ["ios", "android", "windows", "mac", "linux"], "other")
    browser = np.select(
        [ua.str.contains("Firefox"), ua.str.contains("Trident|MSIE"), ua.str.contains("Chrome"),
         ua.str.contains("Safari")],
        ["firefox", "ie", "chrome", "safari"], "other")
    return pd.DataFrame({"os": os_, "browser": browser}, index=ua.index)


# --------------------------------------------------------------------------- #
# Taux de conversion passerelle -> Cancel, par (page, niveau)
# --------------------------------------------------------------------------- #
def gateway_conversion(df: pd.DataFrame, before: pd.Timestamp) -> pd.Series:
    """P(Cancel juste après | page passerelle, level). Estimé sur les événements avant `before`.

    C'est l'indice du binôme : selon le profil (free/paid), la même page passerelle mène
    2 à 6 fois plus souvent à une résiliation (ex : Roll Advert ~0.4% en free, ~2% en paid).
    """
    g = df[(df.time < before) & df.page.isin(GATEWAYS)]
    # next_page == "LEAK" <=> l'utilisateur a cliqué sur Cancel juste après
    conv = (g.next_page == "LEAK").groupby([g.page.astype(str), g.level.astype(str)], observed=True).mean()
    return conv


# --------------------------------------------------------------------------- #
# Features pour un cutoff donné
# --------------------------------------------------------------------------- #
def features_at(df: pd.DataFrame, cutoff: pd.Timestamp, conv: pd.Series) -> pd.DataFrame:
    start = LOGS_START if LOOKBACK is None else cutoff - LOOKBACK
    e = df[(df.time < cutoff) & (df.time >= start) & ~df.page.isin(LEAK_PAGES)]
    e = e.assign(page=e.page.cat.remove_unused_categories())
    grp = e.groupby("userId", sort=True)
    f = pd.DataFrame(index=grp.size().index)
    day = pd.Timedelta(days=1)

    # ---- Profil (statique) -------------------------------------------------
    first = grp.first()
    f["gender_m"] = (first.gender == "M").astype("int8")
    f["state"] = first.location.str.split(", ").str[-1]          # ex "NY-NJ-PA"
    f["city"] = first.location                                     # gardé pour expérimentation
    f = f.join(user_agent_features(first.userAgent))
    f["account_age_days"] = (cutoff - first.registration) / day

    # ---- Fenêtre d'observation / récence -----------------------------------
    t_first, t_last = grp.time.min(), grp.time.max()
    f["days_observed"] = ((cutoff - t_first) / day).clip(lower=1)
    f["days_since_last_event"] = (cutoff - t_last) / day
    # Inscrit avant le début de la fenêtre d'observation ? (sinon : nouvel utilisateur)
    f["registered_before_window"] = (first.registration < start).astype("int8")

    # ---- Volume d'activité -------------------------------------------------
    f["n_events"] = grp.size()
    songs = e[e.page == "NextSong"]
    sg = songs.groupby("userId")
    f["n_songs"] = sg.size().reindex(f.index, fill_value=0)
    f["listen_hours"] = (sg.length.sum() / 3600).reindex(f.index, fill_value=0)
    f["n_artists"] = sg.artist.nunique().reindex(f.index, fill_value=0)
    f["artist_diversity"] = f.n_artists / f.n_songs.clip(lower=1)
    f["avg_song_length"] = sg.length.mean().reindex(f.index)

    sess = e.groupby(["userId", "sessionId"]).agg(start=("time", "min"), end=("time", "max"),
                                                 n=("page", "size"))
    sess["dur_min"] = (sess.end - sess.start) / pd.Timedelta(minutes=1)
    sgrp = sess.groupby(level="userId")
    f["n_sessions"] = sgrp.size()
    f["avg_session_min"] = sgrp.dur_min.mean()
    f["avg_events_per_session"] = sgrp.n.mean()
    f["max_session_min"] = sgrp.dur_min.max()
    # Écart moyen entre sessions (heures)
    gaps = sess.reset_index().sort_values(["userId", "start"])
    gaps["gap_h"] = gaps.groupby("userId").start.diff() / pd.Timedelta(hours=1)
    f["avg_gap_between_sessions_h"] = gaps.groupby("userId").gap_h.mean()

    f["n_active_days"] = e.assign(d=e.time.dt.normalize()).groupby("userId").d.nunique()
    f["active_day_ratio"] = f.n_active_days / f.days_observed.clip(lower=1)

    # Intensités normalisées (évite le biais "historique plus long = plus de comptes")
    f["songs_per_day"] = f.n_songs / f.days_observed
    f["sessions_per_day"] = f.n_sessions / f.days_observed
    f["songs_per_session"] = f.n_songs / f.n_sessions
    f["listen_hours_per_active_day"] = f.listen_hours / f.n_active_days.clip(lower=1)

    # ---- Comptes / taux par page -------------------------------------------
    pc = pd.crosstab(e.userId, e.page).reindex(index=f.index, columns=PAGES, fill_value=0)
    for p in PAGES:
        if p == "NextSong":
            continue
        f[f"n_{slug(p)}"] = pc[p]
        f[f"{slug(p)}_per_100songs"] = 100 * pc[p] / f.n_songs.clip(lower=1)
        f[f"{slug(p)}_per_day"] = pc[p] / f.days_observed
    f["thumbs_down_ratio"] = pc["Thumbs Down"] / (pc["Thumbs Up"] + pc["Thumbs Down"]).clip(lower=1)

    # ---- Fenêtres récentes & tendance --------------------------------------
    for w in (3, 7, 14):
        r = e[e.time >= cutoff - pd.Timedelta(days=w)]
        rg = r.groupby("userId")
        span = f.days_observed.clip(upper=w)
        f[f"songs_last{w}d_per_day"] = (r[r.page == "NextSong"].groupby("userId").size()
                                       .reindex(f.index, fill_value=0) / span)
        f[f"sessions_last{w}d"] = rg.sessionId.nunique().reindex(f.index, fill_value=0)
        if w in (7, 14):
            rpc = pd.crosstab(r.userId, r.page).reindex(index=f.index, columns=PAGES, fill_value=0)
            for p in GATEWAYS + ["Thumbs Up", "Error", "Help", "Submit Downgrade", "Upgrade"]:
                f[f"{slug(p)}_last{w}d_per_day"] = rpc[p] / span
    prev = e[(e.time >= cutoff - pd.Timedelta(days=14)) & (e.time < cutoff - pd.Timedelta(days=7))]
    prev_songs = prev[prev.page == "NextSong"].groupby("userId").size().reindex(f.index, fill_value=0)
    f["songs_trend_7d"] = (f.songs_last7d_per_day * 7 + 1) / (prev_songs + 1)   # >1 = en hausse
    f["songs_recent_vs_overall"] = f.songs_last7d_per_day / f.songs_per_day.clip(lower=1e-3)

    # ---- Abonnement --------------------------------------------------------
    last = grp.last()
    f["is_paid_now"] = (last.level == "paid").astype("int8")
    f["paid_frac"] = (e.level == "paid").groupby(e.userId).mean()
    lvl = e["level"].astype(str)
    lvl_change = lvl.ne(lvl.shift()) & e.userId.eq(e.userId.shift())
    # En taux par jour : un compte brut grandit avec la longueur de l'historique
    f["level_changes_per_day"] = lvl_change.groupby(e.userId).sum() / f.days_observed
    lc_time = e.time.where(lvl_change).groupby(e.userId).max()
    # 99 = aucun changement observé (constante, pour ne pas dépendre de la durée observée)
    f["days_since_level_change"] = ((cutoff - lc_time) / day).reindex(f.index).fillna(99)

    for p in GATEWAYS + ["Submit Downgrade", "Upgrade", "Error", "Help"]:
        t = e.time[e.page == p].groupby(e.userId[e.page == p]).max()
        f[f"days_since_last_{slug(p)}"] = ((cutoff - t) / day).reindex(f.index).fillna(99)

    # ---- Habitudes horaires ------------------------------------------------
    f["night_frac"] = e.hour.lt(6).groupby(e.userId).mean()
    # (weekend_frac retiré : artefact de calendrier, la fenêtre ne contient pas le même
    #  nombre de week-ends selon le cutoff)

    # ---- Réactions aux pages passerelles (comportement "type" d'utilisateur) --
    # Ce que fait l'utilisateur juste APRÈS une passerelle (hors Cancel) révèle son profil
    gw = e[e.page.isin(GATEWAYS) & (e.next_page != "LEAK")]
    reactions = {
        ("Downgrade", "Submit Downgrade"), ("Downgrade", "Logout"), ("Downgrade", "NextSong"),
        ("Downgrade", "END"), ("Roll Advert", "END"), ("Roll Advert", "Upgrade"),
        ("Roll Advert", "Logout"), ("Roll Advert", "NextSong"), ("Settings", "Save Settings"),
        ("Settings", "Help"), ("Settings", "Logout"), ("Thumbs Down", "Logout"),
        ("Thumbs Down", "END"), ("Thumbs Down", "Help"),
    }
    for p, nx in sorted(reactions):
        s = gw[gw.page == p]
        f[f"react_{slug(p)}_to_{slug(nx)}"] = (s.next_page == nx).groupby(s.userId).mean() \
            .reindex(f.index)  # NaN si jamais vu la page : XGBoost gère les NaN

    # ---- Score de risque "passerelle × profil" ------------------------------
    # hazard/jour ≈ Σ_page  fréquence(page)/jour × P(Cancel | page, level)
    gl = e[e.page.isin(GATEWAYS)]
    cnt = gl.groupby(["userId", gl.page.astype(str), gl.level.astype(str)], observed=True).size()
    weight = cnt * conv.reindex(cnt.index.droplevel(0)).fillna(0).to_numpy()
    f["hazard_hist"] = (weight.groupby(level="userId").sum().reindex(f.index, fill_value=0)
                        / f.days_observed)
    # Même chose sur les 7 / 14 derniers jours, avec le niveau ACTUEL (futur proche)
    lvl_now = np.where(f.is_paid_now == 1, "paid", "free")
    for w in (7, 14):
        h = np.zeros(len(f))
        for p in GATEWAYS:
            c_now = np.array([conv.get((p, l), 0.0) for l in lvl_now])
            h += f[f"{slug(p)}_last{w}d_per_day"].to_numpy() * c_now
        f[f"hazard_last{w}d"] = h
    # Probabilité implicite de churn sur 10 jours (modèle de Poisson)
    f["p_churn10_hist"] = 1 - np.exp(-10 * f.hazard_hist)
    f["p_churn10_last7d"] = 1 - np.exp(-10 * f.hazard_last7d)
    f["p_churn10_last14d"] = 1 - np.exp(-10 * f.hazard_last14d)
    # Exposition : nombre de passerelles/jour (le volume brut, indépendamment du profil)
    f["gateways_per_day"] = pc[GATEWAYS].sum(axis=1) / f.days_observed
    f["gateways_per_100songs"] = 100 * pc[GATEWAYS].sum(axis=1) / f.n_songs.clip(lower=1)
    # "Mix" de passerelles : la répartition entre les 4 pages trahit le type d'utilisateur
    n_gw = pc[GATEWAYS].sum(axis=1).clip(lower=1)
    for p in GATEWAYS:
        f[f"share_{slug(p)}_in_gateways"] = pc[p] / n_gw

    # ---- Nettoyage final : prêt pour l'entraînement ---------------------------
    # Localisation retirée : testée en validation, la ville fait chuter l'AUC (0.757 -> 0.72)
    # et l'état aussi (-> 0.745) ; ses taux de conversion ne s'écartent pas du bruit.
    f = f.drop(columns=["city", "state"])
    f = pd.get_dummies(f, columns=["os", "browser"], dtype="int8")
    react_cols = [c for c in f.columns if c.startswith("react_")]
    f[react_cols] = f[react_cols].fillna(-1)          # -1 = n'a jamais vu cette page
    f["avg_gap_between_sessions_h"] = f.avg_gap_between_sessions_h.fillna(f.days_observed * 24)
    f["avg_song_length"] = f.avg_song_length.fillna(0)
    f = f.fillna(0)

    f["cutoff"] = cutoff
    return f.copy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Chargement train...")
    tr = load(DATA / "train.parquet")
    cancel_time = tr[tr.page == "Cancellation Confirmation"].groupby("userId").time.min()

    # Table de conversion estimée sur TOUT le train (huit nombres, constante de "domaine").
    conv = gateway_conversion(tr, before=pd.Timestamp("2018-11-20"))
    print("Taux de conversion passerelle -> Cancel :\n", conv.round(4))

    parts = []
    for c in TRAIN_CUTOFFS:
        # Utilisateurs encore clients au cutoff : pas d'annulation avant
        churned_before = cancel_time.index[cancel_time < c]
        f = features_at(tr[~tr.userId.isin(churned_before)], c, conv)
        ct = cancel_time.reindex(f.index)
        f["target"] = ((ct >= c) & (ct < c + HORIZON)).astype("int8")
        print(f"cutoff {c.date()} : {len(f)} users, churn rate {f.target.mean():.3f}")
        parts.append(f)
    train = pd.concat(parts).reset_index()
    train.to_parquet(OUT / "train_features.parquet", index=False)
    del tr

    print("Chargement test...")
    te = load(DATA / "test.parquet")
    test = features_at(te, TEST_CUTOFF, conv).reset_index()
    # Mêmes colonnes que le train (une modalité os/browser peut manquer d'un côté)
    test = test.reindex(columns=[c for c in train.columns if c != "target"], fill_value=0)
    # Le placeholder (anonymes) est dans la soumission mais n'a aucun événement connecté
    sub_ids = pd.read_csv(DATA / "example_submission.csv").id.astype(str)
    missing = sub_ids[~sub_ids.isin(test.userId)]
    print("ids de soumission sans features (prédire 0) :", list(missing))
    test.to_parquet(OUT / "test_features.parquet", index=False)
    print("train", train.shape, "test", test.shape)


if __name__ == "__main__":
    main()
