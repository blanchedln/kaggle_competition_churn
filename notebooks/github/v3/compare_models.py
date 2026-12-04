"""
Compare les modèles de classification les plus connus sur le dataset de churn.

Validation TEMPORELLE (comme le vrai test) : on entraîne sur les coupures passées
et on valide sur une coupure future dont les utilisateurs n'ont pas de fuite.
  fold 1 : train cutoffs <= 21/10  -> valid cutoff 31/10
  fold 2 : train cutoffs <= 26/10  -> valid cutoff 05/11
  fold 3 : train cutoffs <= 31/10  -> valid cutoff 10/11

Déséquilibre (~5 % de churners) : chaque modèle est pondéré (class_weight,
scale_pos_weight, auto_class_weights...). Les modèles sans pondération possible
(kNN, MLP, Naive Bayes) sont rattrapés par le réglage du seuil.

Réglage du seuil SANS tricher : pour noter le fold k, le seuil est choisi sur
les prédictions des AUTRES folds, puis appliqué au fold k.

Sortie : output/model_comparison.csv + output/oof_predictions.parquet
Usage  : python compare_models.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "output"
T = pd.Timestamp
FOLDS = [(T("2018-10-21"), T("2018-10-31")),
         (T("2018-10-26"), T("2018-11-05")),
         (T("2018-10-31"), T("2018-11-10"))]
SEED = 42


def scaled(model):
    # Les modèles linéaires / à distance ont besoin de features à la même échelle ;
    # QuantileTransformer écrase aussi les valeurs extrêmes (comptes très étalés).
    return make_pipeline(QuantileTransformer(output_distribution="normal", random_state=SEED), model)


def make_models(spw: float) -> dict:
    """spw = ratio négatifs/positifs, utilisé par les boostings pour le déséquilibre."""
    return {
        "LogisticRegression": scaled(LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
        "NaiveBayes": scaled(GaussianNB(priors=[0.5, 0.5])),
        "KNN": scaled(KNeighborsClassifier(n_neighbors=200, weights="distance", n_jobs=-1)),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=100,
                                               class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features=0.3,
                                               class_weight="balanced_subsample", n_jobs=-1,
                                               random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, max_features=0.5,
                                           class_weight="balanced_subsample", n_jobs=-1,
                                           random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=500, max_leaf_nodes=15, min_samples_leaf=50,
            l2_regularization=5, class_weight="balanced", random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.5, min_child_weight=20, reg_lambda=5,
                                 scale_pos_weight=spw, n_jobs=-1, random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=50, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=5, scale_pos_weight=spw,
                                   n_jobs=-1, random_state=SEED, verbose=-1),
        # depth=6 / lr=0.05 sur-apprenait (AUC 0.717) ; version plus régularisée -> AUC 0.760
        "CatBoost": CatBoostClassifier(iterations=600, learning_rate=0.03, depth=4, l2_leaf_reg=10,
                                       auto_class_weights="Balanced", random_seed=SEED, verbose=0,
                                       thread_count=-1),
        "MLP": scaled(MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                    max_iter=200, random_state=SEED)),
    }


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les features qui dépendent de la LONGUEUR de l'historique.

    Le test a ~45 jours d'historique contre ~33 pour les coupures du train : les comptes
    cumulés (n_songs, n_thumbs_down...) y sont 1.6x plus grands, ce qui gonfle les
    prédictions sans que la validation temporelle ne le voie. On garde les taux
    (par jour / par chanson) et les fenêtres fixes (3/7/14 derniers jours).
    """
    cumul = [c for c in df.columns if c.startswith("n_")]
    cumul += ["listen_hours", "artist_diversity", "days_observed"]
    # account_age_days : mécaniquement +10 jours au test (cutoff plus tardif) -> 1re source
    # de décalage restante en validation adversariale ; l'info "nouvel utilisateur" reste via
    # registered_before_window et days_observed_cap10.
    cumul += ["account_age_days"]
    # Maxima sur toutes les sessions : grandissent avec le nombre de sessions observées
    cumul += ["max_ads_in_session", "max_thumbs_down_in_session"]
    out = df.drop(columns=[c for c in cumul if c in df.columns] +
                  [c for c in ("userId", "cutoff", "target") if c in df.columns])
    # On garde seulement l'info "nouvel utilisateur" (< 10 jours observés), comparable partout
    out["days_observed_cap10"] = df.days_observed.clip(upper=10)
    return out.astype("float32")


def load_data(with_propensity: bool = True, with_exposure: bool = True, with_extra: bool = True):
    """Charge train/test ; ajoute les sorties d'event_propensity.py et d'exposure_model.py
    (features "méta", prédites hors-fold par utilisateur) si elles existent."""
    tr = pd.read_parquet(OUT / "train_features.parquet")
    te = pd.read_parquet(OUT / "test_features.parquet")
    extras = []
    if with_propensity:
        extras.append("propensity")
    if with_exposure:
        extras.append("exposure")
    if with_extra:
        extras.append("extra")
    for name in extras:
        if (OUT / f"{name}_train.parquet").exists():
            tr = tr.merge(pd.read_parquet(OUT / f"{name}_train.parquet"),
                          on=["userId", "cutoff"], how="left")
            te = te.merge(pd.read_parquet(OUT / f"{name}_test.parquet"), on="userId", how="left")
    return tr, te


def best_threshold(y, p):
    """Seuil qui maximise la balanced accuracy (recherche sur les quantiles des scores)."""
    cands = np.unique(np.quantile(p, np.linspace(0.30, 0.99, 140)))
    scores = [balanced_accuracy_score(y, p >= t) for t in cands]
    return cands[int(np.argmax(scores))]


def main():
    tr, _ = load_data()
    X = select_features(tr)
    print(f"{X.shape[1]} features, {len(tr)} lignes\n")

    oof = {}                      # (modèle, fold) -> probas sur la validation
    rows = []
    # Optionnel : python compare_models.py CatBoost XGBoost ...  (sous-ensemble de modèles)
    names = [a for a in sys.argv[1:] if a in make_models(1.0)] or list(make_models(1.0))
    for name in names:
        t0 = time.time()
        for k, (last_train, valid_cut) in enumerate(FOLDS):
            itr = (tr.cutoff <= last_train).to_numpy()
            iva = (tr.cutoff == valid_cut).to_numpy()
            y_tr = tr.target[itr]
            spw = (1 - y_tr.mean()) / y_tr.mean()
            model = make_models(spw)[name]
            model.fit(X[itr], y_tr)
            oof[(name, k)] = model.predict_proba(X[iva])[:, 1]
        # --- évaluation honnête du seuil : choisi sur les autres folds ----------
        aucs, ba05, ba_tuned, thr = [], [], [], []
        for k, (_, valid_cut) in enumerate(FOLDS):
            y = tr.target[tr.cutoff == valid_cut].to_numpy()
            p = oof[(name, k)]
            others_y = np.concatenate([tr.target[tr.cutoff == FOLDS[j][1]] for j in range(3) if j != k])
            others_p = np.concatenate([oof[(name, j)] for j in range(3) if j != k])
            t = best_threshold(others_y, others_p)
            aucs.append(roc_auc_score(y, p))
            ba05.append(balanced_accuracy_score(y, p >= 0.5))
            ba_tuned.append(balanced_accuracy_score(y, p >= t))
            thr.append(t)
        rows.append({"model": name, "AUC": np.mean(aucs), "BA@0.5": np.mean(ba05),
                     "BA_seuil_regle": np.mean(ba_tuned), "BA_std": np.std(ba_tuned),
                     "seuil_moyen": np.mean(thr), "minutes": (time.time() - t0) / 60})
        r = rows[-1]
        print(f"{name:22s} AUC={r['AUC']:.4f}  BA@0.5={r['BA@0.5']:.4f}  "
              f"BA seuil réglé={r['BA_seuil_regle']:.4f} (±{r['BA_std']:.3f})  "
              f"seuil={r['seuil_moyen']:.3f}  [{r['minutes']:.1f} min]")

    res = pd.DataFrame(rows).sort_values("BA_seuil_regle", ascending=False)
    res.to_csv(OUT / "model_comparison.csv", index=False)
    # Sauvegarde des prédictions out-of-fold (pour tester des ensembles)
    recs = []
    for k, (_, valid_cut) in enumerate(FOLDS):
        sub = tr.loc[tr.cutoff == valid_cut, ["userId", "cutoff", "target"]].copy()
        for name in res.model:
            sub[name] = oof[(name, k)]
        sub["fold"] = k
        recs.append(sub)
    pd.concat(recs).to_parquet(OUT / "oof_predictions.parquet", index=False)
    print("\nClassement :\n", res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
