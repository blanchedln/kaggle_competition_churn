"""
Validation qui imite le VRAI test : d'autres utilisateurs, à la même date.

Le test Kaggle = des utilisateurs jamais vus, coupés au 20/11, avec un historique long.
=> GroupKFold par userId (5 folds) : on entraîne sur toutes les coupures des utilisateurs
   des 4 autres folds, et on valide sur les utilisateurs mis de côté, aux coupures les
   plus tardives (06/11 -> 10/11 : historique le plus proche du test).

La balanced accuracy est mesurée au seuil 0.5 : avec un modèle pondéré pour équilibrer
les classes, c'est le seuil théoriquement optimal pour la BA, quelle que soit la
proportion de churners dans le test (qui semble enrichi en churners).

Usage : python user_cv.py
"""
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from compare_models import load_data, select_features

warnings.filterwarnings("ignore")
VALID_CUTOFFS = pd.date_range("2018-11-06", "2018-11-10", freq="1D")
FIVE_DAY = pd.date_range("2018-10-11", "2018-11-10", freq="5D")

NEW_BLOCKS = ("rate_", "rel_", "songs_share_", "hazard_profile", "p_churn10_profile",
              "paid_ads", "gateway_decay", "hazard_decay", "songs_decay", "last_sess",
              "hazard_fatigue", "p_churn10_fatigue", "ads_per_session", "frac_sessions_3plus",
              "prop_", "hazard_prop", "p_churn10_prop")


def lgbm(**kw):
    params = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                  subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10,
                  is_unbalance=True, n_jobs=-1, verbose=-1, random_state=42)
    params.update(kw)
    return LGBMClassifier(**params)


def top_k_features(X, y, k):
    """Les k features au plus fort gain dans un LightGBM (sélection SANS les données de valid)."""
    m = lgbm()
    m.fit(X, y)
    imp = pd.Series(m.booster_.feature_importance("gain"), X.columns)
    return list(imp.sort_values(ascending=False).index[:k])


def user_cv(tr, X, make_model, train_mask=None, n_folds=5, return_pred=False, select_k=None,
            weights=None):
    users = tr.userId.to_numpy()
    y = tr.target.to_numpy()
    is_valid_cut = tr.cutoff.isin(VALID_CUTOFFS).to_numpy()
    train_mask = np.ones(len(tr), bool) if train_mask is None else train_mask
    pred = np.full(len(tr), np.nan)
    for k, (itr, iva) in enumerate(GroupKFold(n_folds).split(X, y, users)):
        itr = itr[train_mask[itr]]
        iva = iva[is_valid_cut[iva]]
        cols = top_k_features(X.iloc[itr], y[itr], select_k) if select_k else list(X.columns)
        m = make_model()
        if weights is None:
            m.fit(X.iloc[itr][cols], y[itr])
        else:
            m.fit(X.iloc[itr][cols], y[itr], sample_weight=weights[itr])
        pred[iva] = m.predict_proba(X.iloc[iva][cols])[:, 1]
    ok = ~np.isnan(pred)
    yv, pv = y[ok], pred[ok]
    # BA par coupure de validation (chaque coupure = une "situation de test")
    bas = [balanced_accuracy_score(yv[c], pv[c] >= 0.5)
           for c in [(tr.cutoff[ok] == d).to_numpy() for d in VALID_CUTOFFS]]
    res = dict(AUC=roc_auc_score(yv, pv), BA=np.mean(bas), BA_std=np.std(bas),
               flagged=(pv >= 0.5).mean())
    return (res, pred) if return_pred else res


def show(label, res, t0):
    print(f"{label:48s} AUC={res['AUC']:.4f}  BA@0.5={res['BA']:.4f} ±{res['BA_std']:.3f}  "
          f"flag={res['flagged']:.2f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)


def main():
    tr, _ = load_data()
    X = select_features(tr)
    v1 = [c for c in X.columns if not c.startswith(NEW_BLOCKS)]
    five = tr.cutoff.isin(FIVE_DAY).to_numpy() | tr.cutoff.isin(VALID_CUTOFFS).to_numpy()
    five_train = tr.cutoff.isin(FIVE_DAY).to_numpy()
    print(f"{len(v1)} features v1, {X.shape[1]} toutes\n")

    for label, cols, mask in [
        ("v1 features, coupures 5 jours", v1, five_train),
        ("v1 features, coupures quotidiennes", v1, None),
        ("toutes features, coupures 5 jours", list(X.columns), five_train),
        ("toutes features, coupures quotidiennes", list(X.columns), None),
    ]:
        t0 = time.time()
        show(label, user_cv(tr, X[cols], lgbm, train_mask=mask), t0)


if __name__ == "__main__":
    main()
