"""
V8 : un seul LightGBM, 60 features, seuil 0.5, moyenne de 5 graines.

Nouveautés par rapport à la V3 (0.70705 sur Kaggle) -> V8 (0.71106) :
- build_features.py : les priors de lissage des taux par niveau sont calculés UNE fois
  sur le train (avant : recalculés sur chaque cutoff et sur le test -> features non
  comparables entre train et test).
- markov_mixture.py : type d'utilisateur retrouvé SANS étiquette (mélange de chaînes de
  Markov sur les transitions page -> page suivante, algorithme EM).
- typed_hazard.py : conversion passerelle -> Cancel estimée par type (hors-fold).
- structural_features.py : rythme de sessions propre à chaque utilisateur (comme dans le
  simulateur EventSim), nombre de sessions attendues dans les 10 jours.
Validation par utilisateurs (user_cv.py) : AUC 0.7838 / BA 0.7147 contre 0.7712 / 0.7093.

Usage : python build_features.py ; python event_propensity.py ; python markov_mixture.py ;
        python typed_hazard.py ; python structural_features.py ; python train_final.py
"""
import warnings

import numpy as np
import pandas as pd

from build_features import DATA
from compare_models import OUT, load_data, select_features
from user_cv import lgbm, top_k_features

warnings.filterwarnings("ignore")
TOP_K = 60
THRESHOLD = 0.5
SEEDS = [0, 1, 2, 3, 4]
EXTRA_BLOCKS = ["mix", "typed", "structural"]


def main():
    tr, te = load_data(with_exposure=False, with_extra=False)
    for name in EXTRA_BLOCKS:
        tr = tr.merge(pd.read_parquet(OUT / f"{name}_train.parquet"), on=["userId", "cutoff"], how="left")
        te = te.merge(pd.read_parquet(OUT / f"{name}_test.parquet"), on="userId", how="left")
    X_tr, X_te = select_features(tr), select_features(te)
    y = tr.target.to_numpy()

    cols = top_k_features(X_tr, y, TOP_K)
    pd.Series(cols, name="feature").to_csv(OUT / "selected_features.csv", index=False)
    print(f"{TOP_K} features retenues (output/selected_features.csv) ; top 10 :", cols[:10])

    probs = []
    for s in SEEDS:
        m = lgbm(random_state=s)
        m.fit(X_tr[cols], y)
        probs.append(m.predict_proba(X_te[cols])[:, 1])
    p_test = np.mean(probs, axis=0)

    pred = pd.DataFrame({"id": te.userId.astype(str), "target": (p_test >= THRESHOLD).astype(int),
                         "proba": p_test})
    sub_ids = pd.read_csv(DATA / "example_submission.csv").id.astype(str)
    sub = pd.DataFrame({"id": sub_ids}).merge(pred, on="id", how="left")
    sub["target"] = sub.target.fillna(0).astype(int)       # 1261737 (anonymes) -> 0
    sub[["id", "target"]].to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / "test_probabilities.csv", index=False)
    print(f"submission.csv écrit : {len(sub)} lignes, {sub.target.mean():.1%} prédits churners")


if __name__ == "__main__":
    main()
