"""
Modèle final : un SEUL LightGBM, sur les 60 features les plus utiles, seuil 0.5.

Pourquoi ce choix (v3), après la v2 (ensemble, 213 features, seuil réglé -> 0.68 sur Kaggle) :
- Validation qui imite le test (user_cv.py : autres utilisateurs, même date) :
    213 features -> BA 0.702 ; top 60 (sélection faite dans chaque fold) -> BA 0.709.
- LightGBM pondéré (is_unbalance) : son meilleur seuil en validation est ~0.49-0.50.
  Théoriquement, avec des classes équilibrées par pondération, 0.5 est le seuil optimal
  pour la balanced accuracy QUELLE QUE SOIT la proportion de churners du test (qui semble
  enrichi, ~40 % de churners). La v2 utilisait un seuil réglé à 0.466 et marquait 47 % du
  test comme churners (probablement trop de faux positifs).
- Moyenne de 5 graines aléatoires : même modèle, prédictions plus stables.

Usage : python train_final.py   (après build_features.py et event_propensity.py)
"""
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from build_features import DATA
from compare_models import OUT, load_data, select_features
from user_cv import lgbm, top_k_features

warnings.filterwarnings("ignore")
TOP_K = 60
THRESHOLD = 0.5
SEEDS = [0, 1, 2, 3, 4]
WITH_CATBOOST = False    # False = V3 (LightGBM seul, 0.70705 sur Kaggle) ; True = V4


def main():
    # Exposition future, skips et goûts musicaux testés : aucun gain en validation -> exclus
    tr, te = load_data(with_exposure=False, with_extra=False)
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
    if WITH_CATBOOST:
        # v4 : moyenne LightGBM + CatBoost (tous deux équilibrés -> seuil 0.5 inchangé)
        # validation par utilisateurs : BA 0.7114 contre 0.7097 pour LightGBM seul
        cb = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=4, l2_leaf_reg=10,
                                auto_class_weights="Balanced", random_seed=0, verbose=0,
                                thread_count=-1)
        cb.fit(X_tr[cols], y)
        p_test = (p_test + cb.predict_proba(X_te[cols])[:, 1]) / 2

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
