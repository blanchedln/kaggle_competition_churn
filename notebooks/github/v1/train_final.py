"""
V1 — modèle final : ensemble HistGradientBoosting + CatBoost + LogisticRegression.
Score Kaggle : 0.697.

- Entraîné sur toutes les coupures du train (une tous les 5 jours).
- Les 3 modèles sont pondérés pour le déséquilibre ; on fait la moyenne de leurs probabilités.
- Seuil : celui qui maximise la balanced accuracy sur les prédictions out-of-fold de la
  validation temporelle (output/oof_predictions.parquet, produit par compare_models.py).
- L'utilisateur fantôme 1261737 (événements déconnectés) reçoit 0.

Usage : python build_features.py
        python compare_models.py HistGradientBoosting CatBoost LogisticRegression
        python train_final.py
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from build_features import DATA
from compare_models import OUT, best_threshold, load_data, make_models, select_features

warnings.filterwarnings("ignore")
# Ensemble retenu : meilleure AUC (0.762) et meilleure BA, la plus stable entre folds
# (0.696 ± 0.005, contre 0.691 pour le meilleur modèle seul).
# 2 boostings + 1 modèle linéaire : erreurs différentes -> moyenne plus robuste.
MODELS = ["HistGradientBoosting", "CatBoost", "LogisticRegression"]


def main():
    tr, te = load_data()
    X_tr, X_te = select_features(tr), select_features(te)

    # --- Seuil choisi sur les prédictions out-of-fold de la même combinaison ---
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    p_oof = oof[MODELS].mean(axis=1).to_numpy()
    thr = best_threshold(oof.target.to_numpy(), p_oof)
    ba = balanced_accuracy_score(oof.target, p_oof >= thr)
    print(f"Ensemble {MODELS} : seuil={thr:.4f}  BA out-of-fold={ba:.4f}")

    # --- Entraînement final sur toutes les coupures ---------------------------
    y = tr.target
    spw = (1 - y.mean()) / y.mean()
    probs = []
    for name in MODELS:
        m = make_models(spw)[name]
        m.fit(X_tr, y)
        probs.append(m.predict_proba(X_te)[:, 1])
        print(f"  {name} entraîné")
    p_test = np.mean(probs, axis=0)

    pred = pd.DataFrame({"id": te.userId.astype(str), "target": (p_test >= thr).astype(int),
                         "proba": p_test})
    sub_ids = pd.read_csv(DATA / "example_submission.csv").id.astype(str)
    sub = pd.DataFrame({"id": sub_ids}).merge(pred, on="id", how="left")
    sub["target"] = sub.target.fillna(0).astype(int)       # 1261737 -> 0
    sub[["id", "target"]].to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / "test_probabilities.csv", index=False)
    print(f"submission.csv écrit : {len(sub)} lignes, {sub.target.mean():.1%} prédits churners")


if __name__ == "__main__":
    main()
