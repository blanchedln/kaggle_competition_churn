# Churn prediction — streaming audio

Prédire, à la date de coupure du 20/11/2018, si un utilisateur va visiter la page
« Cancellation Confirmation » dans les 10 jours suivants. Métrique : balanced accuracy.

## Versions

| Version | Dossier | Approche | Kaggle |
|---|---|---|---|
| V1 | `v1/` | Ensemble HistGradientBoosting + CatBoost + LogisticRegression, ~145 features, seuil réglé en validation temporelle | 0.697 |
| V3 | `v3/` | LightGBM seul, 60 features sélectionnées, seuil 0.5, coupures quotidiennes + modèle de propension par événement | 0.70705 |

## Données

Les fichiers Kaggle (`train.parquet`, `test.parquet`, `example_submission.csv`) ne sont pas
dans le repo. Soit on les place à côté des scripts, soit on indique leur dossier :

```bash
export CHURN_DATA_DIR=/chemin/vers/les/donnees      # PowerShell : $env:CHURN_DATA_DIR="..."
pip install -r requirements.txt
```

## Lancer la V1

```bash
cd v1
python build_features.py                                              # ~5 min
python compare_models.py HistGradientBoosting CatBoost LogisticRegression   # ~5 min
python train_final.py                                                 # -> output/submission.csv
```

`python compare_models.py` sans argument compare les 11 modèles testés (plus long).

## Lancer la V3

```bash
cd v3
python build_features.py      # ~25 min (34 coupures quotidiennes)
python event_propensity.py    # ~10 min
python train_final.py         # -> output/submission.csv
```

`user_cv.py` contient la validation de référence (autres utilisateurs, même date) ;
`compare_models.py` la comparaison des modèles en validation temporelle.

## Points clés

- **Cible** : construite en plaçant des dates de coupure fictives dans le train ; les
  features n'utilisent que les événements avant la coupure.
- **Fuites évitées** : pages `Cancel` / `Cancellation Confirmation` jamais utilisées comme
  features ; l'utilisateur `1261737` du test regroupe les événements déconnectés -> 0.
- **Pages passerelles** : Cancel n'arrive qu'après Downgrade, Roll Advert, Settings ou
  Thumbs Down, avec un taux de conversion qui dépend du niveau free/paid.
- **Localisation retirée** : la ville et l'État n'apportent que du bruit.
- **Comptes cumulés retirés** : le test a un historique plus long que le train.
- **Seuil 0.5** (V3) : avec un modèle pondéré, c'est l'optimum de la balanced accuracy,
  même si le test contient beaucoup plus de churners (~40 %) que le train (~5 %).
