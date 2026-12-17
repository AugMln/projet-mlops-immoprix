# ImmoPrix — Prédiction des prix immobiliers en Californie

Projet MLOps : cycle de vie complet d'un modèle de régression sur le jeu de données
*California Housing* (prédiction de `MedHouseVal`, en 100 K$).

Voir [`Projet_MLOPS.ipynb`](Projet_MLOPS.ipynb) pour le sujet.

## Prérequis

- [uv](https://docs.astral.sh/uv/) (Python 3.13 géré automatiquement)
- Docker
- GNU Make (optionnel : les commandes équivalentes sont dans le `Makefile`)

## Installation

```powershell
uv sync
```

## Commandes principales

| Commande             | Rôle                                                       |
|----------------------|------------------------------------------------------------|
| `make data`          | Rejoue le pipeline de données DVC (téléchargement, validation, split) |
| `make data-push`     | Sauvegarde les données versionnées sur le remote DVC       |
| `make mlflow-server` | Lance le serveur MLflow sur http://127.0.0.1:5000          |
| `make train`         | Entraîne les modèles et les trace dans MLflow              |
| `make export`        | Exporte le modèle `champion` vers `models/model.joblib`    |
| `make api`           | Lance l'API FastAPI (http://127.0.0.1:8000/docs)           |
| `make ui`            | Lance l'interface Streamlit                                |
| `make test`          | Lance les tests unitaires                                  |
| `make drift`         | Génère le rapport de drift Evidently dans `reports/`       |

## Mission 1 — Analyse exploratoire

Rapport complet : [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (figures dans `reports/figures/`).

| Constat | Décision (implémentée dans `src/immoprix/data.py`) |
|---|---|
| Aucune valeur manquante ni doublon (20 640 lignes) | Pas d'imputation |
| Cible plafonnée à 5.00001 (965 lignes, 4,7 %) | Lignes retirées — modèle non fiable au-delà de 500 K$ |
| `HouseAge` (52) et `MedInc` (15) plafonnés | Conservés |
| Valeurs extrêmes sur `AveRooms`, `AveBedrms`, `AveOccup`, `Population` (logements collectifs) | Écrêtage quantiles 1 %–99 % appris sur le train (`QuantileClipper`) |
| Échelles hétérogènes | `StandardScaler` dans le pipeline du modèle |
| `MedInc` très corrélé au prix (r = 0,69), effet géographique non linéaire | Modèles à base d'arbres attendus meilleurs que la régression linéaire |

Split 80/20 (`random_state=42`) : 15 740 lignes d'entraînement, 3 935 de test.

## Mission 2 — Données versionnées et validées

Les données ne sont pas dans git : elles sont produites et versionnées par **DVC**.

```powershell
uv run dvc repro   # ou : make data
```

| Étape (`dvc.yaml`) | Rôle | Sortie |
|---|---|---|
| `get_data` | Télécharge California Housing (scikit-learn) | `data/raw/california_housing.csv` |
| `validate` | Contrôle le schéma **Pandera** : types, plages plausibles, pas de NA, `AveBedrms ≤ AveRooms`. Le pipeline s'arrête si les données sont invalides | `reports/data_validation.json` |
| `prepare` | Nettoyage + split train / test (paramètres dans `params.yaml`) | `data/processed/train.csv`, `test.csv` |

- `dvc.lock` enregistre l'empreinte de chaque fichier : `dvc repro` ne rejoue que ce qui a changé
  (code, données ou paramètre), et `dvc status` indique si les données sont à jour.
- Le contrat de données est défini dans `src/immoprix/schemas.py` ; les plages plausibles
  (`FEATURE_BOUNDS` dans `config.py`) serviront aussi à valider les entrées de l'API.
- Remote DVC : dossier local `../dvc-storage-immoprix` (`dvc push` / `dvc pull`).

### Feature engineering (`src/immoprix/features.py`)

Les features sont construites **dans le pipeline du modèle** : l'API reçoit toujours les 8
features brutes et applique exactement les mêmes transformations qu'à l'entraînement.

| Groupe | Features | Idée |
|---|---|---|
| Ratios | `BedrmsRatio` (chambres / pièces), `PeoplePerRoom` (occupants / pièce) | Densité et type de logement |
| Distances (km) | `DistSanFrancisco`, `DistLosAngeles`, `DistSanDiego`, `DistSacramento`, `DistNearestCity`, `DistCoast` | Proximité des pôles d'emploi et de l'océan |
| Secteurs | `GeoCluster0…9` : similarité aux centres KMeans (latitude, longitude) appris sur le train | Effet « quartier » exploitable même par un modèle linéaire |

Premier contrôle (validation croisée 5-fold sur le train ; comparaison complète dans MLflow) :

| Modèle | RMSE sans FE | RMSE avec FE | R² sans → avec |
|---|---|---|---|
| Régression linéaire | 0,595 | 0,547 | 0,624 → 0,683 |
| HistGradientBoosting | 0,428 | 0,408 | 0,806 → 0,824 |

## Structure

```
src/immoprix/   code Python (données, entraînement, API, drift)
notebooks/      analyse exploratoire et analyse SHAP
app/            interface Streamlit
tests/          tests pytest
models/         modèle exporté utilisé par l'API
data/           données (gérées par DVC, hors git)
reports/        rapports générés (drift, figures)
```
