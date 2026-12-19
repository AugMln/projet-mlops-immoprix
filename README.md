# ImmoPrix : Prédiction des prix immobiliers en Californie

[![CI](https://github.com/AugMln/projet-mlops-immoprix/actions/workflows/ci.yml/badge.svg)](https://github.com/AugMln/projet-mlops-immoprix/actions/workflows/ci.yml)
[![CD](https://github.com/AugMln/projet-mlops-immoprix/actions/workflows/cd.yml/badge.svg)](https://github.com/AugMln/projet-mlops-immoprix/actions/workflows/cd.yml)

Projet MLOps : cycle de vie complet d'un modèle de régression sur le jeu de données
*California Housing* (prédiction de `MedHouseVal`, en 100 K$).

Voir [`Projet_MLOPS.ipynb`](Projet_MLOPS.ipynb) pour le sujet.

## Équipe (groupe 2)

Augustin Mélon ([@AugMln](https://github.com/AugMln)) et Nabil Hani
([@Nabil-Hani](https://github.com/Nabil-Hani)).

Outils d'IA : nous nous sommes aidés d'assistants de code (Claude) pour écrire et relire une
partie du code et de la documentation. Chaque changement a été relu, testé et compris par
l'équipe avant d'être commité.

**Livrables du sujet :**

| Livrable demandé | Où le trouver |
|---|---|
| Code source documenté sur GitHub | ce dépôt, ce README |
| Rapport d'analyse exploratoire | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), [Mission 1](#mission-1--analyse-exploratoire) |
| Modèles et expériences dans MLflow | [Preuves MLflow](#preuves-mlflow-reportsmlflow) (`reports/mlflow/`) |
| API déployée sur le cloud, documentée | https://immoprix-api-5pkj.onrender.com/docs |
| Interface Streamlit | [Mission 4.c](#mission-4c--interface-streamlit-app-srcimmoprixui) |
| Rapport HTML de drift (Evidently) | [`reports/drift/prod-hausse_revenus/`](reports/drift/prod-hausse_revenus/) (`donnees.html`, `performance.html`) |

## Prérequis

- [uv](https://docs.astral.sh/uv/) (Python 3.13 géré automatiquement)
- Docker
- GNU Make (optionnel : les commandes équivalentes sont dans le `Makefile`)

## Installation

```powershell
uv sync
uv run pre-commit install   # vérifications ruff et fichiers à chaque commit
```

## Commandes principales

| Commande             | Rôle                                                       |
|----------------------|------------------------------------------------------------|
| `make data`          | Rejoue le pipeline de données DVC (téléchargement, validation, split) |
| `make data-push`     | Sauvegarde les données versionnées sur le remote DVC       |
| `make mlflow-server` | Lance le serveur MLflow sur http://127.0.0.1:5000          |
| `make train`         | Entraîne les modèles de référence et les trace dans MLflow |
| `make tune`          | Optimise les 2 meilleures familles avec Optuna (MLflow)    |
| `make register`      | Enregistre le meilleur modèle au Registry (alias `champion`) |
| `make export`        | Exporte le modèle `champion` vers `models/model.joblib`    |
| `make promote`       | Donne l'alias `champion` à la version servie en production |
| `make api`           | Lance l'API FastAPI (http://127.0.0.1:8000/docs)           |
| `make ui`            | Lance l'interface Streamlit (http://127.0.0.1:8501)        |
| `make test`          | Lance les tests avec la couverture (échoue sous 85 %)      |
| `make lint`          | Vérifie le code avec ruff (`make format` pour corriger)    |
| `make pre-commit`    | Lance les hooks pre-commit sur tout le dépôt               |
| `make smoke`         | Test de fumée de l'API lancée en local (`SMOKE_URL` pour une autre URL) |
| `make simulate`      | Trafic simulé vers l'API (`SCENARIO=neutre`, `hausse_revenus`, …, `tous`) |
| `make drift`         | Drift et performance des 7 derniers jours (`reports/drift/`) ; `make drift-scenarios` pour le trafic simulé |
| `make mlflow-serve`  | Sert le champion avec MLflow (http://127.0.0.1:5001/invocations) |
| `make compare-serving` | Compare le serving MLflow et l'API FastAPI (`reports/serving/`) |
| `make docker-build`  | Construit l'image Docker de l'API                          |
| `make compose-up`    | Lance API + Postgres + Streamlit en local (`make compose-down` pour arrêter) |

## Mission 1 : Analyse exploratoire

Rapport complet : [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (figures dans `reports/figures/`).

| Constat | Décision (implémentée dans `src/immoprix/data.py`) |
|---|---|
| Aucune valeur manquante ni doublon (20 640 lignes) | Pas d'imputation |
| Cible plafonnée à 5.00001 (965 lignes, 4,7 %) | Lignes retirées, modèle non fiable au-delà de 500 K$ |
| `HouseAge` (52) et `MedInc` (15) plafonnés | Conservés |
| Valeurs extrêmes sur `AveRooms`, `AveBedrms`, `AveOccup`, `Population` (logements collectifs) | Écrêtage quantiles 1 % à 99 % appris sur le train (`QuantileClipper`) |
| Échelles hétérogènes | `StandardScaler` dans le pipeline du modèle |
| `MedInc` très corrélé au prix (r = 0,69), effet géographique non linéaire | Modèles à base d'arbres attendus meilleurs que la régression linéaire |

Split 80/20 (`random_state=42`) : 15 740 lignes d'entraînement, 3 935 de test.

## Mission 2 : Données versionnées et validées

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

### Modèles et tracking MLflow

Prérequis : serveur MLflow lancé (`make mlflow-server`, interface sur http://127.0.0.1:5000).
`dvc repro` enchaîne ensuite les étapes `train` (`src/immoprix/train.py`) et `tune`
(`src/immoprix/tuning.py`).

- **Références** : 5 familles × 2 jeux de features (brutes / construites), regroupées sous un
  run parent `baselines`. Chaque run contient les paramètres, les métriques (RMSE, MAE, R² en
  validation croisée 5-fold et sur le test), les tags `model_family` / `feature_set` et les
  figures « prédit vs réel » et résidus.
- **Optuna** : les 2 meilleures familles sont optimisées (50 essais, CV 3-fold). Un run parent
  `optuna-<famille>` contient un run enfant par essai, les graphiques d'optimisation, et le
  meilleur modèle réentraîné, enregistré avec sa signature et un exemple d'entrée.
- Classements : `reports/baselines.json` et `reports/tuning.json` (`dvc metrics show`).

| Modèle | Features | RMSE CV | RMSE test | R² test |
|---|---|---|---|---|
| Régression linéaire | brutes | 0,595 | 0,609 | 0,628 |
| Régression linéaire | construites | 0,545 | 0,560 | 0,686 |
| Random Forest | construites | 0,410 | 0,412 | 0,830 |
| XGBoost | construites | 0,411 | 0,409 | 0,833 |
| HistGradientBoosting | construites | 0,409 | 0,410 | 0,832 |
| LightGBM | construites | 0,406 | 0,409 | 0,832 |
| HistGradientBoosting optimisé (Optuna) | construites | 0,400 | 0,396 | 0,843 |
| **LightGBM optimisé (Optuna)** | construites | **0,378** | **0,380** | **0,856** |

Toutes les familles progressent avec les features construites. Le meilleur modèle, LightGBM
optimisé, se trompe en moyenne de 38 K$ (RMSE), contre 61 K$ pour la baseline linéaire.

### Fourchettes de prix à 90 % (`src/immoprix/intervals.py`)

Chaque estimation est accompagnée d'une fourchette qui contient le vrai prix dans 90 % des
cas. Elle est obtenue par **prédiction conforme**, une méthode qui fonctionne avec n'importe
quel modèle et ne suppose rien sur la loi des erreurs :

1. on calibre sur les erreurs hors-échantillon de la validation croisée du train : pas de
   données sacrifiées, et le modèle final est entraîné sur tout le train ;
2. les erreurs grandissent avec le prix, donc on calibre l'erreur **relative** : la fourchette
   vaut prix prédit ± q × prix prédit (q = 0,28 pour le modèle retenu) ;
3. la couverture réelle est mesurée sur le test, et enregistrée dans MLflow avec une figure.

| Fourchette | Couverture test | Pire tranche de prix | Largeur moyenne |
|---|---|---|---|
| Largeur fixe (± 56 K$) | 90,6 % | 78,5 % (biens chers) | 112 K$ |
| **Relative (± 28 %)** | **90,1 %** | **89,3 %** | **108 K$** |

Une fourchette de largeur fixe atteint 90 % en moyenne, mais elle est trop large pour les
biens bon marché (99 %) et trop étroite pour les biens chers (79 %). La fourchette relative
est fiable dans toutes les tranches de prix. Exemple : pour une estimation de 200 K$, la
fourchette va de 144 K$ à 256 K$.

### Model Registry et export (`registry.py`, `export_model.py`)

- Le meilleur modèle optimisé est enregistré sous **`california-housing`**. La version porte
  des tags (famille, jeu de features, métriques de test, empreintes md5 des données DVC) et un
  alias : **`champion`** si elle bat le champion actuel sur le RMSE de test (même jeu de test
  pour tous), sinon **`challenger`**. Décision dans `reports/registry.json`.
- `export_model.py` exporte le `champion` dans `models/model.joblib` (6,6 Mo, versionné par git
  et embarqué dans l'image Docker) et `models/metadata.json` (version, métriques, paramètres de
  la fourchette, versions des bibliothèques). L'API n'a donc besoin ni de serveur MLflow ni
  des dépendances d'entraînement (vérifié par un test).
- Pipeline complet : `dvc repro` (get_data → validate → prepare → train → tune → register → export).

Champion actuel : **LightGBM optimisé, version 1** (RMSE test 0,380, R² 0,856, fourchette à
90 % couvrant 90,1 % des prix du test).

### Preuves MLflow (`reports/mlflow/`)

Le serveur MLflow est local. Pour consulter les expériences sans lui :
`python -m immoprix.mlflow_report` exporte les runs (`runs.csv`), les 100 essais Optuna
(`optuna_trials.csv`) et le Registry (`registry.csv`). Captures de l'interface :

| | |
|---|---|
| ![Runs](reports/mlflow/01_runs.png) Runs classés par RMSE | ![Graphiques](reports/mlflow/02_graphiques.png) Comparaison des métriques |
| ![Run champion](reports/mlflow/03_run_champion.png) Run du champion | ![Fourchettes](reports/mlflow/04_fourchettes.png) Fourchettes à 90 % |
| ![Optuna](reports/mlflow/05_optuna.png) Historique Optuna | ![Registry](reports/mlflow/06_registry.png) Model Registry |
| ![Version](reports/mlflow/07_version_champion.png) Version `champion` et ses tags | |

## Mission 3 : Analyse des features (SHAP)

Rapport complet : [`notebooks/02_shap.ipynb`](notebooks/02_shap.ipynb), sur le modèle `champion`
exporté et le jeu de test (figures dans `reports/figures/shap_*.png`, également journalisées
dans MLflow, dossier `shap/` du run du champion).

Pour chaque bien, **prix prédit = prix moyen (192 K$) + somme des contributions SHAP** des 26
features vues par le modèle. Les contributions sont regroupées en 6 thèmes métier, sans perte
puisqu'une somme reste exacte.

| | |
|---|---|
| ![Importance par thème](reports/figures/shap_importance_themes.png) | ![Beeswarm](reports/figures/shap_beeswarm.png) |
| ![Carte de l'emplacement](reports/figures/shap_carte_emplacement.png) | ![Bien le plus cher](reports/figures/shap_waterfall_cher.png) |

| Question | Réponse |
|---|---|
| Qu'est-ce qui fixe le prix ? | L'**emplacement** (50 % de l'importance), le **revenu du quartier** (20 %), l'**occupation** (16 %) et la **taille** des logements (10 %). L'ancienneté et la population du secteur sont marginales. |
| Quel est l'effet de l'emplacement ? | +69 K$ à moins de 5 km de la côte, −76 K$ au-delà de 120 km, avec une transition nette vers 50 km. La baie de San Francisco et la côte de Los Angeles à Orange County sont les zones les plus valorisées. |
| Et celui du revenu ? | Croissant et presque linéaire : de −29 K$ (moins de 20 K$ de revenu médian) à +105 K$ (plus de 80 K$). |
| Les explications sont-elles lisibles ? | Oui : les interactions sont faibles (1,8 K$ au plus pour une paire), le modèle est presque additif. |
| Les features construites sont-elles utiles ? | Oui : 63 % de l'importance ; sans elles, le RMSE passe de 37,9 à 40,9 K$, et les arbres doivent reconstruire eux-mêmes l'interaction latitude × longitude (24 K$ contre 1,7 K$). |
| Quelle mesure d'importance retenir ? | SHAP (signée, en K$, par bien), recoupée par le gain et la permutation. Pas l'importance *split*, qui place `Population` au 2ᵉ rang alors qu'elle ne déplace le prix que de 1,5 K$. |

**Analyse locale** (waterfall plots) : le bien le plus cher (467 K$, Orange County) doit son prix
au revenu (+132 K$) et à la taille des logements (+61 K$) ; le moins cher (49 K$, près de Fresno)
à l'emplacement (−82 K$). Le plus mal prédit (140 K$ pour 450 K$ réels) est un secteur de 22
habitants : son prix médian, calculé sur quelques logements, est atypique.

**Limites** : SHAP explique le modèle, pas le marché (une contribution n'est pas un effet
causal) ; les features géographiques, corrélées, se partagent le crédit et se lisent par thème.

**Réutilisation** : `src/immoprix/explain.py` (`ShapExplainer`, `explain_one`) explique un bien
en ~90 ms grâce au TreeSHAP intégré à LightGBM, **sans la bibliothèque `shap`** (vérifié par un
test). Il servira à `POST /explain` (API) et à l'explication en langage simple dans Streamlit.

## Mission 4.a : API FastAPI (`src/immoprix/api/`)

```powershell
Copy-Item .env.example .env   # puis renseigner API_KEY et ADMIN_API_KEY
make api                      # ou : uv run fastapi dev src/immoprix/api/main.py
```

Documentation interactive : http://127.0.0.1:8000/docs. L'API sert le modèle `champion` exporté
dans `models/`, sans serveur MLflow.

| Route | Accès | Rôle |
|---|---|---|
| `GET /health` | public | État : version du modèle, authentification active, base joignable |
| `GET /model-info` | clé | Version, métriques de test, paramètres de la fourchette, bornes des features |
| `POST /predict` | clé + débit | Prix estimé (100 K$ et $), fourchette à 90 %, points d'attention |
| `POST /predict/batch` | clé + débit | Jusqu'à 1 000 secteurs par requête (`BATCH_MAX_SIZE`) |
| `POST /explain` | clé + débit | Estimation + contribution de chaque thème, avec une phrase en français |
| `GET /admin/predictions` | clé admin | Journal des prédictions, les plus récentes d'abord (pagination) |
| `GET /metrics` | public | Métriques Prometheus |

```powershell
$headers = @{ "X-API-Key" = "ma-cle" }
$bien = @{ MedInc = 8.3; HouseAge = 41; AveRooms = 6.98; AveBedrms = 1.02; Population = 322;
           AveOccup = 2.56; Latitude = 37.88; Longitude = -122.23 } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/explain -Method Post -Headers $headers `
  -ContentType "application/json" -Body $bien
# → 400 800 $ (fourchette 288 300 à 513 200 $)
#   « Le revenu du quartier fait monter le prix de 98 K$. »
#   « L'emplacement fait monter le prix de 56 K$. » …
```

- **Validation** : bornes plausibles de chaque feature (les mêmes que le schéma Pandera),
  `AveBedrms ≤ AveRooms`, champs inconnus et `NaN` refusés. Erreur 422 en français, champ par
  champ : `{"field": "MedInc", "message": "doit être inférieur ou égal à 20.0"}`.
- **Points d'attention** (`warnings`) : secteur de moins de 100 habitants (prix médian peu
  fiable, voir Mission 3), valeur hors de l'intervalle d'entraînement (le modèle l'écrête),
  bien au-delà de 500 K$ (plafond des données).
- **Sécurité** : clé d'API `X-API-Key` (comparaison à temps constant). Sans `API_KEY`, les
  prédictions sont ouvertes (développement local) ; sans `ADMIN_API_KEY`, `/admin` est fermé.
  Limitation de débit par client (`RATE_LIMIT`, 60/minute par défaut, réponse 429 avec
  `Retry-After`) ; CORS configurable (`CORS_ORIGINS`).
- **Observabilité** : un log JSON par requête (méthode, route, statut, latence) avec un
  identifiant de requête (`X-Request-ID`, repris du client ou généré), renvoyé dans la réponse
  et enregistré dans le journal. `/metrics` : requêtes et latences par route, biens estimés,
  distribution des prix estimés, échecs du journal, version du modèle servi.
- **Journal des prédictions** (SQLAlchemy) : entrées, prix, fourchette, version du modèle,
  latence, identifiant de requête. SQLite (`predictions.db`) en local, Postgres Neon en
  production (`DATABASE_URL`). Écrit après l'envoi de la réponse : une panne de la base ne fait
  jamais échouer une estimation (elle est comptée dans `/metrics`).
- **Tests** : `tests/test_api.py` (25 tests, vrai modèle et SQLite temporaire).

| | |
|---|---|
| ![Documentation](reports/api/01_docs.png) Documentation interactive | ![Explication](reports/api/02_explain.png) `POST /explain` |
| ![Validation](reports/api/03_validation.png) Erreur 422 en français | ![Journal](reports/api/04_admin_journal.png) Journal (`/admin/predictions`) |

## Mission 4.b : Docker et déploiement

### Image de l'API (`Dockerfile`)

- **Multi-étapes** : uv construit l'environnement avec les seules dépendances de l'API
  (`--no-default-groups` : ni MLflow, ni SHAP, ni DVC), puis l'image finale ne contient que
  Python, cet environnement et le modèle (`models/`). Pas de code source ni de uv.
- **Utilisateur non-root** (`app`), **healthcheck** sur `/health`, port lu dans **`$PORT`**
  (imposé par Render), un seul processus uvicorn (limite de débit en mémoire, 512 Mo sur
  l'offre gratuite : l'API en utilise environ 190).
- `.dockerignore` en liste blanche : ni `.env`, ni données, ni `mlflow.db` dans l'image.

```powershell
make docker-build                        # ou : docker build -t immoprix-api .
docker run --rm -p 8000:8000 -e API_KEY=ma-cle immoprix-api
```

### Production en local (`docker-compose.yml`)

API + **Postgres** (le rôle de Neon en production) + interface **Streamlit** (Mission 4.c).
Les clés sont lues dans `.env`.

```powershell
make compose-up       # API : http://127.0.0.1:8000/docs ; interface : http://127.0.0.1:8501
make compose-down     # journal conservé dans le volume pgdata
```

### Déploiement sur Render (`render.yaml`)

Le blueprint décrit un service web Docker (offre gratuite, Francfort), avec le healthcheck
`/health`. Les secrets ne sont pas dans git : ils sont saisis dans Render.

| Variable | Valeur |
|---|---|
| `API_KEY`, `ADMIN_API_KEY` | Clés générées par `uv run python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `DATABASE_URL` | Chaîne de connexion **Neon** (`postgresql://…?sslmode=require`) |

`autoDeploy` est désactivé : à partir de la Mission 5, la CI déclenche le déploiement (Deploy
Hook) seulement si les tests passent. Sur l'offre gratuite, le service s'endort après 15 minutes
sans requête : la première requête suivante prend environ une minute.

**API en production : https://immoprix-api-5pkj.onrender.com**
([documentation](https://immoprix-api-5pkj.onrender.com/docs),
[état](https://immoprix-api-5pkj.onrender.com/health)). Journal des prédictions dans **Neon**
(Postgres, Francfort).

Vérifié après déploiement : authentification (401 sans clé), prédiction (~200 ms aller-retour,
mêmes résultats qu'en local), explication, lot, erreur 422, journal écrit dans Neon et lu par
`/admin/predictions`, métriques, CORS.

| | |
|---|---|
| ![Documentation en production](reports/api/06_render_docs.png) Documentation sur Render | ![Explication en production](reports/api/07_render_explain.png) `POST /explain` sur Render |

## Mission 4.c : Interface Streamlit (`app/`, `src/immoprix/ui/`)

Interface en français pour les agents, et pages d'administration. Elle n'embarque pas le
modèle : **toutes les estimations passent par l'API** (`API_URL`), comme pour n'importe quel
client. La logique (client HTTP, lecture des CSV, comparables, lecture de MLflow) est dans le
paquet testable `src/immoprix/ui/` ; `app/` ne contient que l'affichage.

```powershell
make api              # terminal 1 : API locale
make ui               # terminal 2 : http://127.0.0.1:8501
```

Pour viser l'API de production, mettre `API_URL=https://immoprix-api-5pkj.onrender.com` dans
`.env` (avec les clés de production).

| Page | Rôle |
|---|---|
| **Estimer un bien** | Clic sur la carte pour placer le bien, description du secteur en unités métier (revenu en K$/an). Résultat : prix, fourchette à 90 %, points d'attention, **« Pourquoi ce prix ? »** (contributions SHAP par thème, en phrases), et les **10 secteurs comparables** du jeu de données avec leur prix réel |
| **Estimation par lot** | Import d'un CSV (virgule ou point-virgule, décimales à la française acceptées). Chaque ligne est vérifiée avant l'envoi : les lignes invalides sont listées avec leur motif et ne bloquent pas les autres. Téléchargement du CSV enrichi (prix, fourchette, points d'attention), lisible sous Excel |
| **Explorer le marché** | Prix réels des 15 740 secteurs d'entraînement : filtres par région, prix et revenu ; carte, distribution par région, synthèse |
| Admin · **Modèles** | Modèle en production (`/model-info`), comparaison des 12 runs et Model Registry, lus dans MLflow (ou dans l'export `reports/mlflow/` si le serveur est absent) |
| Admin · **Production** | Journal des prédictions (`/admin/predictions`) : volume, latence, prix estimés, carte des biens, dernières requêtes |
| Admin · **Drift** | Rapports de drift (Mission 6) |

Les pages Admin n'apparaissent que si `ADMIN_API_KEY` est renseignée. Les biens comparables
sont cherchés par plus proches voisins sur le profil du secteur (revenu, âge, taille,
occupation) et sa position, la position comptant trois fois plus.

**Tests** (`tests/test_ui.py`, 17 tests) : le client contre l'API réelle (`TestClient`), y
compris lots découpés, pagination du journal et messages d'erreur ; la lecture et la
vérification des CSV ; les régions et les comparables ; le repli sur l'export CSV de MLflow ;
et l'exécution de **chaque page** avec `streamlit.testing` quand l'API est injoignable
(message d'erreur, pas de plantage).

**Image Docker** (`Dockerfile.streamlit`, service `streamlit` du compose) : dépendances du
groupe `ui` seulement, données de marché téléchargées à la construction, utilisateur non
root, healthcheck `/_stcore/health`. Vérifié avec `docker compose` : les 7 pages fonctionnent,
les estimations faites depuis l'interface sont journalisées dans Postgres.

| | |
|---|---|
| ![Estimer un bien](reports/ui/02_estimer.png) Estimer un bien | ![Estimation par lot](reports/ui/03_lot.png) Estimation par lot (3 lignes invalides) |
| ![Explorer le marché](reports/ui/04_marche.png) Explorer le marché | ![Admin Modèles](reports/ui/05_admin_modeles.png) Admin · Modèles |
| ![Admin Production](reports/ui/06_admin_production.png) Admin · Production | ![Accueil](reports/ui/01_accueil.png) Accueil |

## Mission 5 : Tests, intégration et déploiement continus

### Tests et qualité

- **146 tests pytest**, couverture **96 %** (avec branches). Le seuil `fail_under = 85` est
  dans `pyproject.toml` : `make test` et la CI échouent en dessous. Ils couvrent les données
  et le schéma Pandera, les features, les fourchettes conformes, l'entraînement, Optuna, le
  Registry et l'export (sur un MLflow temporaire), l'API (auth, 422, limite de débit, lot,
  explication, journal SQLite), l'interface et l'export des runs MLflow.
- **pre-commit** (`.pre-commit-config.yaml`) : espaces et fins de fichiers, YAML/TOML, gros
  fichiers, clés privées, et ruff (lint + format) pris dans l'environnement uv, donc à la
  même version que la CI. Les fichiers générés (modèle, rapports JSON de DVC, notebooks) sont
  exclus : les corriger changerait leurs empreintes dans `dvc.lock`.

### CI (`.github/workflows/ci.yml`)

À chaque push et à chaque Pull Request :

| Job | Étapes |
|---|---|
| **Lint et tests** | `uv sync --locked` → pre-commit (ruff, format, fichiers) → pytest avec seuil de couverture (rapport dans le résumé du run, `coverage.xml` en artefact) |
| **Validation des données** | Régénération du jeu brut depuis scikit-learn → **validation Pandera** → nettoyage et split (le remote DVC étant local, la CI rejoue ces étapes déterministes au lieu de `dvc pull`) |
| **Images Docker et test de fumée** | Après les deux premiers : construction des images API et interface (cache GitHub Actions) → `docker compose up --wait` (API + Postgres + Streamlit) → **test de fumée** de bout en bout |

Le test de fumée (`scripts/smoke_test.py`, bibliothèque standard uniquement) vérifie :
`/health` (modèle chargé, base joignable), 401 sans clé, une estimation cohérente
(borne basse ≤ prix ≤ borne haute), 422 sur une entrée invalide, la présence de la prédiction
dans le journal Postgres (`/admin/predictions`), les métriques Prometheus et la santé de
Streamlit. Les clés sont lues dans `API_KEY` / `ADMIN_API_KEY`, jamais passées en argument.
Le même script sert au déploiement continu, contre l'URL de Render.

### CD (`.github/workflows/cd.yml`)

Déclenché quand la CI **réussit** sur un push sur `main` (`workflow_run`), ou à la main :

| Job | Étapes |
|---|---|
| **Images sur GHCR** | Images API et interface publiées sur `ghcr.io/augmln/immoprix-api` et `ghcr.io/augmln/immoprix-ui`, taguées `sha-<commit>`, `model-v<version>` (API) et `latest`. L'image de l'API embarque son commit (`GIT_COMMIT`) |
| **Déploiement Render** (environnement GitHub `production`) | Deploy Hook appelé avec `ref=<commit>` : Render construit **exactement le commit validé par la CI**, pas le dernier de la branche → test de fumée sur l'URL publique, qui **attend que `/health` affiche le nouveau commit** (sinon il passerait sur l'ancienne version encore en ligne) et vérifie la version du modèle |
| **Model Registry** | La version déployée reçoit l'alias `champion` et des tags `deployed_commit`, `deployed_at`, `deployed_url` (`python -m immoprix.promote`) |

- `/health` renvoie le commit servi : `GIT_COMMIT` pour une image GHCR, `RENDER_GIT_COMMIT`
  (fourni par Render) sinon.
- Render n'a pas de déploiement automatique (`autoDeploy: false`) : une CI rouge ne déploie
  jamais rien. Les déploiements passent un par un, sans annulation (`concurrency`).
- Les requêtes du test de fumée portent un identifiant `smoke-…` (`X-Request-ID`), donc on
  peut les repérer dans le journal de production.
- **Limite assumée :** le serveur MLflow du projet est local, donc injoignable depuis GitHub.
  Le job Registry ne fait la promotion que si le secret `MLFLOW_TRACKING_URI` existe (MLflow
  distant) ; sinon il laisse une annotation, et on lance `make promote` (serveur MLflow
  lancé), qui lit la version servie dans `/health` de la production.

Secrets GitHub utilisés : `RENDER_DEPLOY_HOOK_URL`, `API_KEY`, `ADMIN_API_KEY` (mêmes valeurs
que sur Render) et, en option, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD`.

### Serving MLflow vs API FastAPI (`scripts/compare_serving.py`)

Le champion du Registry peut aussi être servi directement par MLflow, sans code :

```powershell
make mlflow-server        # Registry (terminal 1)
make mlflow-serve         # mlflow models serve -m models:/california-housing@champion -p 5001
Invoke-RestMethod http://127.0.0.1:5001/invocations -Method Post -ContentType application/json `
  -Body '{"dataframe_records": [{"MedInc": 8.3, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02, "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}]}'
# → {"predictions": [4.0075]}   (en 100 K$ : la valeur de POST /predict, que l'API arrondit à 400 800 $)
```

`make compare-serving` envoie les mêmes secteurs aux deux serveurs (API lancée avec
`RATE_LIMIT=1000000/minute` pour ne pas mesurer la limite de débit) et écrit
`reports/serving/comparison.{md,json}`. Mesures locales, un processus par serveur,
1 000 secteurs du jeu de test :

| | MLflow (`/invocations`) | API FastAPI |
|---|---|---|
| Prédictions | identiques : écart maximal **0** sur 1 000 secteurs | |
| Latence, 1 secteur (médiane / p95) | 15 / 18 ms | 19 / 24 ms |
| Latence, lot de 1 000 (médiane / p95) | 80 / 99 ms | 186 / 259 ms |
| Latitude 99° ; chambres > pièces | **200** (prédiction absurde renvoyée) | 422, avec un message par champ |
| Champ manquant ; texte au lieu d'un nombre | 400 | 422 |
| Fourchette à 90 % | non (`predict` seulement) | oui |
| Points d'attention, explication SHAP | non | oui |
| Clé d'API, limite de débit | non | oui |
| Journal des prédictions, métriques Prometheus | non | oui |
| Image Docker | MLflow et ses dépendances (`mlflow models build-docker`) | dépendances minimales, sans MLflow (850 Mo) |

**Lecture.** Les deux servent exactement le même modèle. MLflow est un peu plus rapide
parce qu'il en fait moins : il renvoie seulement le prix, sans fourchette, avertissements
ni journal. Sur un secteur, la différence (4 ms) est négligeable. Sur un lot, le travail en
plus de FastAPI se voit davantage : fourchette conforme, avertissements, réponse environ
5 fois plus riche, écriture de 1 000 lignes dans le journal. Surtout, MLflow ne vérifie que
le schéma (types, colonnes) : une latitude hors de Californie ou plus de chambres que de
pièces donnent une prédiction sans aucun signal. **On garde FastAPI en production**
(validation métier, sécurité, observabilité, fourchettes). `mlflow models serve` reste utile
pour tester rapidement une version du Registry (`-m models:/california-housing/2`) avant
de l'exporter.

**Optimisation trouvée par cette mesure :** la première version de l'API mettait
**342 ms** sur un lot de 1 000. La cause : les avertissements étaient calculés ligne par
ligne avec `iterrows`. Le calcul est maintenant vectorisé sur tout le lot
(`ModelService._warnings`), ce qui donne 186 ms. Les sorties restent identiques sur
4 435 secteurs (dont 813 avec avertissements), et un test vérifie que le lot et les
requêtes unitaires donnent les mêmes avertissements.

## Mission 6 : Suivi en production et réentraînement

### Boucle de retour : les vrais prix de vente

Pour mesurer la performance en production, il faut les vrais prix, connus après coup (une
fois le bien vendu). L'API les reçoit et les rattache à chaque estimation :

| Route (clé admin) | Rôle |
|---|---|
| `POST /admin/feedback` | `{"request_id": "…", "actual": [4.1, 2.3, …]}` : vrai prix (100 K$) de chaque bien d'une requête d'estimation, dans l'ordre. 404 si la requête est inconnue, 422 si le nombre de prix ne correspond pas. Un nouvel envoi remplace le précédent |
| `GET /admin/monitoring` | Prédictions dans l'ordre chronologique avec leur vrai prix s'il est connu ; filtres `since`, `request_prefix`, pagination. Les tests de fumée du CD (`smoke-…`) sont exclus |

Les vrais prix vont dans une table `feedback` séparée : la table du journal ne change pas, donc
rien à migrer sur Neon. Ils sont rattachés par identifiant de requête et position du bien
dans la requête (`row_number()` sur tout le journal, avant les filtres, pour qu'une fenêtre
de dates qui couperait un lot ne décale rien). Le drift et le réentraînement lisent tout
par l'API, avec la clé admin, sans accès direct à la base.

### Simulation de trafic (`src/immoprix/monitoring/simulate.py`)

`make simulate SCENARIO=<nom>` (ou `SCENARIO=tous`) tire 1 000 secteurs de la **moitié
« trafic » du jeu de test** (jamais vue à l'entraînement), les modifie selon le scénario,
les envoie à l'API (`API_URL`) par lots `sim-<scénario>-<exécution>-<n>`, puis envoie leurs
vrais prix :

| Scénario | Entrées | Vrais prix | RMSE mesuré | Couverture 90 % |
|---|---|---|---|---|
| `neutre` | inchangées | inchangés | 0,399 | 91 % |
| `hausse_revenus` | revenu × 1,3 | × 1,12 | 0,461 | 88 % |
| `vieillissement` | logements + 15 ans | × 0,92 | 0,424 | 88 % |
| `concentration_geo` | baie de San Francisco seulement | inchangés | 0,439 | 92 % |
| `marche_en_hausse` | inchangées | × 1,25 | **0,690** | **64 %** |

Mesures faites sur la stack Docker (API + Postgres) : 5 000 estimations, chaque vrai prix
rattaché à la bonne estimation. Les scénarios n'ont pas les mêmes effets : le
vieillissement décale fortement une entrée en dégradant peu le modèle, alors que le marché
en hausse dégrade fortement le modèle avec des entrées inchangées (drift de concept). D'où
les deux indicateurs suivis : drift des données et performance.

**Limite assumée :** en réalité, les prix de vente arrivent des semaines après l'estimation.
Ici, on les envoie juste après.

### Drift et performance (`src/immoprix/monitoring/drift.py`)

`make drift` analyse les 7 derniers jours du journal (lu par `/admin/monitoring`) ;
`make drift-scenarios` produit une analyse par scénario simulé. Référence : la **moitié
« référence » du jeu de test** (1 967 secteurs) avec les prédictions du modèle servi. Le jeu
de test vient du même découpage aléatoire que le train, donc même distribution, et il donne
un RMSE de référence honnête (0,372) ; sur le train, le RMSE serait trop optimiste.

**Pourquoi deux moitiés** (`src/immoprix/monitoring/datasets.py`) : au départ, la
simulation tirait son trafic dans le jeu de test entier, c'est-à-dire dans la référence
elle-même. Le trafic « neutre » ressemblait alors trop à la référence, ce qui sous-estimait
le bruit et faussait les seuils, et un challenger réentraîné sur ce trafic aurait été jugé
sur des biens qu'il avait vus. Le jeu de test est donc coupé en deux moitiés disjointes et
fixes : la **référence** (drift et évaluation) et le **réservoir de trafic** (simulation).

Deux indicateurs, parce qu'un drift de concept ne se voit pas dans les entrées :

| Indicateur | Mesure (Evidently) | Alerte (`params.yaml`, section `monitoring`) |
|---|---|---|
| **Drift des données** | distance de Wasserstein normée de chaque feature | dès qu'une feature dépasse 0,25 |
| **Performance** | RMSE, erreur moyenne, couverture de la fourchette, sur les biens dont le vrai prix est connu | RMSE > référence + 15 %, ou couverture < 85 % |

Résultats sur les 5 scénarios simulés (1 000 estimations chacun, stack Docker) :

| Scénario | Features en drift | RMSE (réf. 0,372) | Fourchette | Décision |
|---|---|---|---|---|
| `neutre` | aucune (max 0,10) | 0,399 (+7 %) | 91 % | ✅ pas d'alerte |
| `hausse_revenus` | MedInc (0,71) | 0,461 (+24 %) | 88 % | ⚠️ données + performance |
| `vieillissement` | HouseAge (1,29) | 0,424 (+14 %) | 88 % | ⚠️ données |
| `concentration_geo` | 5 sur 8 (Longitude 1,37, Latitude 1,11…) | 0,439 (+18 %) | 92 % | ⚠️ données + performance |
| `marche_en_hausse` | aucune | **0,690 (+86 %)** | **64 %** | ⚠️ performance seule |

**Seuils et taille minimale mesurés, pas choisis au hasard.** Sur le scénario neutre, 50
tirages de 1 000 estimations (trafic sans aucun drift) donnent une distance maximale de
0,123, un RMSE au plus 11,7 % au-dessus de la référence et une couverture d'au moins
89,3 % : c'est le bruit d'échantillonnage. Les seuils (0,25 ; +15 % ; 85 %) sont posés
au-dessus de ce bruit, et bien en dessous des drifts simulés (distance ≥ 0,43 sur les
features décalées). Sous **1 000 estimations** (`min_rows`), le bruit grandit : à 700,
6 tirages sur 20 dépassaient une distance de 0,1. En dessous de cette taille, l'analyse
conclut « insuffisant ».

Sorties dans `reports/drift/<nom>/` : `summary.json` (indicateurs, décision, versionné) et
deux rapports Evidently autonomes, `donnees.html` et `performance.html`. Ils pèsent environ
4 Mo chacun, donc ils ne sont pas versionnés : on les régénère avec `make drift`. Seule
exception, le rapport du trafic `hausse_revenus` envoyé à la production (lu sur Render, avec
les vrais prix) est versionné comme livrable : `reports/drift/prod-hausse_revenus/`
(`uv run python -m immoprix.monitoring.drift --scenario hausse_revenus --url <API> --name
prod-hausse_revenus`). Le seuil
d'alerte est transmis à Evidently, pour que ses rapports affichent la même règle que nos
indicateurs. La page Admin **Drift** de Streamlit affiche la décision, les indicateurs, la
distance de chaque feature et les deux rapports. Dans Docker, `reports/drift` est monté en
lecture seule dans le conteneur de l'interface.

| | |
|---|---|
| ![Drift de concept](reports/monitoring/01_drift_marche_en_hausse.png) Marché en hausse : performance seule | ![Concentration](reports/monitoring/02_drift_concentration_geo.png) Concentration géographique |
| ![Neutre](reports/monitoring/03_drift_neutre.png) Neutre : pas d'alerte | ![Evidently données](reports/monitoring/04_evidently_donnees_concentration_geo.png) Rapport Evidently (données) |

### Réentraînement (`src/immoprix/monitoring/retrain.py`, workflow `retrain.yml`)

Le workflow **Réentraînement** tourne chaque lundi (6 h UTC) et peut être lancé à la main
depuis l'onglet Actions (options : forcer sans alerte, trafic analysé, essais Optuna). En
local : `make retrain` (serveur MLflow lancé), par exemple
`make retrain RETRAIN_ARGS="--request-prefix sim-hausse_revenus-"`.

1. **Déclencheur** : l'analyse de drift des 7 derniers jours de production, lue par l'API.
   Sans alerte, rien n'est réentraîné (sauf `--force`).
2. **Données** : il faut au moins 500 vrais prix récents. Ils sont coupés en deux : 70 %
   rejoignent le train, 30 % forment un **holdout** pour juger. Un même secteur (trafic
   rejoué) ne peut pas être des deux côtés : découpage par groupe sur ses features.
3. **Challenger** : même famille que le champion (LightGBM, features enrichies), Optuna
   avec un budget réduit (20 essais, CV 3 plis). Le 1er essai reprend les réglages du
   champion : Optuna ne peut que faire au moins aussi bien. Puis fourchette conforme à 90 %.
   Tout est tracé dans MLflow (en CI, une base SQLite propre au run, jointe aux artefacts).
4. **Décision** (section `retrain` de `params.yaml`). Le challenger est retenu seulement si
   les quatre critères sont remplis :

| Critère | Seuil |
|---|---|
| Gain de RMSE sur le holdout (données récentes) | ≥ 2 % |
| Bootstrap apparié : part des rééchantillonnages du holdout où le challenger gagne | ≥ 90 % |
| Perte de RMSE sur la référence fixe (moitié « référence » du test) | ≤ 2 % |
| Couverture de la fourchette sur le holdout | ≥ 85 % |

   Le holdout ne compte que quelques centaines de biens : un gain de 2 % peut venir du
   hasard. Le bootstrap apparié vérifie qu'il tient sur des rééchantillonnages, avec les
   mêmes biens pour les deux modèles. La référence fixe vérifie que le modèle n'oublie pas
   le marché « normal » en s'adaptant au récent.
5. **Pull Request** : si le challenger est retenu, il est exporté dans `models/` (version
   du champion + 1), et le workflow pousse une branche `retrain/<id>` et ouvre une PR. Le
   corps de la PR est la comparaison (`reports/retrain/<id>/comparison.md`). La PR étant
   ouverte avec `GITHUB_TOKEN`, GitHub n'y lance pas la CI d'office : le workflow la lance
   lui-même sur la branche (`gh workflow run ci.yml`). **La validation reste humaine** :
   fusionner la PR déclenche la CI puis le CD (Render, test de fumée), comme tout commit.
   Ensuite, `make promote` enregistre le modèle dans le Registry local (il n'y existe pas
   encore : il a été entraîné sur le runner) et lui donne l'alias `champion`.

Deux essais locaux, sur le trafic simulé de la stack Docker (1 000 estimations, 20 essais
Optuna, environ 6 minutes chacun) :

| | `hausse_revenus` (alerte) | `neutre` forcé (pas d'alerte) |
|---|---|---|
| RMSE holdout : champion → challenger | 0,479 → 0,469 (**−2,1 %**) | 0,407 → 0,400 (−1,9 %) |
| Bootstrap : le challenger gagne | 96 % | 93 % |
| RMSE référence fixe | −1,0 % | −1,1 % |
| Couverture holdout | 90 % | 91 % |
| Décision | ✅ challenger v2 proposé | ❌ gain < 2 %, champion conservé |

Rapports : [`reports/retrain/demo-hausse_revenus/comparison.md`](reports/retrain/demo-hausse_revenus/comparison.md)
et [`reports/retrain/demo-neutre-force/comparison.md`](reports/retrain/demo-neutre-force/comparison.md).

**Ce que montrent ces essais.** Les gains sont modestes. 700 secteurs de plus améliorent
déjà le modèle d'environ 2 %, même sans drift (essai `neutre`). La hausse des revenus
n'apporte qu'un peu plus. LightGBM s'adapte mal à des revenus hors de sa plage
d'apprentissage, et 700 exemples récents pèsent peu face à 15 740. Le seuil de 2 % est donc
juste au-dessus de l'effet « plus de données ». C'est pour cela que la décision exige
aussi une alerte de drift et un bootstrap. Avec les réglages d'Optuna, le 1er essai
(réglages du champion) est resté le meilleur sur `hausse_revenus`. Le drift de concept
(`marche_en_hausse`, prix × 1,25) demanderait plutôt une cible corrigée de l'inflation
qu'un réentraînement.

**En production (17-18 décembre 2026) : la boucle complète.**

1. 1 000 estimations du scénario `hausse_revenus` envoyées à l'API sur Render, avec leurs
   vrais prix (journal dans Neon). Le champion v1 s'y dégrade : RMSE 0,461 au lieu de 0,380.
2. `retrain.yml` lancé à la main sur ce trafic (préfixe `sim-hausse_revenus-9a42c82f-`) :
   alerte (drift de `MedInc` et performance), challenger retenu sur les 4 critères (gain
   −2,1 %, bootstrap 96 %, référence −1,0 %, couverture 90 %). Il a ouvert la
   [PR #1](https://github.com/AugMln/projet-mlops-immoprix/pull/1) et lancé la CI sur sa
   branche (verte).
3. PR relue et fusionnée : CI de `main`, puis CD (images GHCR, Deploy Hook Render, test de
   fumée). `/health` de la production annonce `model_version: 2` (commit `f37e4b0`).
4. `make promote` : la v2 est enregistrée dans le Registry local depuis `models/` et devient
   `champion`, avec ses tags de déploiement (`reports/mlflow/registry.csv`).

![Registry après le réentraînement](reports/mlflow/08_registry_v2.png)

Ce run a montré un piège : l'analyse hebdomadaire (lundi, 7 derniers jours) aurait pris
aussi ce trafic simulé, et pu ouvrir une seconde PR sur des données déjà utilisées. Sans
préfixe demandé, l'analyse de production **exclut maintenant le trafic `sim-`**
(`load_current` dans `drift.py`), comme l'API exclut déjà les tests de fumée (`smoke-`). Le
trafic simulé reste analysable par son préfixe.

**Limites assumées :**
- `dvc.lock` n'est pas mis à jour par la PR : `models/` y reste l'export du champion
  d'origine (étape `export`). `dvc repro` reconstruirait le champion v1 ; le modèle
  réentraîné est versionné par git (`models/`) et tracé par son rapport.
- Le MLflow de la CI est éphémère : ses runs (essais Optuna, modèle) sont dans l'artefact
  `retrain-<id>` du workflow (90 jours), pas dans le serveur MLflow local.
- En production, la fenêtre de 7 jours doit contenir au moins 1 000 estimations, dont 500
  avec leur vrai prix. Sinon, l'analyse conclut « insuffisant » et rien n'est réentraîné.

## Structure

```
src/immoprix/   code Python (données, entraînement, API, drift, réentraînement)
notebooks/      analyse exploratoire et analyse SHAP
app/            interface Streamlit
tests/          tests pytest
scripts/        test de fumée d'une API déployée, comparaison des serveurs
.github/        workflows GitHub Actions (CI, CD, réentraînement)
models/         modèle exporté utilisé par l'API
data/           données (gérées par DVC, hors git)
reports/        rapports générés (drift, réentraînement, figures)
```
