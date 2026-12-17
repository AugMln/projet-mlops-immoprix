# Serving MLflow vs API FastAPI

Mesuré le 2026-12-17T15:04:44+00:00 en local (même machine, un processus par serveur).

**Concordance** sur 1000 secteurs du jeu de test : écart maximal 0.00e+00 (100 K$), soit 0.0 $ ; RMSE sur cet échantillon 0.3974.

| Latence | MLflow (`mlflow models serve`) | API FastAPI (`/predict`) |
|---|---|---|
| 1 secteur, médiane | 15.2 ms | 19.0 ms |
| 1 secteur, p95 | 18.0 ms | 24.1 ms |
| lot de 1000, médiane | 79.9 ms | 185.9 ms |
| lot de 1000, p95 | 98.8 ms | 259.2 ms |

| Entrée invalide | MLflow (`mlflow models serve`) | API FastAPI (`/predict`) |
|---|---|---|
| latitude hors Californie | 200 | 422 |
| champ manquant | 400 | 422 |
| texte au lieu d'un nombre | 400 | 422 |
| chambres > pièces | 200 | 422 |
