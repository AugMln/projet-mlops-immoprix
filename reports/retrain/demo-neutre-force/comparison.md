## Réentraînement demo-neutre-force : challenger non retenu

**Déclencheur :** Pas de drift des données, performance stable (RMSE 0.399, +7%).

**Données :** 1000 estimations récentes, dont 1000 avec leur vrai prix → 700 ajoutées au train (15740 secteurs), 300 gardées en holdout. Référence fixe : 1967 secteurs du jeu de test.

| | Champion v1 | Challenger | Écart |
|---|---|---|---|
| Données récentes — RMSE | 0.4073 | 0.3995 | -1.9% |
| Données récentes — MAE | 0.2470 | 0.2421 | -2.0% |
| Données récentes — couverture 90 % | 91.0% | 90.7% | |
| Référence fixe — RMSE | 0.3721 | 0.3682 | -1.1% |
| Référence fixe — MAE | 0.2432 | 0.2398 | -1.4% |
| Référence fixe — couverture 90 % | 89.9% | 89.9% | |

**Critères :**

- ❌ gain de RMSE sur les données récentes : +1.9% (exigé : au moins 2%)
- ✅ le challenger gagne dans 93% des rééchantillonnages bootstrap (exigé : 90%)
- ✅ RMSE sur la référence fixe : -1.1% (tolérance : +2%)
- ✅ couverture de la fourchette sur les données récentes : 91% (exigé : 85%)

**Entraînement :** lightgbm (engineered), 20 essais Optuna, meilleur essai n° 12. Run MLflow `c75a2e1335d1464ebd0bd61e14662e3d`.

_Décision : critère(s) non rempli(s) : le champion reste en place_
