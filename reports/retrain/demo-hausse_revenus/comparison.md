## Réentraînement demo-hausse_revenus : challenger v2 proposé

**Déclencheur :** Alerte : drift des données (MedInc) et performance dégradée (RMSE 0.461, +24% ; fourchette 88%).

**Données :** 1000 estimations récentes, dont 1000 avec leur vrai prix → 700 ajoutées au train (15740 secteurs), 300 gardées en holdout. Référence fixe : 1967 secteurs du jeu de test.

| | Champion v1 | Challenger | Écart |
|---|---|---|---|
| Données récentes — RMSE | 0.4793 | 0.4693 | -2.1% |
| Données récentes — MAE | 0.3041 | 0.2961 | -2.6% |
| Données récentes — couverture 90 % | 89.3% | 90.3% | |
| Référence fixe — RMSE | 0.3721 | 0.3685 | -1.0% |
| Référence fixe — MAE | 0.2432 | 0.2416 | -0.7% |
| Référence fixe — couverture 90 % | 89.9% | 90.4% | |

**Critères :**

- ✅ gain de RMSE sur les données récentes : +2.1% (exigé : au moins 2%)
- ✅ le challenger gagne dans 96% des rééchantillonnages bootstrap (exigé : 90%)
- ✅ RMSE sur la référence fixe : -1.0% (tolérance : +2%)
- ✅ couverture de la fourchette sur les données récentes : 90% (exigé : 85%)

**Entraînement :** lightgbm (engineered), 20 essais Optuna, meilleur essai n° 0 (réglages du champion). Run MLflow `943f5c7f27ad42338055d2e9a1ae87c3`.

**Merger cette PR** déploie le challenger : CI, puis CD (Render, test de fumée).
Ensuite, `make promote` l'enregistre comme `champion` dans le Registry local.

_Décision : challenger meilleur sur tous les critères_
