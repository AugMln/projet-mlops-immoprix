"""Intervalles de prédiction par prédiction conforme (conformal prediction).

Principe : on mesure l'erreur absolue |y - ŷ| du modèle sur des données qu'il n'a pas vues,
puis on prend le quantile à 90 % de ces erreurs, noté q. Pour un nouveau bien, la fourchette
[ŷ - q, ŷ + q] contient le vrai prix dans environ 90 % des cas, quel que soit le modèle,
sans hypothèse sur la loi des erreurs.

Deux choix :
- calibration par validation croisée : les erreurs de calibration sont les erreurs
  hors-échantillon d'une CV k-fold sur le train. Aucun échantillon n'est sacrifié et le
  modèle final est entraîné sur tout le train. La couverture réelle est vérifiée sur le test ;
- fourchettes adaptatives : les erreurs grandissent avec le prix. On calibre donc l'erreur
  *relative* |y - ŷ| / ŷ^p (p = `scale_power`, 1 par défaut) et la fourchette vaut
  ŷ ± q·ŷ^p. Avec p = 0, on retrouve une largeur fixe, trop large pour les biens bon marché
  et trop étroite pour les biens chers (couverture de 99 % à 79 % selon la tranche de prix,
  contre 89 % à 91 % avec p = 1).
"""

import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, cross_val_predict

from immoprix.config import RANDOM_STATE


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Quantile conforme : rang ⌈(n + 1)(1 - α)⌉ des scores (correction d'échantillon fini)."""
    n = len(scores)
    rank = min(math.ceil((n + 1) * (1 - alpha)), n)  # au-delà de n : on prend le maximum
    return float(np.sort(scores)[rank - 1])


class ConformalRegressor(BaseEstimator, RegressorMixin):
    """Enveloppe un régresseur : `predict` donne le prix, `predict_interval` la fourchette."""

    def __init__(
        self,
        estimator,
        alpha: float = 0.1,
        scale_power: float = 1.0,
        min_scale: float = 0.3,
        cv: int = 5,
        random_state: int = RANDOM_STATE,
    ):
        self.estimator = estimator
        self.alpha = alpha
        self.scale_power = scale_power
        self.min_scale = min_scale  # plancher de ŷ : évite une fourchette nulle si ŷ ≈ 0
        self.cv = cv
        self.random_state = random_state

    def _scale(self, pred: np.ndarray) -> np.ndarray:
        return np.maximum(pred, self.min_scale) ** self.scale_power

    def fit(self, X: pd.DataFrame, y: pd.Series):
        folds = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_pred = cross_val_predict(clone(self.estimator), X, y, cv=folds)
        self.calibration_scores_ = np.abs(np.asarray(y) - oof_pred) / self._scale(oof_pred)
        self.quantile_ = conformal_quantile(self.calibration_scores_, self.alpha)
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Renvoie (prédiction, borne basse, borne haute). Un prix n'est jamais négatif."""
        pred = self.predict(X)
        half_width = self.quantile_ * self._scale(pred)
        return pred, np.maximum(pred - half_width, 0.0), pred + half_width


def interval_metrics(y_true, lower, upper, prefix: str = "") -> dict[str, float]:
    """Couverture (part des vrais prix dans la fourchette) et largeur moyenne."""
    y_true, lower, upper = np.asarray(y_true), np.asarray(lower), np.asarray(upper)
    inside = (y_true >= lower) & (y_true <= upper)
    return {
        f"{prefix}interval_coverage": float(inside.mean()),
        f"{prefix}interval_mean_width": float(np.mean(upper - lower)),
    }


def coverage_by_price_band(
    y_true, pred: np.ndarray, lower: np.ndarray, upper: np.ndarray, n_bands: int = 5
) -> pd.DataFrame:
    """Couverture par tranche de prix prédit : la fourchette est-elle aussi fiable partout ?"""
    df = pd.DataFrame({"y": np.asarray(y_true), "pred": pred, "lower": lower, "upper": upper})
    df["band"] = pd.qcut(df["pred"], n_bands)
    df["inside"] = (df["y"] >= df["lower"]) & (df["y"] <= df["upper"])
    return df.groupby("band", observed=True).agg(coverage=("inside", "mean"), n=("inside", "size"))
