"""Service de prédiction : modèle exporté (models/) + métadonnées + explications SHAP.

Indépendant de FastAPI : les routes ne font que convertir les requêtes et les réponses.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from immoprix.config import FEATURES, TARGET_CAP
from immoprix.explain import ShapExplainer, explain_one

USD_PER_UNIT = 100_000  # la cible est en 100 K$
LOW_POPULATION = 100  # en dessous, le prix médian du secteur repose sur trop peu de logements
NEGLIGIBLE = 0.005  # contribution inférieure à 500 $ : « presque aucun effet »

# Sujet des phrases d'explication, pour chaque thème de `immoprix.explain.GROUP_LABELS`
SUBJECTS = {
    "Revenu du quartier": "Le revenu du quartier",
    "Emplacement": "L'emplacement",
    "Taille des logements": "La taille des logements",
    "Occupation des logements": "L'occupation des logements",
    "Ancienneté du bâti": "L'ancienneté du bâti",
    "Population du secteur": "La population du secteur",
}


def to_usd(value: float) -> int:
    return int(round(value * USD_PER_UNIT, -2))  # à la centaine de dollars


def _k_usd(value: float) -> str:
    return f"{abs(value) * 100:.0f} K$"


def contribution_sentence(theme: str, value: float) -> str:
    subject = SUBJECTS.get(theme, theme)
    if abs(value) < NEGLIGIBLE:
        return f"{subject} n'a presque aucun effet sur le prix."
    direction = "fait monter" if value > 0 else "fait baisser"
    return f"{subject} {direction} le prix de {_k_usd(value)}."


class ModelService:
    def __init__(self, models_dir: Path):
        self.model = joblib.load(models_dir / "model.joblib")
        self.metadata: dict[str, Any] = json.loads(
            (models_dir / "metadata.json").read_text(encoding="utf-8")
        )
        self.explainer = ShapExplainer(self.model)
        self.confidence: float = self.metadata["interval"]["confidence"]
        # Bornes d'écrêtage apprises sur le train : au-delà, la valeur est ramenée à la borne
        steps = self.explainer.preprocess.named_steps  # pipeline[:-1] : étape « preprocess »
        clipper = getattr(steps.get("preprocess"), "named_steps", steps).get("clip")
        self._clip_bounds = (
            pd.DataFrame({"low": clipper.lower_bounds_, "high": clipper.upper_bounds_})
            if clipper is not None
            else pd.DataFrame(columns=["low", "high"])
        )

    @property
    def version(self) -> int:
        return int(self.metadata["model_version"])

    @property
    def family(self) -> str:
        return str(self.metadata.get("model_family"))

    def _warnings(self, X: pd.DataFrame, upper: np.ndarray) -> list[list[str]]:
        """Points d'attention de chaque ligne. Contrôles vectorisés sur tout le lot : seules
        les lignes signalées sont parcourues (un lot de 1 000 biens en compte peu)."""
        population = X["Population"].to_numpy(dtype=float)
        low_population = population < LOW_POPULATION
        features = list(self._clip_bounds.index)
        values = X[features].to_numpy(dtype=float)
        low = self._clip_bounds["low"].to_numpy(dtype=float)
        high = self._clip_bounds["high"].to_numpy(dtype=float)
        unusual = (values < low) | (values > high)
        if "Population" in features:  # petit secteur : déjà signalé par son propre message
            unusual[:, features.index("Population")] &= ~low_population
        high_end = np.asarray(upper) > TARGET_CAP

        warnings: list[list[str]] = [[] for _ in range(len(X))]
        for i in np.flatnonzero(low_population | unusual.any(axis=1) | high_end):
            if low_population[i]:
                warnings[i].append(
                    f"Secteur très peu peuplé ({population[i]:.0f} habitants) : son prix médian "
                    "repose sur quelques logements, l'estimation est moins fiable."
                )
            for j in np.flatnonzero(unusual[i]):
                value = values[i, j]
                bound = low[j] if value < low[j] else high[j]
                warnings[i].append(
                    f"{features[j]} = {value:g} est inhabituel : le modèle le traite comme "
                    f"{bound:.3g}."
                )
            if high_end[i]:
                warnings[i].append(
                    "Bien haut de gamme : les données d'entraînement s'arrêtent à 500 K$, "
                    "le prix réel peut être plus élevé que l'estimation."
                )
        return warnings

    def predict(self, X: pd.DataFrame) -> list[dict[str, Any]]:
        """Prix, fourchette et points d'attention pour chaque ligne de X (8 features brutes)."""
        X = X[FEATURES]
        pred, lower, upper = self.model.predict_interval(X)
        warnings = self._warnings(X, upper)
        return [
            {
                "price": float(p),
                "price_usd": to_usd(p),
                "interval": {
                    "confidence": self.confidence,
                    "lower": float(lo),
                    "upper": float(hi),
                    "lower_usd": to_usd(lo),
                    "upper_usd": to_usd(hi),
                },
                "warnings": w,
            }
            for p, lo, hi, w in zip(pred, lower, upper, warnings, strict=True)
        ]

    def explain(self, features: dict[str, float]) -> dict[str, Any]:
        """Prédiction d'un bien + contributions SHAP par thème (triées) et par feature."""
        prediction = self.predict(pd.DataFrame([features]))[0]
        exp = explain_one(self.explainer, features)
        themes = sorted(exp["contributions"].items(), key=lambda kv: abs(kv[1]), reverse=True)
        if not np.isclose(exp["prediction"], prediction["price"]):
            raise RuntimeError("Explication incohérente avec la prédiction")
        return prediction | {
            "base_price": exp["base_value"],
            "base_price_usd": to_usd(exp["base_value"]),
            "contributions": [
                {
                    "theme": theme,
                    "contribution": value,
                    "contribution_usd": to_usd(value),
                    "sentence": contribution_sentence(theme, value),
                }
                for theme, value in themes
            ],
            "feature_contributions": exp["feature_contributions"],
        }
