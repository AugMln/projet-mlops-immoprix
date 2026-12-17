"""Explication des prédictions par valeurs SHAP (notebook 02_shap, API, Streamlit).

Pour un bien, la valeur SHAP d'une feature est sa contribution au prix prédit, en 100 K$ :

    prix prédit = valeur de base (prix moyen prédit sur le train) + somme des contributions

Le modèle reçoit les 8 features brutes mais le régresseur voit 26 features (brutes +
construites, voir `immoprix.features`). Les contributions sont calculées sur ces 26 features,
puis peuvent être regroupées en 6 thèmes métier (`GROUP_LABELS`) : la somme d'un groupe
reste exacte, et un agent lit « l'emplacement ajoute +80 K$ » plutôt que dix contributions
de distances et de secteurs.

Calcul : pour LightGBM (le champion), TreeSHAP exact est intégré à la bibliothèque
(`predict(..., pred_contrib=True)`) : l'API n'a pas besoin du paquet `shap`. Pour les autres
modèles à base d'arbres, on se rabat sur `shap.TreeExplainer` (dépendance d'entraînement).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

# Thèmes métier, et thème de chaque feature vue par le régresseur
GROUP_LABELS: dict[str, str] = {
    "revenu": "Revenu du quartier",
    "emplacement": "Emplacement",
    "taille": "Taille des logements",
    "occupation": "Occupation des logements",
    "anciennete": "Ancienneté du bâti",
    "population": "Population du secteur",
}
_FEATURE_GROUPS: dict[str, str] = {
    "MedInc": "revenu",
    "HouseAge": "anciennete",
    "AveRooms": "taille",
    "AveBedrms": "taille",
    "BedrmsRatio": "taille",
    "AveOccup": "occupation",
    "PeoplePerRoom": "occupation",
    "Population": "population",
    "Latitude": "emplacement",
    "Longitude": "emplacement",
}
# Familles de features générées : DistSanFrancisco, …, DistCoast ; GeoCluster0…9
_PREFIX_GROUPS: dict[str, str] = {"Dist": "emplacement", "GeoCluster": "emplacement"}


def feature_group(feature: str) -> str:
    """Thème métier d'une feature (brute ou construite)."""
    if feature in _FEATURE_GROUPS:
        return _FEATURE_GROUPS[feature]
    for prefix, group in _PREFIX_GROUPS.items():
        if feature.startswith(prefix):
            return group
    raise KeyError(f"Feature sans thème métier : {feature!r} (à ajouter dans explain.py)")


@dataclass
class ShapResult:
    """Contributions SHAP d'un lot de biens (une ligne par bien, unité : 100 K$)."""

    values: pd.DataFrame  # contributions par feature vue par le régresseur
    base_value: float  # prix moyen prédit (valeur de base, identique pour tous les biens)
    data: pd.DataFrame  # valeurs de ces features (après pré-traitement), pour les graphiques

    @property
    def prediction(self) -> pd.Series:
        return self.base_value + self.values.sum(axis=1)

    def grouped(self) -> pd.DataFrame:
        """Contributions sommées par thème métier (colonnes : libellés de `GROUP_LABELS`)."""
        groups = [GROUP_LABELS[feature_group(f)] for f in self.values.columns]
        out = self.values.T.groupby(groups, sort=False).sum().T
        return out[[label for label in GROUP_LABELS.values() if label in out.columns]]

    def importance(self, grouped: bool = False) -> pd.Series:
        """Importance globale : moyenne des |contributions|, triée par ordre décroissant."""
        values = self.grouped() if grouped else self.values
        return values.abs().mean().sort_values(ascending=False)


class ShapExplainer:
    """Explique un modèle exporté (`ConformalRegressor`) ou un `Pipeline` scikit-learn."""

    def __init__(self, model):
        pipeline = getattr(model, "estimator_", model)  # ConformalRegressor → pipeline ajusté
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Pipeline scikit-learn attendu, reçu {type(pipeline).__name__}")
        self.preprocess = pipeline[:-1]
        self.regressor = pipeline[-1]
        self.feature_names: list[str] = list(self.preprocess.get_feature_names_out())
        self._tree_explainer = None

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Features vues par le régresseur (brutes écrêtées + construites)."""
        return self.preprocess.transform(X)[self.feature_names]

    def explain(self, X: pd.DataFrame) -> ShapResult:
        Xt = self.transform(X)
        if type(self.regressor).__name__ == "LGBMRegressor":
            contrib = self.regressor.predict(Xt, pred_contrib=True)  # dernière colonne : base
            values, base = contrib[:, :-1], float(contrib[0, -1]) if len(contrib) else 0.0
        else:
            values, base = self._shap_tree_values(Xt)
        return ShapResult(
            values=pd.DataFrame(values, index=X.index, columns=self.feature_names),
            base_value=base,
            data=Xt.set_index(X.index),
        )

    def _shap_tree_values(self, Xt: pd.DataFrame) -> tuple[np.ndarray, float]:
        import shap  # dépendance d'entraînement : absente de l'image de l'API

        if self._tree_explainer is None:
            self._tree_explainer = shap.TreeExplainer(self.regressor)
        explanation = self._tree_explainer(Xt, check_additivity=False)
        return np.asarray(explanation.values), float(np.ravel(explanation.base_values)[0])


def explain_one(explainer: ShapExplainer, features: dict[str, float]) -> dict:
    """Explication d'un bien, prête à sérialiser (API) : contributions en 100 K$."""
    result = explainer.explain(pd.DataFrame([features]))
    by_feature = result.values.iloc[0]
    by_group = result.grouped().iloc[0]
    return {
        "base_value": result.base_value,
        "prediction": float(result.prediction.iloc[0]),
        "contributions": {k: float(v) for k, v in by_group.items()},
        "feature_contributions": {k: float(v) for k, v in by_feature.items()},
    }
