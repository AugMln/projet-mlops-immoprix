"""Familles de modèles comparées et leurs espaces de recherche Optuna.

Chaque modèle est un `Pipeline` complet : pré-traitement (écrêtage, features construites
optionnelles, standardisation pour le linéaire) puis estimateur. Il prend en entrée les
8 features brutes, ce qui permet de le servir tel quel dans l'API.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import optuna
from lightgbm import LGBMRegressor
from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from immoprix.config import RANDOM_STATE
from immoprix.data import build_preprocessor

SearchSpace = Callable[[optuna.Trial], dict[str, Any]]


@dataclass(frozen=True)
class ModelFamily:
    name: str
    factory: Callable[..., RegressorMixin]
    defaults: dict[str, Any] = field(default_factory=dict)
    needs_scaling: bool = False
    search_space: SearchSpace | None = None  # None : pas d'optimisation des hyperparamètres

    def build(self, feature_engineering: bool = True, **params: Any) -> Pipeline:
        estimator = self.factory(**(self.defaults | params))
        preprocessor = build_preprocessor(
            scale=self.needs_scaling, feature_engineering=feature_engineering
        )
        return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def _rf_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 8, 40),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
    }


def _hgb_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 200, 1500, step=100),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
    }


def _xgb_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def _lgbm_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


MODEL_FAMILIES: dict[str, ModelFamily] = {
    f.name: f
    for f in [
        ModelFamily("linear", LinearRegression, needs_scaling=True),
        ModelFamily(
            "random_forest",
            RandomForestRegressor,
            {"n_estimators": 200, "n_jobs": -1, "random_state": RANDOM_STATE},
            search_space=_rf_space,
        ),
        ModelFamily(
            "hist_gb",
            HistGradientBoostingRegressor,
            {"random_state": RANDOM_STATE},
            search_space=_hgb_space,
        ),
        ModelFamily(
            "xgboost",
            XGBRegressor,
            {"n_jobs": -1, "random_state": RANDOM_STATE, "tree_method": "hist"},
            search_space=_xgb_space,
        ),
        ModelFamily(
            "lightgbm",
            LGBMRegressor,
            {"n_jobs": -1, "random_state": RANDOM_STATE, "subsample_freq": 1, "verbose": -1},
            search_space=_lgbm_space,
        ),
    ]
}
