"""Évaluation des modèles et journalisation dans MLflow (partagé par train et tuning)."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from immoprix.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, RANDOM_STATE
from immoprix.console import utf8_console

PACKAGE_DIR = Path(__file__).resolve().parent


# Figures enregistrées dans MLflow, jamais affichées : backend sans fenêtre (Tk plante hors
# du thread principal et n'existe pas en CI).
plt.switch_backend("Agg")


def setup_mlflow(tracking_uri: str = MLFLOW_TRACKING_URI) -> None:
    utf8_console()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def regression_metrics(y_true, y_pred, prefix: str = "") -> dict[str, float]:
    return {
        f"{prefix}rmse": float(root_mean_squared_error(y_true, y_pred)),
        f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}r2": float(r2_score(y_true, y_pred)),
    }


def cross_val_metrics(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: int
) -> dict[str, float]:
    """Validation croisée k-fold (mélangée, reproductible) : moyennes et écart-type du RMSE."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
    )
    rmse = -scores["test_neg_root_mean_squared_error"]
    return {
        "cv_rmse": float(rmse.mean()),
        "cv_rmse_std": float(rmse.std()),
        "cv_mae": float(-scores["test_neg_mean_absolute_error"].mean()),
        "cv_r2": float(scores["test_r2"].mean()),
    }


def diagnostic_figures(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, plt.Figure]:
    """Prédit vs réel et résidus, sur le jeu de test (cible en 100 K$)."""
    residuals = y_true - y_pred

    fig_pred, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    lims = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, color="crimson", lw=1)
    ax.set(xlabel="Prix réel (100 K$)", ylabel="Prix prédit (100 K$)", title="Prédit vs réel")

    fig_res, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, residuals, s=4, alpha=0.3)
    axes[0].axhline(0, color="crimson", lw=1)
    axes[0].set(xlabel="Prix prédit (100 K$)", ylabel="Résidu", title="Résidus vs prédiction")
    axes[1].hist(residuals, bins=60)
    axes[1].set(xlabel="Résidu (100 K$)", title="Distribution des résidus")
    fig_res.tight_layout()

    return {"pred_vs_actual.png": fig_pred, "residuals.png": fig_res}


def _loggable_params(estimator) -> dict[str, Any]:
    return {
        k: v
        for k, v in estimator.get_params().items()
        if isinstance(v, int | float | str | bool) and not k.startswith("verbos")
    }


def evaluate_and_log(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int,
    log_model: bool = False,
) -> dict[str, Any]:
    """Dans le run MLflow actif : CV sur le train, entraînement complet, test, figures.

    Renvoie les métriques et, si `log_model`, l'URI du modèle enregistré.
    """
    metrics = cross_val_metrics(pipeline, X_train, y_train, cv_folds)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics |= regression_metrics(y_test, y_pred, prefix="test_")

    mlflow.log_params(_loggable_params(pipeline.named_steps["model"]))
    mlflow.log_param("cv_folds", cv_folds)
    mlflow.log_param("n_features_model", len(pipeline[:-1].get_feature_names_out()))
    mlflow.log_metrics(metrics)
    for name, fig in diagnostic_figures(y_test, y_pred).items():
        mlflow.log_figure(fig, f"figures/{name}")
        plt.close(fig)

    result: dict[str, Any] = {"metrics": metrics}
    if log_model:
        example = X_train.head(5)
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=infer_signature(example, pipeline.predict(example)),
            input_example=example,
            code_paths=[str(PACKAGE_DIR)],  # le pipeline utilise nos transformers
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        result["model_uri"] = info.model_uri
    return result
