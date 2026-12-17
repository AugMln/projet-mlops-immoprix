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

from immoprix.config import (
    INTERVAL_SCALE_POWER,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    RANDOM_STATE,
)
from immoprix.console import utf8_console
from immoprix.intervals import ConformalRegressor, coverage_by_price_band, interval_metrics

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


def interval_figure(y_true: pd.Series, pred, lower, upper, alpha: float) -> plt.Figure:
    """Fourchettes sur un échantillon du test + couverture par tranche de prix prédit."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.sort(rng.choice(len(pred), size=min(80, len(pred)), replace=False))
    order = idx[np.argsort(pred[idx])]
    x = np.arange(len(order))
    y = np.asarray(y_true)
    axes[0].fill_between(x, lower[order], upper[order], alpha=0.3, label="Fourchette")
    axes[0].plot(x, pred[order], lw=1, label="Prédiction")
    axes[0].scatter(x, y[order], s=8, color="crimson", label="Prix réel", zorder=3)
    axes[0].set(xlabel="Biens du test (triés par prédiction)", ylabel="Prix (100 K$)")
    axes[0].set_title(f"Fourchettes à {1 - alpha:.0%} (80 biens)")
    axes[0].legend()

    bands = coverage_by_price_band(y_true, pred, lower, upper)
    labels = [f"{b.left:.1f}–{b.right:.1f}" for b in bands.index]
    axes[1].bar(labels, bands["coverage"])
    axes[1].axhline(1 - alpha, color="crimson", lw=1, ls="--", label="Cible")
    axes[1].set(ylim=(0, 1), xlabel="Prix prédit (100 K$)", ylabel="Couverture")
    axes[1].set_title("Couverture par tranche de prix")
    axes[1].legend()
    fig.tight_layout()
    return fig


def evaluate_and_log(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int,
    log_model: bool = False,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Dans le run MLflow actif : CV sur le train, entraînement complet, test, figures.

    Si `alpha` est donné, le modèle est enveloppé dans un `ConformalRegressor` : fourchettes
    à (1 - alpha), dont la couverture et la largeur sont mesurées sur le test.
    Renvoie les métriques et, si `log_model`, l'URI du modèle enregistré.
    """
    metrics = cross_val_metrics(pipeline, X_train, y_train, cv_folds)
    if alpha is None:
        model = pipeline.fit(X_train, y_train)
        fitted_pipeline = model
    else:
        model = ConformalRegressor(
            pipeline, alpha=alpha, scale_power=INTERVAL_SCALE_POWER, cv=cv_folds
        ).fit(X_train, y_train)
        fitted_pipeline = model.estimator_
    y_pred = model.predict(X_test)
    metrics |= regression_metrics(y_test, y_pred, prefix="test_")

    mlflow.log_params(_loggable_params(fitted_pipeline.named_steps["model"]))
    mlflow.log_param("cv_folds", cv_folds)
    mlflow.log_param("n_features_model", len(fitted_pipeline[:-1].get_feature_names_out()))
    figures = diagnostic_figures(y_test, y_pred)

    if alpha is not None:
        _, lower, upper = model.predict_interval(X_test)
        metrics |= interval_metrics(y_test, lower, upper, prefix="test_")
        bands = coverage_by_price_band(y_test, y_pred, lower, upper)
        metrics["test_interval_coverage_worst_band"] = float(bands["coverage"].min())
        metrics["conformal_quantile"] = model.quantile_
        mlflow.log_params({"interval_alpha": alpha, "interval_scale_power": model.scale_power})
        figures["intervals.png"] = interval_figure(y_test, y_pred, lower, upper, alpha)

    mlflow.log_metrics(metrics)
    for name, fig in figures.items():
        mlflow.log_figure(fig, f"figures/{name}")
        plt.close(fig)

    result: dict[str, Any] = {"metrics": metrics}
    if log_model:
        example = X_train.head(5)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            code_paths=[str(PACKAGE_DIR)],  # le modèle utilise nos transformers
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        result["model_uri"] = info.model_uri
    return result
