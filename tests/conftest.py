"""Fixtures partagées : données synthétiques et MLflow isolé (la CI n'a ni DVC ni serveur)."""

import mlflow
import numpy as np
import pandas as pd
import pytest

from immoprix.config import MLFLOW_EXPERIMENT
from immoprix.tracking import setup_mlflow


def synthetic_housing(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    rooms = rng.uniform(3, 8, n)
    X = pd.DataFrame(
        {
            "MedInc": rng.uniform(1, 10, n),
            "HouseAge": rng.uniform(1, 52, n),
            "AveRooms": rooms,
            "AveBedrms": rooms * rng.uniform(0.15, 0.3, n),
            "Population": rng.uniform(100, 5000, n),
            "AveOccup": rng.uniform(1.5, 5, n),
            "Latitude": rng.uniform(32.5, 42, n),
            "Longitude": rng.uniform(-124, -114.5, n),
        }
    )
    y = 0.4 * X["MedInc"] + rng.normal(0, 0.2, n)
    return X, y.clip(0.15, 5.0)


@pytest.fixture
def mlflow_tmp(tmp_path):
    """MLflow isolé : base SQLite et artefacts dans un dossier temporaire."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=(tmp_path / "art").as_uri())
    setup_mlflow(uri)
    yield uri
    mlflow.set_tracking_uri(None)
