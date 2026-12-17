import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from immoprix import train, tuning
from immoprix.config import FEATURES, MLFLOW_EXPERIMENT
from immoprix.models import MODEL_FAMILIES
from immoprix.tracking import regression_metrics, setup_mlflow


def _synthetic(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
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
def data(monkeypatch):
    """Remplace les fichiers DVC par des données synthétiques (la CI n'en a pas)."""
    splits = {"train": _synthetic(300, 0), "test": _synthetic(100, 1)}

    def fake_load_split(path):
        return splits["test" if "test" in str(path) else "train"]

    monkeypatch.setattr(train, "load_split", fake_load_split)
    monkeypatch.setattr(tuning, "load_split", fake_load_split)
    return splits


@pytest.fixture
def mlflow_tmp(tmp_path):
    """MLflow isolé : base SQLite et artefacts dans un dossier temporaire."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=(tmp_path / "art").as_uri())
    setup_mlflow(uri)
    yield uri
    mlflow.set_tracking_uri(None)


@pytest.mark.parametrize("family", list(MODEL_FAMILIES))
@pytest.mark.parametrize("fe", [False, True])
def test_every_family_fits_on_raw_features(family, fe, data):
    X, y = data["train"]
    pipe = MODEL_FAMILIES[family].build(feature_engineering=fe)
    pred = pipe.fit(X, y).predict(X[FEATURES].head(10))
    assert pred.shape == (10,)
    assert np.isfinite(pred).all()


def test_regression_metrics():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], prefix="test_")
    assert m["test_mae"] == pytest.approx(1 / 3)
    assert m["test_rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert set(m) == {"test_rmse", "test_mae", "test_r2"}


def test_baselines_are_tracked_and_sorted(data, mlflow_tmp):
    results = train.run_baselines(families=["linear", "hist_gb"], cv_folds=2)
    assert len(results) == 4
    assert [r["cv_rmse"] for r in results] == sorted(r["cv_rmse"] for r in results)
    runs = mlflow.search_runs(experiment_names=[MLFLOW_EXPERIMENT])
    assert len(runs) == 5  # 1 run parent + 4 runs enfants
    child = runs[runs["tags.stage"] == "baseline"].dropna(subset=["metrics.cv_rmse"])
    assert {"metrics.test_rmse", "metrics.cv_r2", "tags.feature_set"} <= set(child.columns)


def test_select_candidates_skips_non_tunable_and_duplicates():
    baselines = [
        {"model_family": "linear", "feature_set": "engineered", "cv_rmse": 0.1},
        {"model_family": "xgboost", "feature_set": "engineered", "cv_rmse": 0.2},
        {"model_family": "xgboost", "feature_set": "raw", "cv_rmse": 0.3},
        {"model_family": "hist_gb", "feature_set": "raw", "cv_rmse": 0.4},
        {"model_family": "lightgbm", "feature_set": "raw", "cv_rmse": 0.5},
    ]
    chosen = tuning.select_candidates(baselines, top_k=2)
    assert [(c["model_family"], c["feature_set"]) for c in chosen] == [
        ("xgboost", "engineered"),
        ("hist_gb", "raw"),
    ]


def test_tune_family_logs_trials_and_model(data, mlflow_tmp):
    result = tuning.tune_family("hist_gb", "engineered", n_trials=2, cv_folds=2, final_cv_folds=2)
    assert result["model_uri"].startswith("models:/")
    json.dumps(result)  # sérialisable pour reports/tuning.json
    trials = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT], filter_string="tags.stage = 'trial'"
    )
    assert len(trials) == 2
    assert 0 < result["test_interval_coverage"] <= 1
    model = mlflow.sklearn.load_model(result["model_uri"])
    X_test, _ = data["test"]
    pred, lower, upper = model.predict_interval(X_test)  # le modèle enregistré a ses fourchettes
    assert pred.shape == (len(X_test),)
    assert (lower <= pred).all() and (pred <= upper).all()
