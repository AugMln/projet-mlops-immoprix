import json
import subprocess
import sys

import joblib
import mlflow
import pytest

from immoprix import export_model, registry
from immoprix.config import CHAMPION_ALIAS, FEATURES, REGISTERED_MODEL_NAME
from immoprix.models import MODEL_FAMILIES
from immoprix.tracking import evaluate_and_log

from .conftest import synthetic_housing


def _log_candidate(test_rmse: float, family: str = "lightgbm") -> dict:
    """Entraîne et enregistre un petit modèle avec fourchettes, comme le fait le tuning."""
    X_train, y_train = synthetic_housing(200, 0)
    X_test, y_test = synthetic_housing(80, 1)
    pipeline = MODEL_FAMILIES[family].build(feature_engineering=False, n_estimators=20)
    with mlflow.start_run():
        out = evaluate_and_log(
            pipeline, X_train, y_train, X_test, y_test, cv_folds=2, log_model=True, alpha=0.1
        )
    metrics = out["metrics"] | {"test_rmse": test_rmse}  # RMSE imposé pour tester la décision
    return {"model_family": family, "feature_set": "raw", "model_uri": out["model_uri"], **metrics}


def test_first_model_becomes_champion_then_better_one_replaces_it(mlflow_tmp):
    first = registry.register_candidate(_log_candidate(test_rmse=0.40))
    assert (first["version"], first["alias"]) == (1, CHAMPION_ALIAS)

    worse = registry.register_candidate(_log_candidate(test_rmse=0.45))
    assert (worse["version"], worse["alias"]) == (2, registry.CHALLENGER_ALIAS)

    better = registry.register_candidate(_log_candidate(test_rmse=0.35))
    assert (better["version"], better["alias"]) == (3, CHAMPION_ALIAS)

    client = mlflow.MlflowClient()
    champion = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    assert int(champion.version) == 3
    assert champion.tags["test_rmse"] == "0.3500"
    assert champion.tags["model_family"] == "lightgbm"


def test_registering_same_model_twice_is_idempotent(mlflow_tmp):
    candidate = _log_candidate(test_rmse=0.40)
    registry.register_candidate(candidate)
    again = registry.register_candidate(candidate)
    assert again["newly_registered"] is False
    assert again["version"] == 1
    assert again["alias"] == CHAMPION_ALIAS


@pytest.fixture
def exported(mlflow_tmp, tmp_path, monkeypatch):
    model_path, meta_path = tmp_path / "models" / "model.joblib", tmp_path / "models" / "meta.json"
    monkeypatch.setattr(export_model, "MODEL_PATH", model_path)
    monkeypatch.setattr(export_model, "METADATA_PATH", meta_path)
    registry.register_candidate(_log_candidate(test_rmse=0.40))
    export_model.export_champion()
    return model_path, meta_path


def test_export_writes_model_and_metadata(exported):
    model_path, meta_path = exported
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_version"] == 1
    assert meta["features"] == FEATURES
    assert meta["interval"]["confidence"] == pytest.approx(0.9)
    assert "test_rmse" in meta["metrics"]

    model = joblib.load(model_path)
    X, _ = synthetic_housing(10, 2)
    pred, lower, upper = model.predict_interval(X)
    assert (lower <= pred).all() and (pred <= upper).all()


def test_exported_model_loads_without_training_dependencies(exported):
    """L'API n'installe ni mlflow, ni pandera, ni optuna : le modèle doit se charger sans."""
    model_path, _ = exported
    code = (
        "import sys\n"
        "for m in ('mlflow', 'pandera', 'optuna', 'xgboost'): sys.modules[m] = None\n"
        "import joblib, pandas as pd\n"
        f"model = joblib.load(r'{model_path}')\n"
        "row = [4.0, 30.0, 5.0, 1.0, 1000.0, 3.0, 36.0, -120.0]\n"
        f"X = pd.DataFrame([row], columns={FEATURES})\n"
        "print(model.predict_interval(X)[0][0])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) > 0
