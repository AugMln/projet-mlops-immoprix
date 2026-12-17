"""Export des runs MLflow en CSV et lecture de la page Admin « Modèles » (REST et repli CSV)."""

import httpx
import mlflow
import pandas as pd
import pytest

from immoprix import mlflow_report, registry
from immoprix.config import CHAMPION_ALIAS, MLFLOW_EXPERIMENT
from immoprix.ui import models as ui_models

from .test_registry import _log_candidate


def _log_run(name: str, stage: str, cv_rmse: float | None, test_rmse: float) -> None:
    tags = {"stage": stage, "model_family": "lightgbm", "feature_set": "engineered"}
    with mlflow.start_run(run_name=name, tags=tags):
        mlflow.log_param("n_estimators", 100)
        metrics = {"test_rmse": test_rmse} | ({"cv_rmse": cv_rmse} if cv_rmse else {})
        mlflow.log_metrics(metrics)


@pytest.fixture
def exported_csv(mlflow_tmp, tmp_path, monkeypatch):
    """Expérience factice (références, essais, parent sans métrique) + champion, exportée."""
    _log_run("lgbm", "baseline", cv_rmse=0.42, test_rmse=0.41)
    _log_run("lgbm-optuna", "tuning", cv_rmse=0.39, test_rmse=0.38)
    _log_run("essai-1", "trial", cv_rmse=0.45, test_rmse=0.44)
    _log_run("baselines", "baseline", cv_rmse=None, test_rmse=0.0)  # run parent : exclu
    registry.register_candidate(_log_candidate(test_rmse=0.40))

    monkeypatch.setattr(mlflow_report, "MLFLOW_REPORT_DIR", tmp_path / "export")
    monkeypatch.setattr(mlflow_report, "setup_mlflow", lambda: None)
    mlflow_report.main()
    return tmp_path / "export"


def test_export_writes_runs_trials_and_registry(exported_csv):
    runs = pd.read_csv(exported_csv / "runs.csv")
    assert list(runs["run"])[:2] == ["lgbm-optuna", "lgbm"]  # triés par cv_rmse
    assert "baselines" not in set(runs["run"])
    assert {"stage", "model_family", "metrics.cv_rmse", "params.n_estimators"} <= set(runs)

    trials = pd.read_csv(exported_csv / "optuna_trials.csv")
    assert list(trials["run"]) == ["essai-1"]

    reg = pd.read_csv(exported_csv / "registry.csv")
    assert reg.loc[0, "aliases"] == CHAMPION_ALIAS
    assert reg.loc[0, "version"] == 1


def test_admin_page_reads_the_export(exported_csv):
    view = ui_models.load_models("http://127.0.0.1:9", timeout=0.5, export_dir=exported_csv)
    assert view.source.startswith("export CSV")
    assert list(view.runs["run"]) == ["lgbm-optuna", "lgbm"]  # triés par RMSE de test
    assert view.versions.loc[0, "alias"] == CHAMPION_ALIAS


def _fake_mlflow(request: httpx.Request) -> httpx.Response:
    """Réponses minimales de l'API REST MLflow utilisées par la page « Modèles »."""
    path = request.url.path.removeprefix("/api/2.0/mlflow")

    def run(name, stage, metrics):
        return {
            "info": {"run_id": f"{name}-id"},
            "data": {
                "tags": [
                    {"key": "mlflow.runName", "value": name},
                    {"key": "stage", "value": stage},
                    {"key": "model_family", "value": "lightgbm"},
                ],
                "metrics": [{"key": k, "value": v} for k, v in metrics.items()],
            },
        }

    if path == "/experiments/get-by-name":
        assert request.url.params["experiment_name"] == MLFLOW_EXPERIMENT
        return httpx.Response(200, json={"experiment": {"experiment_id": "1"}})
    if path == "/runs/search":
        runs = [
            run("rf", "baseline", {"cv_rmse": 0.50, "test_rmse": 0.49}),
            run("lgbm-optuna", "tuning", {"cv_rmse": 0.39, "test_rmse": 0.38}),
            run("baselines", "baseline", {}),  # parent sans cv_rmse : ignoré
        ]
        return httpx.Response(200, json={"runs": runs})
    if path == "/registered-models/get":
        aliases = [{"alias": "champion", "version": "2"}, {"alias": "challenger", "version": "1"}]
        return httpx.Response(200, json={"registered_model": {"aliases": aliases}})
    if path == "/model-versions/search":
        versions = [
            {"version": v, "creation_timestamp": "1765000000000", "run_id": f"r{v}"}
            for v in ("1", "2")
        ]
        return httpx.Response(200, json={"model_versions": versions})
    return httpx.Response(404)


def test_admin_page_prefers_the_mlflow_server(monkeypatch):
    real_client = httpx.Client
    monkeypatch.setattr(
        ui_models.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(_fake_mlflow), **kw),
    )
    view = ui_models.load_models("http://mlflow.test/")
    assert view.source == "MLflow (serveur)"
    assert list(view.runs["run"]) == ["lgbm-optuna", "rf"]
    assert view.runs["test_mae"].isna().all()  # métrique absente : NaN
    assert list(view.versions["version"]) == [2, 1]
    assert list(view.versions["alias"]) == ["champion", "challenger"]
