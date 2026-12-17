"""Alignement du Model Registry sur la version déployée (déploiement continu)."""

import httpx
import mlflow
import mlflow.sklearn
import pytest

from immoprix import promote, registry
from immoprix.config import CHAMPION_ALIAS, REGISTERED_MODEL_NAME

from .test_registry import _log_candidate


@pytest.fixture
def two_versions(mlflow_tmp):
    """v1 champion, v2 challenger (moins bonne sur le test, mais c'est elle qu'on déploie)."""
    registry.register_candidate(_log_candidate(test_rmse=0.40))
    registry.register_candidate(_log_candidate(test_rmse=0.45))


def _champion() -> mlflow.entities.model_registry.ModelVersion:
    return mlflow.MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)


def test_deployed_version_becomes_champion_with_traceability_tags(two_versions):
    out = promote.promote(2, commit="abc1234", url="https://api.test")
    assert (out["previous_champion"], out["changed"]) == (1, True)

    champion = _champion()
    assert int(champion.version) == 2
    assert champion.tags["deployed_commit"] == "abc1234"
    assert champion.tags["deployed_url"] == "https://api.test"
    assert "deployed_at" in champion.tags

    again = promote.promote(2)
    assert again["changed"] is False  # redéploiement du même modèle : rien ne change


def test_unknown_version_is_refused(two_versions):
    with pytest.raises(mlflow.exceptions.MlflowException):
        promote.promote(9)
    assert int(_champion().version) == 1


def test_served_model_is_read_from_health():
    def health(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok", "model_version": 2, "commit": "abc"})

    http = httpx.Client(transport=httpx.MockTransport(health))
    assert promote.served_model("https://api.test/", http) == {"version": 2, "commit": "abc"}


def test_cli_promotes_the_version_served_in_production(two_versions, monkeypatch):
    monkeypatch.setattr(promote, "setup_mlflow", lambda: None)
    monkeypatch.setattr(promote, "served_model", lambda url: {"version": 2, "commit": "def"})
    promote.main(["--url", "https://api.test"])
    assert _champion().tags["deployed_commit"] == "def"


def test_retrained_model_missing_from_registry_is_registered_from_models_dir(
    two_versions, tmp_path, monkeypatch
):
    """v3 réentraînée par retrain.yml (MLflow du runner) : absente du Registry local."""
    import json
    import shutil

    from immoprix.config import METADATA_PATH, MODEL_PATH

    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(MODEL_PATH, models / "model.joblib")
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    meta |= {"model_version": 3, "alias": "challenger", "retrain": {"id": "r1"}}
    (models / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(promote, "MODEL_PATH", models / "model.joblib")
    monkeypatch.setattr(promote, "METADATA_PATH", models / "metadata.json")

    out = promote.promote(3, commit="c0ffee")
    assert (out["version"], out["previous_champion"]) == (3, 1)
    champion = _champion()
    assert int(champion.version) == 3
    assert champion.tags["source"] == "retrain.yml"
    assert champion.tags["deployed_commit"] == "c0ffee"
    loaded = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    assert hasattr(loaded, "predict_interval")

    with pytest.raises(mlflow.exceptions.MlflowException):  # ni au Registry ni dans models/
        promote.promote(7)
