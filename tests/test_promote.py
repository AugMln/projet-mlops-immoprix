"""Alignement du Model Registry sur la version déployée (déploiement continu)."""

import httpx
import mlflow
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
