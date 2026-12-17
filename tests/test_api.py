"""Tests de l'API avec le vrai modèle exporté (models/, versionné par git) et SQLite temporaire."""

import pytest
from fastapi.testclient import TestClient

from immoprix.api.db import normalize_database_url
from immoprix.api.main import create_app
from immoprix.api.settings import Settings
from immoprix.explain import GROUP_LABELS

API_KEY, ADMIN_KEY = "cle-test", "cle-admin"
HOUSE = {
    "MedInc": 3.87,
    "HouseAge": 29.0,
    "AveRooms": 5.4,
    "AveBedrms": 1.1,
    "Population": 1166.0,
    "AveOccup": 2.9,
    "Latitude": 34.26,
    "Longitude": -118.49,
}
AUTH = {"X-API-Key": API_KEY}


def make_client(tmp_path, **overrides) -> TestClient:
    settings = Settings(
        _env_file=None,
        **{
            "api_key": API_KEY,
            "admin_api_key": ADMIN_KEY,
            "database_url": f"sqlite:///{(tmp_path / 'predictions.db').as_posix()}",
            "rate_limit": "1000/minute",
        }
        | overrides,
    )
    return TestClient(create_app(settings))


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        yield c


def test_health_is_public(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_family"] == "lightgbm"
    assert body["auth_enabled"] and body["database_ok"]
    assert body["commit"] is None  # commit inconnu hors déploiement


@pytest.mark.parametrize(
    ("image_commit", "render_commit", "expected"),
    [("abc1234", "", "abc1234"), ("", "def5678", "def5678"), ("abc1234", "def5678", "abc1234")],
)
def test_health_shows_deployed_commit(tmp_path, monkeypatch, image_commit, render_commit, expected):
    """Le CD attend que /health affiche le commit déployé (image GHCR ou Render).

    Sur Render, l'image contient GIT_COMMIT vide : RENDER_GIT_COMMIT doit alors l'emporter.
    """
    monkeypatch.setenv("GIT_COMMIT", image_commit)
    monkeypatch.setenv("RENDER_GIT_COMMIT", render_commit)
    with make_client(tmp_path) as c:
        assert c.get("/health").json()["commit"] == expected


def test_predict_requires_valid_api_key(client):
    assert client.post("/predict", json=HOUSE).status_code == 401
    assert client.post("/predict", json=HOUSE, headers={"X-API-Key": "faux"}).status_code == 401
    assert client.post("/predict", json=HOUSE, headers=AUTH).status_code == 200


def test_without_api_key_setting_predictions_are_open(tmp_path):
    with make_client(tmp_path, api_key="") as c:
        assert c.post("/predict", json=HOUSE).status_code == 200
        assert c.get("/health").json()["auth_enabled"] is False


def test_predict_returns_price_interval_and_version(client):
    body = client.post("/predict", json=HOUSE, headers=AUTH).json()
    interval = body["interval"]
    assert interval["lower"] < body["price"] < interval["upper"]
    assert interval["confidence"] == pytest.approx(0.9)
    assert body["price_usd"] == pytest.approx(body["price"] * 100_000, abs=50)
    assert body["model_version"] >= 1
    assert body["warnings"] == []


@pytest.mark.parametrize(
    ("change", "field", "message"),
    [
        ({"MedInc": 50}, "MedInc", "inférieur ou égal à 20"),
        ({"Latitude": 10}, "Latitude", "supérieur ou égal à 32"),
        ({"HouseAge": "vieux"}, "HouseAge", "doit être un nombre"),
        ({"Couleur": "bleu"}, "Couleur", "champ inconnu"),
        ({"AveBedrms": 9.0}, "corps", "ne peut pas dépasser AveRooms"),
    ],
)
def test_invalid_input_gives_clear_422(client, change, field, message):
    response = client.post("/predict", json=HOUSE | change, headers=AUTH)
    assert response.status_code == 422
    body = response.json()
    assert body["detail"] == "Données invalides"
    assert any(e["field"] == field and message in e["message"] for e in body["errors"])


def test_missing_field_and_nan_are_rejected(client):
    missing = {k: v for k, v in HOUSE.items() if k != "MedInc"}
    errors = client.post("/predict", json=missing, headers=AUTH).json()["errors"]
    assert errors == [{"field": "MedInc", "message": "champ obligatoire"}]
    raw = '{"MedInc": NaN' + ", ".join([""] + [f'"{k}": {v}' for k, v in HOUSE.items()][1:]) + "}"
    nan = client.post("/predict", content=raw, headers=AUTH | {"Content-Type": "application/json"})
    assert nan.status_code == 422


def test_warnings_for_unusual_inputs(client):
    house = HOUSE | {"Population": 22.0, "AveOccup": 40.0}
    warnings = client.post("/predict", json=house, headers=AUTH).json()["warnings"]
    assert any("22 habitants" in w for w in warnings)
    assert any(w.startswith("AveOccup = 40") for w in warnings)
    assert not any(w.startswith("Population =") for w in warnings)  # pas de doublon


def test_batch_warnings_match_single_ones(client):
    """Avertissements calculés sur tout le lot : chaque ligne garde les siens, dans l'ordre."""
    houses = [
        HOUSE,
        HOUSE | {"Population": 22.0, "AveOccup": 40.0},
        HOUSE | {"MedInc": 15.0, "Latitude": 37.45, "Longitude": -122.18},  # haut de gamme
        HOUSE | {"AveRooms": 150.0, "AveBedrms": 40.0, "Population": 30_000.0},
    ]
    batch = client.post("/predict/batch", json={"items": houses}, headers=AUTH).json()
    singles = [client.post("/predict", json=h, headers=AUTH).json()["warnings"] for h in houses]
    assert [p["warnings"] for p in batch["predictions"]] == singles
    assert singles[0] == [] and all(singles[1:])


def test_batch_matches_single_predictions(client):
    other = HOUSE | {"MedInc": 8.0, "Latitude": 37.8, "Longitude": -122.4}
    body = client.post("/predict/batch", json={"items": [HOUSE, other]}, headers=AUTH).json()
    single = client.post("/predict", json=other, headers=AUTH).json()
    assert len(body["predictions"]) == 2
    assert body["predictions"][1]["price"] == pytest.approx(single["price"])


def test_batch_size_limits(tmp_path):
    with make_client(tmp_path, batch_max_size=2) as c:
        too_many = c.post("/predict/batch", json={"items": [HOUSE] * 3}, headers=AUTH)
        assert too_many.status_code == 413
        empty = c.post("/predict/batch", json={"items": []}, headers=AUTH)
        assert empty.status_code == 422


def test_explain_contributions_add_up_to_price(client):
    body = client.post("/explain", json=HOUSE, headers=AUTH).json()
    contributions = body["contributions"]
    assert {c["theme"] for c in contributions} == set(GROUP_LABELS.values())
    total = body["base_price"] + sum(c["contribution"] for c in contributions)
    assert total == pytest.approx(body["price"])
    sizes = [abs(c["contribution"]) for c in contributions]
    assert sizes == sorted(sizes, reverse=True)
    assert contributions[0]["sentence"].startswith("L'emplacement fait monter le prix de")


def test_model_info(client):
    assert client.get("/model-info").status_code == 401
    info = client.get("/model-info", headers=AUTH).json()
    assert info["alias"] == "champion" and "test_rmse" in info["metrics"]


def test_rate_limit(tmp_path):
    with make_client(tmp_path, rate_limit="2/minute") as c:
        codes = [c.post("/predict", json=HOUSE, headers=AUTH).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        limited = c.post("/predict", json=HOUSE, headers=AUTH)
        assert int(limited.headers["Retry-After"]) >= 1
        assert c.get("/health").status_code == 200  # la supervision n'est pas limitée


def test_request_id_is_propagated_to_response_and_log(client):
    headers = AUTH | {"X-Request-ID": "agent-42"}
    response = client.post("/predict", json=HOUSE, headers=headers)
    assert response.headers["X-Request-ID"] == "agent-42"
    assert response.json()["request_id"] == "agent-42"
    weird = client.get("/health", headers={"X-Request-ID": "x" * 200})
    assert len(weird.headers["X-Request-ID"]) == 32  # identifiant invalide remplacé

    log = client.get("/admin/predictions", headers={"X-API-Key": ADMIN_KEY}).json()
    assert log["items"][0]["request_id"] == "agent-42"


def test_prediction_log_and_admin_access(client):
    client.post("/predict", json=HOUSE, headers=AUTH)
    client.post("/predict/batch", json={"items": [HOUSE, HOUSE]}, headers=AUTH)
    client.post("/explain", json=HOUSE, headers=AUTH)

    assert client.get("/admin/predictions", headers=AUTH).status_code == 401
    log = client.get("/admin/predictions", headers={"X-API-Key": ADMIN_KEY}).json()
    assert log["total"] == 4
    assert [r["endpoint"] for r in log["items"]] == ["explain", "batch", "batch", "predict"]
    record = log["items"][-1]
    assert record["MedInc"] == HOUSE["MedInc"] and record["latency_ms"] > 0
    assert record["created_at"].endswith(("Z", "+00:00"))  # UTC
    page = client.get("/admin/predictions?limit=1&offset=1", headers={"X-API-Key": ADMIN_KEY})
    assert page.json()["items"][0]["endpoint"] == "batch"


def test_admin_disabled_without_admin_key(tmp_path):
    with make_client(tmp_path, admin_api_key="") as c:
        response = c.get("/admin/predictions", headers={"X-API-Key": ""})
        assert response.status_code == 503


def test_log_failure_does_not_break_prediction(client):
    def broken(rows):
        raise RuntimeError("base indisponible")

    client.app.state.store.add = broken
    assert client.post("/predict", json=HOUSE, headers=AUTH).status_code == 200
    assert "immoprix_prediction_log_errors_total 1.0" in client.get("/metrics").text


def test_prometheus_metrics(client):
    client.post("/predict", json=HOUSE, headers=AUTH)
    client.post("/predict", json=HOUSE)
    text = client.get("/metrics").text
    assert 'immoprix_http_requests_total{method="POST",route="/predict",status="200"} 1.0' in text
    assert 'immoprix_http_requests_total{method="POST",route="/predict",status="401"} 1.0' in text
    assert 'immoprix_predictions_total{endpoint="predict"} 1.0' in text
    assert 'immoprix_model_info{family="lightgbm"' in text
    client.get("/docs")
    client.get("/inconnue")
    text = client.get("/metrics").text
    assert 'route="/docs",status="200"' in text
    assert 'route="non_trouvee",status="404"' in text
    assert "_created" not in text


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgres://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("sqlite:///x.db", "sqlite:///x.db"),
    ],
)
def test_neon_url_uses_psycopg(url, expected):
    assert normalize_database_url(url) == expected


def test_empty_database_url_falls_back_to_sqlite(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    assert Settings(_env_file=None).database_url.startswith("sqlite:///")
