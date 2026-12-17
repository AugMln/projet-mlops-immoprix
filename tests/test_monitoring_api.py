"""Boucle de retour : vrais prix (/admin/feedback) et données de suivi (/admin/monitoring)."""

from datetime import UTC, datetime, timedelta

import pytest

from .test_api import ADMIN_KEY, AUTH, HOUSE, make_client

ADMIN = {"X-API-Key": ADMIN_KEY}
HOUSES = [HOUSE, HOUSE | {"MedInc": 6.0}, HOUSE | {"MedInc": 2.0}]


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        # Un lot simulé, une estimation « réelle » et un test de fumée du déploiement
        c.post("/predict/batch", json={"items": HOUSES}, headers=AUTH | {"X-Request-ID": "sim-a-1"})
        c.post("/predict", json=HOUSE, headers=AUTH | {"X-Request-ID": "agent-42"})
        c.post("/predict", json=HOUSE, headers=AUTH | {"X-Request-ID": "smoke-xyz"})
        yield c


def _monitoring(client, **params) -> dict:
    resp = client.get("/admin/monitoring", params=params, headers=ADMIN)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_feedback_is_attached_to_each_house_in_order(client):
    resp = client.post(
        "/admin/feedback", json={"request_id": "sim-a-1", "actual": [4, 3, 1.5]}, headers=ADMIN
    )
    assert resp.json() == {"request_id": "sim-a-1", "received": 3}

    page = _monitoring(client)
    assert page["total"] == 4  # test de fumée exclu par défaut
    by_request = [(r["request_id"], r["item_index"], r["actual"]) for r in page["items"]]
    assert by_request == [
        ("sim-a-1", 0, 4.0),
        ("sim-a-1", 1, 3.0),
        ("sim-a-1", 2, 1.5),
        ("agent-42", 0, None),  # vrai prix pas encore connu
    ]
    first = page["items"][0]
    assert first["MedInc"] == HOUSE["MedInc"] and first["lower"] <= first["prediction"]


def test_feedback_can_be_resent(client):
    body = {"request_id": "agent-42", "actual": [3.0]}
    client.post("/admin/feedback", json=body, headers=ADMIN)
    client.post("/admin/feedback", json=body | {"actual": [3.5]}, headers=ADMIN)
    rows = _monitoring(client, request_prefix="agent-")["items"]
    assert [r["actual"] for r in rows] == [3.5]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"request_id": "inconnu", "actual": [1.0]}, 404),
        ({"request_id": "sim-a-1", "actual": [1.0, 2.0]}, 422),  # 3 biens estimés
        ({"request_id": "sim-a-1", "actual": [-1.0, 2.0, 3.0]}, 422),
        ({"request_id": "pas d'espaces", "actual": [1.0]}, 422),
        ({"request_id": "sim-a-1", "actual": []}, 422),
    ],
)
def test_invalid_feedback_is_refused(client, body, status):
    assert client.post("/admin/feedback", json=body, headers=ADMIN).status_code == status


def test_admin_key_is_required(client):
    assert client.get("/admin/monitoring", headers=AUTH).status_code == 401
    body = {"request_id": "sim-a-1", "actual": [1.0, 2.0, 3.0]}
    assert client.post("/admin/feedback", json=body, headers=AUTH).status_code == 401


def test_monitoring_filters_and_pagination(client):
    assert _monitoring(client, request_prefix="sim-a-")["total"] == 3
    assert _monitoring(client, include_smoke=True)["total"] == 5
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    assert _monitoring(client, since=future)["total"] == 0
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    assert _monitoring(client, since=past)["total"] == 4

    page = _monitoring(client, limit=2, offset=2)
    assert page["total"] == 4
    assert [(r["request_id"], r["item_index"]) for r in page["items"]] == [
        ("sim-a-1", 2),
        ("agent-42", 0),
    ]
