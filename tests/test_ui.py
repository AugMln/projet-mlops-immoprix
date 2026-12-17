"""Interface Streamlit : client de l'API, lots CSV, marché, modèles, et exécution des pages."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from immoprix.api.main import create_app
from immoprix.api.settings import Settings
from immoprix.config import FEATURES, ROOT_DIR, TARGET
from immoprix.ui import batch
from immoprix.ui.client import ApiClient, ApiError
from immoprix.ui.market import OTHER_REGION, Comparables, load_market, region_of
from immoprix.ui.models import load_models

HOUSE = dict(zip(FEATURES, [8.3, 41.0, 6.98, 1.02, 322.0, 2.56, 37.88, -122.23], strict=True))


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        _env_file=None,
        api_key="k",
        admin_api_key="a",
        database_url=f"sqlite:///{(tmp_path / 'p.db').as_posix()}",
        rate_limit="1000/minute",
    )
    with TestClient(create_app(settings)) as http:
        yield ApiClient("http://testserver", api_key="k", admin_key="a", http=http)


# --- Client de l'API -------------------------------------------------------------------


def test_client_predict_explain_and_info(client):
    assert client.health()["status"] == "ok"
    assert client.predict(HOUSE)["price_usd"] > 0
    assert len(client.explain(HOUSE)["contributions"]) == 6
    assert client.model_info()["alias"] == "champion"


def test_client_batch_is_chunked_and_log_is_paginated(client):
    out = client.predict_batch([HOUSE] * 5, chunk_size=2)  # 3 requêtes
    assert len(out) == 5
    log = client.predictions_log(max_rows=4, page_size=3)
    assert len(log) == 4
    assert len(client.predictions_log(page_size=2)) == 5


def test_client_errors_are_readable(client):
    client.api_key = "faux"
    with pytest.raises(ApiError, match="Clé d'API refusée") as exc:
        client.predict(HOUSE)
    assert exc.value.status == 401
    client.api_key = "k"
    with pytest.raises(ApiError) as exc:
        client.predict(HOUSE | {"MedInc": 50})
    assert exc.value.status == 422
    assert exc.value.errors[0]["field"] == "MedInc"


def test_unreachable_api():
    with pytest.raises(ApiError, match="injoignable"):
        ApiClient("http://127.0.0.1:9", timeout=1).health()


# --- Lots CSV --------------------------------------------------------------------------


def test_read_csv_accepts_excel_french_format():
    content = (
        "MedInc;HouseAge;AveRooms;AveBedrms;Population;AveOccup;Latitude;Longitude\n"
        "8,3;41;6,98;1,02;322;2,56;37,88;-122,23\n"
    ).encode("utf-8-sig")
    df = batch.read_csv(content)
    assert df.loc[0, "MedInc"] == pytest.approx(8.3)
    assert df.loc[0, "Longitude"] == pytest.approx(-122.23)


def test_check_and_enrich_keep_invalid_rows_with_reason():
    data = pd.DataFrame(
        [HOUSE, HOUSE | {"MedInc": 50}, HOUSE | {"AveBedrms": 9.0}, HOUSE | {"HouseAge": None}]
    )
    checked = batch.check(data)
    assert checked.valid_rows == [0]
    assert "MedInc doit être ≤ 20" in checked.errors[1]
    assert "ne peut pas dépasser AveRooms" in checked.errors[2]
    assert "non numérique" in checked.errors[3]

    fake = {"price_usd": 400_000, "interval": {"lower_usd": 1, "upper_usd": 2}, "warnings": []}
    out = batch.enrich(checked, lambda rows: [fake] * len(rows))
    assert list(out["statut"]) == ["estimé", "erreur", "erreur", "erreur"]
    assert out.loc[0, "prix_estime_usd"] == 400_000
    assert batch.to_csv_bytes(out).startswith(b"\xef\xbb\xbf")  # BOM : accents lisibles sous Excel


def test_missing_columns_are_reported():
    checked = batch.check(pd.DataFrame([{"MedInc": 3.0}]))
    assert "Latitude" in checked.missing_columns and not checked.valid_rows


# --- Marché et comparables --------------------------------------------------------------


def test_regions():
    regions = region_of([37.77, 34.05, 40.80], [-122.42, -118.24, -124.16])
    assert list(regions) == ["Baie de San Francisco", "Agglomération de Los Angeles", OTHER_REGION]


def test_comparables_find_closest_sectors(tmp_path):
    rows = [HOUSE | {TARGET: 4.0}, HOUSE | {"Latitude": 34.05, "Longitude": -118.24, TARGET: 2.0}]
    rows += [
        HOUSE | {"MedInc": 2.0 + i / 10, "Latitude": 36.0 + i / 10, TARGET: 1.0} for i in range(8)
    ]
    path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    market = load_market(path)
    assert market.loc[0, "price_usd"] == 400_000
    found = Comparables(market).find(HOUSE, k=3)
    assert found.index[0] == 0 and found["distance_km"].iloc[0] == 0


# --- Modèles (MLflow ou export CSV) ----------------------------------------------------


def test_models_fall_back_to_csv_export():
    view = load_models("http://127.0.0.1:9", timeout=0.5)
    assert view.source.startswith("export CSV")
    assert view.runs["test_rmse"].is_monotonic_increasing
    assert "champion" in set(view.versions["alias"])
    assert view.runs["test_interval_coverage"].dtype == float  # NaN, pas None


# --- Pages Streamlit ------------------------------------------------------------------


@pytest.mark.parametrize(
    "page",
    ["accueil", "estimer", "lot", "marche", "admin_modeles", "admin_production", "admin_drift"],
)
def test_pages_run_without_exception_even_if_api_is_down(page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # API injoignable : message, pas de crash
    monkeypatch.setenv("ADMIN_API_KEY", "a")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    monkeypatch.chdir(ROOT_DIR / "app")  # pas de .env ici : les clés locales ne sont pas lues
    at = AppTest.from_file(str(ROOT_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    if page != "accueil":
        at.switch_page(f"vues/{page}.py")
        at.run()
    assert not at.exception, at.exception
