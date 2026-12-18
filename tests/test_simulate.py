"""Simulation de trafic : scénarios d'évolution du marché et envoi à l'API."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from immoprix.api.main import create_app
from immoprix.api.settings import Settings
from immoprix.config import FEATURE_BOUNDS, FEATURES, TARGET
from immoprix.monitoring import simulate
from immoprix.ui.client import ApiClient, ApiError

from .conftest import synthetic_housing


@pytest.fixture(scope="module")
def pool() -> pd.DataFrame:
    X, y = synthetic_housing(2000, 5)
    return X.assign(**{TARGET: y})


@pytest.mark.parametrize("name", list(simulate.SCENARIOS))
def test_scenarios_stay_valid_and_reproducible(name, pool):
    df = simulate.make_scenario(name, 300, seed=1, pool=pool)
    assert list(df.columns) == FEATURES + [TARGET] and len(df) == 300
    for feature, (low, high) in FEATURE_BOUNDS.items():
        assert df[feature].between(low, high).all(), feature
    assert (df["AveBedrms"] <= df["AveRooms"]).all()
    assert df[TARGET].between(simulate.MIN_PRICE, simulate.MAX_PRICE).all()
    pd.testing.assert_frame_equal(df, simulate.make_scenario(name, 300, seed=1, pool=pool))


def test_scenarios_shift_what_they_claim(pool):
    neutral = simulate.make_scenario("neutre", 500, seed=2, pool=pool)

    income = simulate.make_scenario("hausse_revenus", 500, seed=2, pool=pool)
    assert np.allclose(income["MedInc"], (neutral["MedInc"] * 1.3).clip(upper=20))
    assert (income[TARGET] >= neutral[TARGET]).all()

    older = simulate.make_scenario("vieillissement", 500, seed=2, pool=pool)
    assert np.allclose(older["HouseAge"], neutral["HouseAge"] + 15)

    concept = simulate.make_scenario("marche_en_hausse", 500, seed=2, pool=pool)
    pd.testing.assert_frame_equal(concept[FEATURES], neutral[FEATURES])  # entrées identiques
    assert concept[TARGET].mean() > 1.15 * neutral[TARGET].mean()

    bay = simulate.make_scenario("concentration_geo", 500, seed=2, pool=pool)
    assert bay["Latitude"].between(37.2, 38.1).all() and (bay["Longitude"] <= -121.8).all()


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


def test_run_sends_predictions_and_actuals(client, pool):
    out = simulate.run("hausse_revenus", 250, client, chunk_size=100, pool=pool)
    rows = client.monitoring(request_prefix=out["request_prefix"])

    assert (out["rows"], out["requests"]) == (250, 3)
    assert len(rows) == 250 and all(r["actual"] is not None for r in rows)
    expected = simulate.make_scenario("hausse_revenus", 250, seed=0, pool=pool)
    assert np.allclose([r["actual"] for r in rows], expected[TARGET])  # rattachés dans l'ordre
    assert np.allclose([r["MedInc"] for r in rows], expected["MedInc"])
    assert 0 < out["rmse"] < 5 and 0 <= out["interval_coverage"] <= 1


def test_production_window_ignores_simulated_traffic(client, pool):
    """Sans préfixe (analyse hebdomadaire), le trafic simulé n'est pas compté."""
    from immoprix.monitoring.drift import load_current

    out = simulate.run("hausse_revenus", 30, client, chunk_size=100, pool=pool)
    client.predict_batch(pool[FEATURES].head(5).to_dict("records"))  # trafic des agents
    assert len(load_current(client, request_prefix=out["request_prefix"])) == 30
    production = load_current(client)
    assert len(production) == 5
    assert not production["request_id"].str.startswith("sim-").any()


def test_feedback_for_unknown_request_fails_after_retries(client):
    with pytest.raises(ApiError) as exc:
        client.send_feedback("jamais-vu", [1.0], retries=2, wait_s=0)
    assert exc.value.status == 404


def test_cli_runs_every_scenario(client, pool, monkeypatch, capsys):
    monkeypatch.setattr(simulate, "ApiClient", lambda *args: client)
    monkeypatch.setattr(simulate, "traffic_pool", lambda: pool)
    simulate.main(["--scenario", "tous", "--rows", "50"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == list(simulate.SCENARIOS)
    assert len(client.monitoring()) == 50 * len(simulate.SCENARIOS)


def test_reference_and_traffic_are_disjoint_halves_of_the_test_set():
    """Sans fuite : la simulation ne tire jamais un secteur de la référence (ni du train)."""
    from immoprix.monitoring import datasets

    ref, traffic, train = datasets.reference_set(), datasets.traffic_pool(), datasets.train_set()
    assert list(ref.columns) == list(traffic.columns) == FEATURES + [TARGET]
    assert abs(len(ref) - len(traffic)) <= 1 and len(ref) > 1500

    def keys(df):
        return set(pd.util.hash_pandas_object(df[FEATURES], index=False))

    assert not keys(ref) & keys(traffic)
    assert not keys(train) & (keys(ref) | keys(traffic))
