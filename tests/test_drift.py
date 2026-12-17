"""Suivi du drift (Evidently) : décisions, sorties et lecture par la page Admin « Drift »."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from immoprix.api.main import create_app
from immoprix.api.settings import Settings
from immoprix.config import FEATURES, MODEL_PATH, MONITORING_PARAMS, TARGET
from immoprix.monitoring import drift, simulate
from immoprix.ui.client import ApiClient
from immoprix.ui.drift import list_analyses

from .conftest import synthetic_housing

PARAMS = MONITORING_PARAMS | {"min_rows": 500, "min_labeled_rows": 500}


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def _frame(model, X: pd.DataFrame, seed: int, actual: np.ndarray | None = None) -> pd.DataFrame:
    """Estimations du modèle et vrais prix proches (±15 %) : un marché où le modèle est juste."""
    pred, lower, upper = model.predict_interval(X)
    if actual is None:
        actual = pred * np.exp(np.random.default_rng(seed).normal(0, 0.15, len(X)))
    return X.assign(actual=actual, prediction=pred, lower=lower, upper=upper)


@pytest.fixture(scope="module")
def reference(model):
    return _frame(model, synthetic_housing(3000, 10)[0], seed=10)


@pytest.fixture(scope="module")
def neutral(model):
    return _frame(model, synthetic_housing(1500, 11)[0], seed=11).assign(model_version=1)


def test_same_distribution_gives_no_alert(reference, neutral, tmp_path):
    summary = drift.analyze(neutral, reference, PARAMS, out_dir=tmp_path / "neutre")
    assert summary["status"] == "ok" and not summary["drift_detected"]
    assert summary["data_drift"]["drifted_features"] == []
    assert abs(summary["performance"]["rmse_increase"]) < PARAMS["alert_rmse_increase"]
    assert summary["model_versions"] == [1]

    files = {p.name for p in (tmp_path / "neutre").iterdir()}
    assert files == {"donnees.html", "performance.html", "summary.json"}
    saved = json.loads((tmp_path / "neutre" / "summary.json").read_text(encoding="utf-8"))
    assert saved["message"] == summary["message"]


def test_shifted_feature_is_detected(reference, neutral, model):
    X = neutral[FEATURES].assign(HouseAge=neutral["HouseAge"] + 25)
    summary = drift.analyze(_frame(model, X, 0, neutral["actual"].to_numpy()), reference, PARAMS)
    assert summary["status"] == "alerte"
    assert summary["data_drift"]["drifted_features"] == ["HouseAge"]
    assert "HouseAge" in summary["message"]


def test_concept_drift_is_caught_by_performance_only(reference, neutral):
    concept = neutral.assign(actual=neutral["actual"] * 1.4)  # mêmes entrées, prix réels en hausse
    summary = drift.analyze(concept, reference, PARAMS)
    assert summary["data_drift"]["alert"] is False
    assert summary["performance"]["alert"] is True
    assert summary["performance"]["mean_error"] < 0  # le modèle sous-estime
    assert "performance dégradée" in summary["message"]


def test_too_few_rows_gives_no_conclusion(reference, neutral):
    summary = drift.analyze(neutral.head(100), reference, PARAMS)
    assert summary["status"] == "insuffisant" and summary["data_drift"] is None


def test_unlabeled_traffic_checks_data_drift_only(reference, neutral):
    summary = drift.analyze(neutral.assign(actual=np.nan), reference, PARAMS)
    assert summary["status"] == "ok" and summary["performance"] is None
    assert "performance non évaluée" in summary["message"]


def test_cli_reads_simulated_traffic_through_the_api(tmp_path, reference, monkeypatch, capsys):
    X, y = synthetic_housing(3000, 12)
    pool = X.assign(**{TARGET: y})
    settings = Settings(
        _env_file=None,
        api_key="k",
        admin_api_key="a",
        database_url=f"sqlite:///{(tmp_path / 'p.db').as_posix()}",
        rate_limit="1000/minute",
    )
    with TestClient(create_app(settings)) as http:
        client = ApiClient("http://testserver", api_key="k", admin_key="a", http=http)
        simulate.run("marche_en_hausse", 600, client, pool=pool)
        monkeypatch.setattr(drift, "ApiClient", lambda *args: client)
        monkeypatch.setattr(drift, "reference_frame", lambda: reference)
        monkeypatch.setattr(drift, "DRIFT_DIR", tmp_path / "drift")
        monkeypatch.setattr(drift, "MONITORING_PARAMS", PARAMS)
        monkeypatch.setattr(drift.analyze, "__defaults__", (PARAMS, None))
        code = drift.main(["--scenario", "marche_en_hausse", "--fail-on-alert"])

    assert code == 1  # alerte : performance dégradée
    assert "marche_en_hausse" in capsys.readouterr().out
    [analysis] = list_analyses(tmp_path / "drift")
    assert analysis.name == "marche_en_hausse" and analysis.summary["labeled_rows"] == 600
    assert set(analysis.reports) == {"Drift des données", "Performance"}
    assert list(analysis.feature_table()["feature"]) == FEATURES


def test_reference_is_the_test_split_with_served_predictions():
    ref = drift.reference_frame()
    assert {"actual", "prediction", "lower", "upper", *FEATURES} <= set(ref.columns)
    rmse = float(np.sqrt(np.mean((ref["prediction"] - ref["actual"]) ** 2)))
    assert 0.3 < rmse < 0.5


def test_drift_page_shows_the_alert_and_reports(tmp_path, reference, neutral, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from immoprix.config import ROOT_DIR
    from immoprix.ui import drift as ui_drift

    concept = neutral.assign(actual=neutral["actual"] * 1.4)
    drift.analyze(concept, reference, PARAMS, out_dir=tmp_path / "marche")
    monkeypatch.setattr(ui_drift, "DRIFT_DIR", tmp_path)
    monkeypatch.setenv("ADMIN_API_KEY", "a")
    monkeypatch.chdir(ROOT_DIR / "app")
    at = AppTest.from_file(str(ROOT_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.switch_page("vues/admin_drift.py")
    at.run()
    assert not at.exception, at.exception
    assert "performance dégradée" in at.error[0].value
    assert [m.label for m in at.metric][:3] == [
        "Estimations analysées",
        "Vrais prix connus",
        "Features en drift",
    ]
    assert [t.label for t in at.tabs] == ["Drift des données", "Performance"]
