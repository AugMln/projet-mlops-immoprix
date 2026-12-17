"""Réentraînement : découpage sans fuite, bootstrap apparié, décision et export du challenger."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from immoprix import export_model
from immoprix.config import FEATURES, MODEL_PATH, MONITORING_PARAMS, RETRAIN_PARAMS, TARGET
from immoprix.monitoring import drift, retrain

from .conftest import synthetic_housing

FAST = RETRAIN_PARAMS | {"n_trials": 2, "cv_folds": 2, "min_new_rows": 200, "bootstrap": 200}
MONITORING = MONITORING_PARAMS | {"min_rows": 100, "min_labeled_rows": 100}


def _with_target(seed: int, n: int) -> pd.DataFrame:
    X, y = synthetic_housing(n, seed)
    return X.assign(**{TARGET: y})


def test_recent_data_split_keeps_duplicates_on_one_side():
    base = _with_target(0, 300).rename(columns={TARGET: "actual"})
    labeled = pd.concat([base, base.sample(200, random_state=1)], ignore_index=True)  # doublons
    fit, hold = retrain.split_recent(labeled, holdout_size=0.3)
    assert len(fit) + len(hold) == len(labeled) and 0.2 < len(hold) / len(labeled) < 0.4

    def keys(df):
        return set(pd.util.hash_pandas_object(df[FEATURES], index=False))

    assert not keys(fit) & keys(hold)


def test_paired_bootstrap_measures_confidence():
    rng = np.random.default_rng(0)
    y = rng.uniform(1, 4, 400)
    noisy = y + rng.normal(0, 0.5, 400)
    better = y + rng.normal(0, 0.3, 400)
    assert retrain.paired_bootstrap(y, noisy, better, n=300) > 0.95
    assert retrain.paired_bootstrap(y, better, noisy, n=300) < 0.05
    assert retrain.paired_bootstrap(y, noisy, noisy, n=300) == 0.0  # égalité : pas un gain


@pytest.fixture
def isolated(tmp_path, monkeypatch, mlflow_tmp):
    """Monde synthétique : train, référence et trafic suivent la même loi (le champion réel,
    appris sur la Californie, y est mauvais : un challenger doit le battre)."""
    from immoprix.monitoring import datasets

    monkeypatch.setattr(retrain, "train_set", lambda: _with_target(1, 800))
    monkeypatch.setattr(retrain, "reference_set", lambda: _with_target(2, 400))
    monkeypatch.setattr(drift, "reference_set", lambda: _with_target(2, 400))
    monkeypatch.setattr(datasets, "train_set", lambda: _with_target(1, 800))
    monkeypatch.setattr(export_model, "MODEL_PATH", tmp_path / "models" / "model.joblib")
    monkeypatch.setattr(export_model, "METADATA_PATH", tmp_path / "models" / "metadata.json")
    return tmp_path


def _current(model, seed: int = 3, n: int = 600) -> pd.DataFrame:
    df = _with_target(seed, n)
    pred, lower, upper = model.predict_interval(df[FEATURES])
    return df[FEATURES].assign(
        prediction=pred, lower=lower, upper=upper, actual=df[TARGET].to_numpy(), model_version=1
    )


def test_challenger_is_trained_compared_and_exported(isolated):
    champion = joblib.load(MODEL_PATH)
    out = isolated / "retrain" / "r1"
    decision = retrain.retrain(
        _current(champion), out, force=True, params=FAST, monitoring=MONITORING
    )

    assert decision["accepted"], decision["checks"]
    assert decision["challenger_version"] == decision["champion_version"] + 1
    assert decision["data"]["fit_rows"] + decision["data"]["holdout_rows"] == 600
    assert decision["data"]["train_rows"] == 800 and decision["data"]["reference_rows"] == 400
    assert decision["confidence"] >= FAST["min_confidence"]

    meta = json.loads((isolated / "models" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["alias"] == "champion" and meta["model_version"] == decision["challenger_version"]
    assert meta["retrain"]["replaces_version"] == decision["champion_version"]
    model = joblib.load(isolated / "models" / "model.joblib")
    _, lower, upper = model.predict_interval(_with_target(4, 5)[FEATURES])
    assert (lower < upper).all()

    assert {p.name for p in out.iterdir()} == {"decision.json", "comparison.md", "drift"}
    md = (out / "comparison.md").read_text(encoding="utf-8")
    assert "challenger v" in md and "Merger cette PR" in md and md.count("✅") == 4


def test_no_drift_alert_means_no_retraining(isolated):
    champion = joblib.load(MODEL_PATH)
    calm = MONITORING | {"feature_drift_threshold": 10.0, "alert_rmse_increase": 10.0}
    calm |= {"alert_min_coverage": 0.0}
    decision = retrain.retrain(_current(champion), isolated / "r2", params=FAST, monitoring=calm)
    assert not decision["accepted"] and "pas d'alerte" in decision["reason"]
    assert "comparison" not in decision
    assert not (isolated / "models").exists()  # rien d'exporté
    assert "pas de réentraînement" in (isolated / "r2" / "comparison.md").read_text("utf-8")


def test_too_few_labels_means_no_retraining(isolated):
    champion = joblib.load(MODEL_PATH)
    current = _current(champion)
    current.loc[current.index[50:], "actual"] = np.nan  # 50 vrais prix connus seulement
    decision = retrain.retrain(
        current, isolated / "r3", force=True, params=FAST, monitoring=MONITORING
    )
    assert not decision["accepted"] and "trop peu" in decision["reason"]


def test_worse_challenger_is_rejected(isolated, monkeypatch):
    champion = joblib.load(MODEL_PATH)
    # Challenger saboté : +5 M$ sur chaque bien, pire que tout modèle raisonnable
    real_train = retrain.train_challenger

    def sabotaged(*args, **kwargs):
        model, info = real_train(*args, **kwargs)
        original = model.predict_interval

        def shifted(X):
            pred, lower, upper = original(X)
            return pred + 50.0, lower + 50.0, upper + 50.0

        model.predict_interval = shifted
        return model, info

    monkeypatch.setattr(retrain, "train_challenger", sabotaged)
    decision = retrain.retrain(
        _current(champion), isolated / "r4", force=True, params=FAST, monitoring=MONITORING
    )
    assert not decision["accepted"]
    gain, confidence = decision["checks"][:2]  # jugés sur les données récentes (holdout)
    assert not gain["ok"] and not confidence["ok"]
    assert "non retenu" in (isolated / "r4" / "comparison.md").read_text("utf-8")
    assert not (isolated / "models").exists()


def test_cli_reads_traffic_through_the_api_and_writes_workflow_outputs(
    isolated, monkeypatch, capsys
):
    from fastapi.testclient import TestClient

    from immoprix.api.main import create_app
    from immoprix.api.settings import Settings
    from immoprix.monitoring import simulate
    from immoprix.ui.client import ApiClient

    settings = Settings(
        _env_file=None,
        api_key="k",
        admin_api_key="a",
        database_url=f"sqlite:///{(isolated / 'p.db').as_posix()}",
        rate_limit="1000/minute",
    )
    outputs = isolated / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    monkeypatch.setattr(retrain, "setup_mlflow", lambda: None)
    with TestClient(create_app(settings)) as http:
        client = ApiClient("http://testserver", api_key="k", admin_key="a", http=http)
        run = simulate.run("hausse_revenus", 300, client, pool=_with_target(5, 1000))
        monkeypatch.setattr(retrain, "ApiClient", lambda *args: client)
        args = ["--request-prefix", run["request_prefix"], "--force"]
        code = retrain.main([*args, "--out-dir", str(isolated / "cli")])

    assert code == 0
    assert "300 estimations récentes lues" in capsys.readouterr().out
    values = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    assert values["accepted"] == "false" and values["id"] == "cli"  # 300 < 500 vrais prix
    decision = json.loads((isolated / "cli" / "decision.json").read_text(encoding="utf-8"))
    assert decision["drift"]["rows"] == 300 and "trop peu" in decision["reason"]
