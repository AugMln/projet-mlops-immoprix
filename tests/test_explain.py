import subprocess
import sys

import joblib
import numpy as np
import pytest

from immoprix.config import FEATURES
from immoprix.explain import GROUP_LABELS, ShapExplainer, explain_one, feature_group
from immoprix.intervals import ConformalRegressor
from immoprix.models import MODEL_FAMILIES

from .conftest import synthetic_housing


@pytest.fixture(scope="module")
def data():
    X_train, y_train = synthetic_housing(300, 0)
    X_test, _ = synthetic_housing(50, 1)
    return X_train, y_train, X_test


@pytest.fixture(scope="module")
def champion_like(data):
    """Même structure que le champion : LightGBM + features construites + fourchettes."""
    X_train, y_train, _ = data
    pipeline = MODEL_FAMILIES["lightgbm"].build(feature_engineering=True, n_estimators=30)
    return ConformalRegressor(pipeline, cv=2).fit(X_train, y_train)


def test_contributions_add_up_to_prediction(champion_like, data):
    X_test = data[2]
    res = ShapExplainer(champion_like).explain(X_test)
    assert res.values.shape == (len(X_test), 26)
    assert res.values.index.equals(X_test.index)
    np.testing.assert_allclose(res.prediction, champion_like.predict(X_test), atol=1e-9)


def test_grouped_contributions_keep_the_total(champion_like, data):
    res = ShapExplainer(champion_like).explain(data[2])
    grouped = res.grouped()
    assert list(grouped.columns) == list(GROUP_LABELS.values())
    np.testing.assert_allclose(grouped.sum(axis=1), res.values.sum(axis=1), atol=1e-9)
    imp = res.importance(grouped=True)
    assert imp.is_monotonic_decreasing and (imp >= 0).all()


def test_every_model_feature_has_a_business_theme(champion_like):
    names = ShapExplainer(champion_like).feature_names
    assert {feature_group(f) for f in names} == set(GROUP_LABELS)
    with pytest.raises(KeyError):
        feature_group("Inconnue")


def test_other_tree_models_use_shap_library(data):
    X_train, y_train, X_test = data
    pipeline = MODEL_FAMILIES["random_forest"].build(
        feature_engineering=False, n_estimators=10, max_depth=5
    )
    pipeline.fit(X_train, y_train)
    res = ShapExplainer(pipeline).explain(X_test)
    assert list(res.values.columns) == FEATURES
    np.testing.assert_allclose(res.prediction, pipeline.predict(X_test), atol=1e-6)


def test_explain_one_is_serializable(champion_like, data):
    row = data[2].iloc[0].to_dict()
    out = explain_one(ShapExplainer(champion_like), row)
    assert set(out["contributions"]) == set(GROUP_LABELS.values())
    assert len(out["feature_contributions"]) == 26
    assert all(isinstance(v, float) for v in out["contributions"].values())
    expected = champion_like.predict(data[2].iloc[[0]])[0]
    assert out["prediction"] == pytest.approx(expected)
    assert out["base_value"] + sum(out["contributions"].values()) == pytest.approx(expected)


def test_explaining_lightgbm_does_not_need_shap(champion_like, tmp_path):
    """L'image Docker de l'API n'embarque pas la bibliothèque shap."""
    path = tmp_path / "model.joblib"
    joblib.dump(champion_like, path)
    code = (
        "import sys\n"
        "for m in ('shap', 'mlflow', 'pandera', 'optuna', 'xgboost'): sys.modules[m] = None\n"
        "import joblib\n"
        "from immoprix.explain import ShapExplainer, explain_one\n"
        f"model = joblib.load(r'{path}')\n"
        f"row = dict(zip({FEATURES!r}, [4.0, 30.0, 5.0, 1.0, 1000.0, 3.0, 36.0, -120.0]))\n"
        "print(explain_one(ShapExplainer(model), row)['prediction'])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) > 0
