import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from immoprix.intervals import (
    ConformalRegressor,
    conformal_quantile,
    coverage_by_price_band,
    interval_metrics,
)


def _linear_data(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n)})
    y = pd.Series(2 * X["x"] + 5 + rng.normal(0, 1, n))
    return X, y


def test_conformal_quantile_finite_sample_rank():
    scores = np.arange(1, 20, dtype=float)  # n = 19
    # rang ⌈20 × 0.9⌉ = 18 -> 18e plus petit score
    assert conformal_quantile(scores, alpha=0.1) == 18.0
    # trop peu de points pour garantir 99 % : on prend le maximum
    assert conformal_quantile(scores, alpha=0.01) == 19.0


def test_intervals_reach_target_coverage_on_new_data():
    X_train, y_train = _linear_data(2000, 0)
    X_test, y_test = _linear_data(5000, 1)
    model = ConformalRegressor(LinearRegression(), alpha=0.1, scale_power=0, cv=5)
    model.fit(X_train, y_train)
    pred, lower, upper = model.predict_interval(X_test)
    m = interval_metrics(y_test, lower, upper)
    assert m["interval_coverage"] == pytest.approx(0.9, abs=0.02)
    # bruit N(0, 1) : le quantile à 90 % de |erreur| vaut environ 1,645
    assert model.quantile_ == pytest.approx(1.645, abs=0.1)
    assert np.allclose(upper - pred, model.quantile_)


def test_relative_intervals_adapt_to_price_level():
    # bruit proportionnel au niveau : une largeur fixe sous-couvre les valeurs élevées
    rng = np.random.default_rng(3)

    def data(n):
        X = pd.DataFrame({"x": rng.uniform(1, 10, n)})
        return X, pd.Series(X["x"] * (1 + rng.normal(0, 0.1, n)))

    (X_train, y_train), (X_test, y_test) = data(3000), data(5000)
    for power, min_band_coverage in [(0, 0.80), (1, 0.87)]:
        model = ConformalRegressor(LinearRegression(), scale_power=power, cv=5)
        pred, lower, upper = model.fit(X_train, y_train).predict_interval(X_test)
        bands = coverage_by_price_band(y_test, pred, lower, upper)
        if power == 0:
            assert bands["coverage"].iloc[-1] < min_band_coverage  # tranche chère mal couverte
        else:
            assert bands["coverage"].min() > min_band_coverage
            assert (upper - lower)[np.argmax(pred)] > (upper - lower)[np.argmin(pred)]


def test_lower_bound_is_never_negative():
    X, y = _linear_data(500, 2)
    model = ConformalRegressor(LinearRegression(), alpha=0.1, cv=3).fit(X, y)
    _, lower, _ = model.predict_interval(pd.DataFrame({"x": [-10.0]}))  # prédiction < 0
    assert lower[0] == 0.0


def test_interval_metrics():
    m = interval_metrics([1.0, 2.0, 3.0, 10.0], [0, 0, 0, 0], [2, 2, 2, 2], prefix="test_")
    assert m == {"test_interval_coverage": 0.5, "test_interval_mean_width": 2.0}


def test_coverage_by_price_band():
    pred = np.linspace(0, 1, 100)
    bands = coverage_by_price_band(pred, pred, pred - 0.1, pred + 0.1, n_bands=4)
    assert len(bands) == 4
    assert (bands["coverage"] == 1.0).all()
    assert bands["n"].sum() == 100
