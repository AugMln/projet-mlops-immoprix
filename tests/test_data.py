import pandas as pd
import pytest

from immoprix.config import FEATURES, TARGET
from immoprix.data import (
    CLIPPED_FEATURES,
    TARGET_CAP,
    QuantileClipper,
    build_preprocessor,
    clean,
    load_data,
    split,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_data()


def test_load_data_columns(raw_df):
    assert list(raw_df.columns) == FEATURES + [TARGET]
    assert len(raw_df) == 20640


def test_clean_removes_capped_target_and_na():
    df = pd.DataFrame(
        {**{f: [1.0, 2.0, 3.0, None] for f in FEATURES}, TARGET: [1.0, TARGET_CAP, 2.0, 1.0]}
    )
    out = clean(df)
    assert len(out) == 2
    assert (out[TARGET] < TARGET_CAP).all()
    assert out.isna().sum().sum() == 0


def test_split_sizes_and_no_overlap(raw_df):
    df = clean(raw_df)
    X_train, X_test, y_train, y_test = split(df)
    assert len(X_train) + len(X_test) == len(df)
    assert len(X_test) == pytest.approx(0.2 * len(df), abs=1)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert list(X_train.columns) == FEATURES


def test_split_is_reproducible(raw_df):
    df = clean(raw_df)
    a = split(df)[0]
    b = split(df)[0]
    pd.testing.assert_frame_equal(a, b)


def test_quantile_clipper_bounds_learned_on_fit_only():
    train = pd.DataFrame({"a": range(101), "b": range(101)}, dtype=float)
    clipper = QuantileClipper(columns=["a"], lower=0.1, upper=0.9).fit(train)
    test = pd.DataFrame({"a": [-1000.0, 50.0, 1000.0], "b": [-1000.0, 50.0, 1000.0]})
    out = clipper.transform(test)
    assert out["a"].tolist() == [10.0, 50.0, 90.0]
    assert out["b"].tolist() == [-1000.0, 50.0, 1000.0]  # colonne non écrêtée


def test_build_preprocessor_outputs_dataframe(raw_df):
    X = raw_df[FEATURES]
    out = build_preprocessor(scale=True).fit_transform(X)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == FEATURES
    assert out.mean().abs().max() < 1e-6
    unscaled = build_preprocessor(scale=False).fit_transform(X)
    assert unscaled[CLIPPED_FEATURES].max().le(X[CLIPPED_FEATURES].max()).all()
