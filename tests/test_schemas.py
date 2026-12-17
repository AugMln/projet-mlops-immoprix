import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from immoprix.config import FEATURE_BOUNDS, FEATURES, TARGET
from immoprix.schemas import validate_features, validate_raw


@pytest.fixture
def valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MedInc": [8.3252, 3.5],
            "HouseAge": [41.0, 20.0],
            "AveRooms": [6.98, 5.0],
            "AveBedrms": [1.02, 1.1],
            "Population": [322.0, 1500.0],
            "AveOccup": [2.55, 3.0],
            "Latitude": [37.88, 34.05],
            "Longitude": [-122.23, -118.24],
            TARGET: [4.526, 2.1],
        }
    )


def test_valid_data_passes(valid_df):
    pd.testing.assert_frame_equal(validate_raw(valid_df), valid_df)
    validate_features(valid_df[FEATURES])


@pytest.mark.parametrize("feature", FEATURES)
def test_out_of_range_feature_is_rejected(valid_df, feature):
    valid_df.loc[0, feature] = FEATURE_BOUNDS[feature][1] + 1
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_missing_value_is_rejected(valid_df):
    valid_df.loc[1, "MedInc"] = None
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_target_above_cap_is_rejected(valid_df):
    valid_df.loc[0, TARGET] = 6.0
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_more_bedrooms_than_rooms_is_rejected(valid_df):
    valid_df.loc[0, "AveBedrms"] = valid_df.loc[0, "AveRooms"] + 1
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df)


def test_missing_or_extra_column_is_rejected(valid_df):
    with pytest.raises(SchemaErrors):
        validate_raw(valid_df.drop(columns="Latitude"))
    with pytest.raises(SchemaErrors):
        validate_features(valid_df)  # la cible n'est pas une feature


def test_all_errors_are_reported_at_once(valid_df):
    valid_df.loc[0, "MedInc"] = -1.0
    valid_df.loc[1, "Latitude"] = 60.0
    with pytest.raises(SchemaErrors) as exc:
        validate_raw(valid_df)
    assert set(exc.value.failure_cases["column"]) >= {"MedInc", "Latitude"}
