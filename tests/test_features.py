import numpy as np
import pandas as pd
import pytest

from immoprix.config import FEATURES
from immoprix.data import build_preprocessor
from immoprix.features import (
    CITIES,
    GeoClusterSimilarity,
    GeoDistanceFeatures,
    RatioFeatures,
    haversine_km,
)


def _houses(coords: list[tuple[float, float]]) -> pd.DataFrame:
    n = len(coords)
    return pd.DataFrame(
        {
            "MedInc": [4.0] * n,
            "HouseAge": [30.0] * n,
            "AveRooms": [5.0] * n,
            "AveBedrms": [1.0] * n,
            "Population": [1000.0] * n,
            "AveOccup": [2.5] * n,
            "Latitude": [lat for lat, _ in coords],
            "Longitude": [lon for _, lon in coords],
        }
    )


def test_haversine_known_distance():
    # San Francisco -> Los Angeles : environ 559 km
    sf, la = CITIES["SanFrancisco"], CITIES["LosAngeles"]
    assert haversine_km(*sf, *la) == pytest.approx(559, abs=5)
    assert haversine_km(*sf, *sf) == pytest.approx(0)


def test_ratio_features():
    out = RatioFeatures().fit_transform(_houses([(37.0, -120.0)]))
    assert out["BedrmsRatio"].iloc[0] == pytest.approx(0.2)
    assert out["PeoplePerRoom"].iloc[0] == pytest.approx(0.5)


def test_geo_distances_are_plausible():
    # Santa Monica (sur la côte), Sacramento (~140 km de la côte), Fresno (~190 km)
    X = _houses([(34.02, -118.49), (38.58, -121.49), (36.74, -119.79)])
    out = GeoDistanceFeatures().fit_transform(X)
    santa_monica, sacramento, fresno = out["DistCoast"]
    assert santa_monica < 5
    assert 100 < sacramento < 180
    assert 150 < fresno < 250
    assert out["DistSacramento"].iloc[1] < 1
    assert (out["DistNearestCity"] <= out[[f"Dist{c}" for c in CITIES]].min(axis=1)).all()


def test_geo_cluster_similarity_learned_on_fit():
    rng = np.random.default_rng(0)
    train = _houses(list(zip(rng.uniform(32, 42, 200), rng.uniform(-124, -114, 200), strict=True)))
    tr = GeoClusterSimilarity(n_clusters=4, gamma=1.0).fit(train)
    out = tr.transform(train.head(5))
    sims = out[[f"GeoCluster{i}" for i in range(4)]]
    assert ((sims > 0) & (sims <= 1)).all().all()
    # un bien placé exactement sur un centre a une similarité de 1 avec ce secteur
    center = tuple(tr.kmeans_.cluster_centers_[0])
    assert tr.transform(_houses([center]))["GeoCluster0"].iloc[0] == pytest.approx(1)


def test_preprocessor_with_feature_engineering():
    rng = np.random.default_rng(1)
    X = _houses(list(zip(rng.uniform(33, 41, 100), rng.uniform(-123, -115, 100), strict=True)))
    pre = build_preprocessor(scale=True, feature_engineering=True)
    out = pre.fit_transform(X)
    names = list(pre.get_feature_names_out())
    assert list(out.columns) == names
    assert names[:8] == FEATURES  # les 8 features brutes sont conservées, en tête
    assert {"BedrmsRatio", "DistCoast", "GeoCluster0"} <= set(names)
    assert not out.isna().any().any()
