"""Feature engineering : transformers scikit-learn intégrés au pipeline du modèle.

L'API reçoit toujours les 8 features brutes ; les features construites sont calculées
dans le pipeline, à l'identique à l'entraînement et en production.

- `RatioFeatures`        : part des chambres dans les pièces, personnes par pièce.
- `GeoDistanceFeatures`  : distances (km) aux grands pôles urbains et à la côte pacifique.
- `GeoClusterSimilarity` : similarité aux centres de secteurs géographiques (KMeans appris
  sur le train), utile aussi au modèle linéaire, qui ne sait pas découper l'espace.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel

EARTH_RADIUS_KM = 6371.0

CITIES: dict[str, tuple[float, float]] = {
    "SanFrancisco": (37.7749, -122.4194),
    "LosAngeles": (34.0522, -118.2437),
    "SanDiego": (32.7157, -117.1611),
    "Sacramento": (38.5816, -121.4944),
}

# Tracé simplifié de la côte pacifique californienne, du nord au sud (lat, lon)
COASTLINE: list[tuple[float, float]] = [
    (41.99, -124.21),  # frontière de l'Oregon
    (40.80, -124.16),  # Eureka
    (40.44, -124.41),  # Cap Mendocino
    (39.44, -123.81),  # Fort Bragg
    (38.95, -123.73),  # Point Arena
    (38.32, -123.07),  # Bodega Bay
    (37.99, -123.00),  # Point Reyes
    (37.78, -122.51),  # San Francisco (Ocean Beach)
    (37.46, -122.44),  # Half Moon Bay
    (36.95, -122.02),  # Santa Cruz
    (36.60, -121.89),  # Monterey
    (36.27, -121.82),  # Big Sur
    (35.64, -121.19),  # San Simeon
    (35.37, -120.86),  # Morro Bay
    (34.58, -120.64),  # Point Arguello
    (34.45, -120.47),  # Point Conception
    (34.41, -119.70),  # Santa Barbara
    (34.27, -119.27),  # Ventura
    (34.03, -118.78),  # Malibu
    (33.99, -118.48),  # Santa Monica
    (33.75, -118.40),  # Palos Verdes
    (33.66, -118.00),  # Huntington Beach
    (33.46, -117.69),  # Dana Point
    (33.19, -117.38),  # Oceanside
    (32.85, -117.27),  # La Jolla
    (32.53, -117.12),  # frontière du Mexique
]


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Distance orthodromique (km), vectorisée."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _densify(points: list[tuple[float, float]], step: int = 20) -> np.ndarray:
    """Interpole `step` points par segment : la distance au tracé devient quasi exacte."""
    pts = np.asarray(points)
    t = np.linspace(0, 1, step, endpoint=False)[:, None]
    segments = [a + t * (b - a) for a, b in zip(pts[:-1], pts[1:], strict=True)]
    return np.vstack([*segments, pts[-1:]])


_COAST_POINTS = _densify(COASTLINE)


class _StatelessTransformer(BaseEstimator, TransformerMixin):
    """Base des transformers sans apprentissage : ajoutent des colonnes au DataFrame."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.asarray([*self.feature_names_in_, *self._new_columns()], dtype=object)

    def _new_columns(self) -> list[str]:
        raise NotImplementedError


class RatioFeatures(_StatelessTransformer):
    def _new_columns(self) -> list[str]:
        return ["BedrmsRatio", "PeoplePerRoom"]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(
            BedrmsRatio=X["AveBedrms"] / X["AveRooms"],
            PeoplePerRoom=X["AveOccup"] / X["AveRooms"],
        )


class GeoDistanceFeatures(_StatelessTransformer):
    def _new_columns(self) -> list[str]:
        return [f"Dist{city}" for city in CITIES] + ["DistNearestCity", "DistCoast"]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        lat, lon = X["Latitude"].to_numpy(), X["Longitude"].to_numpy()
        dists = {
            f"Dist{city}": haversine_km(lat, lon, c_lat, c_lon)
            for city, (c_lat, c_lon) in CITIES.items()
        }
        coast = haversine_km(
            lat[:, None], lon[:, None], _COAST_POINTS[:, 0], _COAST_POINTS[:, 1]
        ).min(axis=1)
        return X.assign(
            **dists,
            DistNearestCity=np.min(list(dists.values()), axis=0),
            DistCoast=coast,
        )


class GeoClusterSimilarity(BaseEstimator, TransformerMixin):
    """Similarité gaussienne (RBF) de chaque bien aux centres KMeans de (Latitude, Longitude)."""

    def __init__(self, n_clusters: int = 10, gamma: float = 1.0, random_state: int = 42):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(X[["Latitude", "Longitude"]].to_numpy())
        return self

    def _new_columns(self) -> list[str]:
        return [f"GeoCluster{i}" for i in range(self.n_clusters)]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        sim = rbf_kernel(
            X[["Latitude", "Longitude"]].to_numpy(),
            self.kmeans_.cluster_centers_,
            gamma=self.gamma,
        )
        return X.assign(**dict(zip(self._new_columns(), sim.T, strict=True)))

    def get_feature_names_out(self, input_features=None):
        return np.asarray([*self.feature_names_in_, *self._new_columns()], dtype=object)


def feature_engineering_steps(
    n_clusters: int = 10, gamma: float = 1.0, random_state: int = 42
) -> list[tuple[str, TransformerMixin]]:
    """Étapes de feature engineering, à insérer dans le pipeline du modèle."""
    return [
        ("ratios", RatioFeatures()),
        ("geo_dist", GeoDistanceFeatures()),
        ("geo_clusters", GeoClusterSimilarity(n_clusters, gamma, random_state)),
    ]
