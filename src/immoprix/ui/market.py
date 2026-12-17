"""Données de marché pour l'interface : secteurs du jeu d'entraînement (prix réels).

- `load_market` : le train produit par DVC (data/processed/train.csv), sinon reconstruit à
  l'identique depuis scikit-learn (même nettoyage, même découpage) : utile dans l'image Docker
  de Streamlit, qui n'a pas les données DVC. Pandera n'est pas nécessaire.
- `Comparables` : les secteurs les plus proches d'un bien, par l'emplacement et le profil
  (revenu, taille, âge, occupation). C'est la méthode des « comparables » des agents
  immobiliers, montrée à côté de l'estimation du modèle.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from immoprix.config import FEATURES, TARGET, TRAIN_PATH
from immoprix.features import CITIES, haversine_km

USD_PER_UNIT = 100_000
REGION_RADIUS_KM = 60  # au-delà de cette distance de toute grande ville : « reste de l'État »
REGION_NAMES = {
    "SanFrancisco": "Baie de San Francisco",
    "LosAngeles": "Agglomération de Los Angeles",
    "SanDiego": "San Diego",
    "Sacramento": "Sacramento",
}
OTHER_REGION = "Reste de l'État"


def region_of(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Grande ville la plus proche (à moins de `REGION_RADIUS_KM`), sinon « reste de l'État »."""
    dists = np.column_stack(
        [haversine_km(lat, lon, c_lat, c_lon) for c_lat, c_lon in CITIES.values()]
    )
    nearest = np.array([REGION_NAMES[c] for c in CITIES])[dists.argmin(axis=1)]
    return np.where(dists.min(axis=1) <= REGION_RADIUS_KM, nearest, OTHER_REGION)


def load_market(path: Path = TRAIN_PATH) -> pd.DataFrame:
    """Secteurs d'entraînement avec leur prix réel (en 100 K$ et en $) et leur région."""
    if path.exists():
        df = pd.read_csv(path)
    else:
        from immoprix.data import clean, fetch_raw, split

        X_train, _, y_train, _ = split(clean(fetch_raw()))
        df = X_train.assign(**{TARGET: y_train})
    df = df[FEATURES + [TARGET]].reset_index(drop=True)
    return df.assign(
        price_usd=(df[TARGET] * USD_PER_UNIT).round(-2),
        region=region_of(df["Latitude"].to_numpy(), df["Longitude"].to_numpy()),
    )


class Comparables:
    """Plus proches voisins dans un espace standardisé, où l'emplacement pèse davantage."""

    PROFILE = ["MedInc", "HouseAge", "AveRooms", "AveOccup"]
    LOCATION = ["Latitude", "Longitude"]

    def __init__(self, market: pd.DataFrame, location_weight: float = 3.0):
        self.market = market
        self.scaler = StandardScaler().fit(market[self.PROFILE + self.LOCATION])
        self.weights = np.array([1.0] * len(self.PROFILE) + [location_weight] * len(self.LOCATION))
        self.nn = NearestNeighbors().fit(self._embed(market))

    def _embed(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(df[self.PROFILE + self.LOCATION]) * self.weights

    def find(self, features: dict[str, float], k: int = 10) -> pd.DataFrame:
        """Les `k` secteurs comparables, du plus proche au plus éloigné, avec la distance en km."""
        query = pd.DataFrame([features])
        _, idx = self.nn.kneighbors(self._embed(query), n_neighbors=k)
        found = self.market.iloc[idx[0]].copy()
        found["distance_km"] = haversine_km(
            features["Latitude"], features["Longitude"], found["Latitude"], found["Longitude"]
        ).round(1)
        return found
