"""Chargement, nettoyage et découpage du jeu de données California Housing.

Choix de préparation (justifiés dans notebooks/01_eda.ipynb) :
- la cible est plafonnée à 5.00001 (500 K$) : ces lignes sont censurées, on les retire ;
- les features AveRooms, AveBedrms, AveOccup et Population ont des valeurs extrêmes :
  elles sont écrêtées aux quantiles 1 % / 99 % appris sur le jeu d'entraînement
  (transformer `QuantileClipper`, intégré au pipeline du modèle) ;
- la standardisation (StandardScaler) est faite dans le pipeline, pas ici, pour que
  l'API reçoive les features brutes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from immoprix.config import (
    CLUSTER_GAMMA,
    FEATURES,
    N_GEO_CLUSTERS,
    RANDOM_STATE,
    TARGET,
    TARGET_CAP,
    TEST_SIZE,
)
from immoprix.features import feature_engineering_steps

CLIPPED_FEATURES = ["AveRooms", "AveBedrms", "AveOccup", "Population"]


def fetch_raw() -> pd.DataFrame:
    """Télécharge le jeu de données depuis scikit-learn (8 features + cible MedHouseVal)."""
    df = fetch_california_housing(as_frame=True).frame
    return df[FEATURES + [TARGET]]


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Charge le jeu brut (CSV produit par `dvc repro`, sinon scikit-learn) et le valide.

    Lève `pandera.errors.SchemaErrors` si les données ne respectent pas le schéma.
    """
    # Import local : le modèle sérialisé référence ce module, et l'API doit pouvoir le
    # charger sans pandera (dépendance d'entraînement seulement).
    from immoprix.schemas import validate_raw

    df = pd.read_csv(path) if path is not None else fetch_raw()
    return validate_raw(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les doublons, les valeurs manquantes et les lignes à cible plafonnée."""
    df = df.drop_duplicates().dropna()
    df = df[df[TARGET] < TARGET_CAP]
    return df.reset_index(drop=True)


def split(
    df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Découpe en X_train, X_test, y_train, y_test."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, random_state=random_state
    )


def load_train_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Raccourci : chargement + nettoyage + découpage."""
    return split(clean(load_data()))


def load_split(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Lit un jeu produit par l'étape `prepare` (data/processed/*.csv) : renvoie X, y."""
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Écrête certaines colonnes entre deux quantiles appris au `fit`."""

    def __init__(self, columns=None, lower: float = 0.01, upper: float = 0.99):
        self.columns = columns
        self.lower = lower
        self.upper = upper

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns if self.columns is not None else list(X.columns)
        self.lower_bounds_ = X[cols].quantile(self.lower)
        self.upper_bounds_ = X[cols].quantile(self.upper)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        cols = list(self.lower_bounds_.index)
        X[cols] = X[cols].clip(self.lower_bounds_, self.upper_bounds_, axis=1)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocessor(scale: bool = True, feature_engineering: bool = False) -> Pipeline:
    """Pré-traitement : écrêtage des extrêmes, features construites si `feature_engineering`
    (voir `immoprix.features`), puis standardisation si `scale`."""
    steps = [("clip", QuantileClipper(columns=CLIPPED_FEATURES))]
    if feature_engineering:
        steps += feature_engineering_steps(N_GEO_CLUSTERS, CLUSTER_GAMMA, RANDOM_STATE)
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps).set_output(transform="pandas")
