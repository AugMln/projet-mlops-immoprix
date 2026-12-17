"""Jeux de données du suivi en production, sans fuite entre simulation et évaluation.

Le jeu de test (jamais vu à l'entraînement) est coupé en deux moitiés disjointes et fixes :
- **référence** : distribution de référence du drift et jeu d'évaluation fixe du
  réentraînement (champion contre challenger) ;
- **trafic** : réservoir de secteurs de la simulation de production.

Sans cette séparation, le trafic simulé serait un sous-échantillon de la référence (drift
sous-estimé), et un modèle réentraîné sur ce trafic aurait vu les lignes sur lesquelles on
l'évalue (gain illusoire).
"""

from functools import cache

import pandas as pd
from sklearn.model_selection import train_test_split

from immoprix.config import FEATURES, RANDOM_STATE, TARGET, TEST_PATH, TRAIN_PATH


def _with_target(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return X.assign(**{TARGET: y})[FEATURES + [TARGET]].reset_index(drop=True)


@cache
def _splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train et test produits par `dvc repro`, sinon reconstruits (même découpage)."""
    if TRAIN_PATH.exists() and TEST_PATH.exists():
        train, test = pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)
        return train[FEATURES + [TARGET]], test[FEATURES + [TARGET]]
    from immoprix.data import clean, fetch_raw, split

    X_train, X_test, y_train, y_test = split(clean(fetch_raw()))
    return _with_target(X_train, y_train), _with_target(X_test, y_test)


def train_set() -> pd.DataFrame:
    return _splits()[0].copy()


def _halves() -> tuple[pd.DataFrame, pd.DataFrame]:
    reference, traffic = train_test_split(_splits()[1], test_size=0.5, random_state=RANDOM_STATE)
    return reference.reset_index(drop=True), traffic.reset_index(drop=True)


def reference_set() -> pd.DataFrame:
    """Moitié « référence » du jeu de test (drift et évaluation fixe)."""
    return _halves()[0]


def traffic_pool() -> pd.DataFrame:
    """Moitié « trafic » du jeu de test (simulation de production)."""
    return _halves()[1]
