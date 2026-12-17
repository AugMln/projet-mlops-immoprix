"""Schémas Pandera : contrat de qualité des données.

- `FEATURES_SCHEMA` : les 8 features d'entrée (types, plages plausibles, pas de NA).
  Réutilisé pour valider les données de production (Mission 6).
- `RAW_SCHEMA` : features + cible, pour le jeu de données brut.

Toute donnée qui ne respecte pas le contrat fait échouer le pipeline (`validate_raw`).
"""

import pandas as pd
import pandera.pandas as pa

from immoprix.config import FEATURE_BOUNDS, FEATURES, TARGET, TARGET_CAP


def _feature_column(name: str) -> pa.Column:
    low, high = FEATURE_BOUNDS[name]
    return pa.Column(float, pa.Check.in_range(low, high), nullable=False, title=name)


_bedrooms_check = pa.Check(
    lambda df: df["AveBedrms"] <= df["AveRooms"],
    error="AveBedrms doit être inférieur ou égal à AveRooms",
    name="bedrooms_le_rooms",
)

FEATURES_SCHEMA = pa.DataFrameSchema(
    {name: _feature_column(name) for name in FEATURES},
    checks=[_bedrooms_check],
    strict=True,
    ordered=True,
    name="features",
)

RAW_SCHEMA = FEATURES_SCHEMA.add_columns(
    {
        TARGET: pa.Column(
            float,
            pa.Check.in_range(0.0, TARGET_CAP, include_min=False),
            nullable=False,
            title=TARGET,
        )
    }
)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Valide le jeu brut ; lève `pandera.errors.SchemaErrors` listant toutes les erreurs."""
    return RAW_SCHEMA.validate(df, lazy=True)


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Valide un lot de features (ex. données de production)."""
    return FEATURES_SCHEMA.validate(df, lazy=True)
