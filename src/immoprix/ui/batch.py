"""Estimation par lot à partir d'un fichier CSV : contrôle des colonnes et des lignes,
estimation des lignes valides, CSV enrichi (les lignes invalides gardent leur motif d'erreur).

Les lignes sont validées avec le même schéma que l'API (`HouseFeatures`) avant l'envoi :
l'agent voit immédiatement quelles lignes posent problème, et pourquoi.
"""

import io
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
from pydantic import ValidationError

from immoprix.api.schemas import HouseFeatures
from immoprix.config import FEATURES

TEMPLATE = pd.DataFrame(
    [
        [8.3252, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23],
        [3.87, 29, 5.4, 1.1, 1166, 2.9, 34.26, -118.49],
        [2.1, 35, 4.8, 1.05, 1500, 3.4, 36.73, -119.79],
    ],
    columns=FEATURES,
)

OUTPUT_COLUMNS = [
    "statut",
    "prix_estime_usd",
    "fourchette_basse_usd",
    "fourchette_haute_usd",
    "points_attention",
    "erreur",
]


@dataclass
class BatchCheck:
    data: pd.DataFrame  # fichier d'origine, colonnes inchangées
    valid_rows: list[int]  # positions des lignes valides
    errors: dict[int, str]  # position → motif
    missing_columns: list[str]


def read_csv(content: bytes) -> pd.DataFrame:
    """Lit un CSV séparé par des virgules ou des points-virgules (Excel français)."""
    text = content.decode("utf-8-sig")
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    if sep == ";":  # décimales à la française
        for col in df.columns.intersection(FEATURES):
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col].str.replace(",", "."), errors="coerce")
    return df


def _format_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"]) or "ligne"
        message = str(err["msg"]).removeprefix("Value error, ")
        if err["type"] == "greater_than_equal":
            message = f"doit être ≥ {err['ctx']['ge']}"
        elif err["type"] == "less_than_equal":
            message = f"doit être ≤ {err['ctx']['le']}"
        elif err["type"] in ("float_parsing", "float_type", "finite_number"):
            message = "valeur manquante ou non numérique"
        parts.append(f"{field} {message}" if field != "ligne" else message)
    return " ; ".join(parts)


def check(df: pd.DataFrame) -> BatchCheck:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return BatchCheck(df, [], {}, missing)
    valid, errors = [], {}
    for pos, row in enumerate(df[FEATURES].to_dict("records")):
        try:
            HouseFeatures(**{k: (None if pd.isna(v) else v) for k, v in row.items()})
            valid.append(pos)
        except ValidationError as exc:
            errors[pos] = _format_error(exc)
    return BatchCheck(df, valid, errors, [])


def enrich(
    checked: BatchCheck, predict: Callable[[list[dict[str, float]]], list[dict]]
) -> pd.DataFrame:
    """Ajoute les estimations aux lignes valides, le motif d'erreur aux autres."""
    out = checked.data.copy()
    for col in OUTPUT_COLUMNS:
        out[col] = None
    rows = checked.data[FEATURES].iloc[checked.valid_rows].astype(float).to_dict("records")
    predictions = predict(rows) if rows else []
    for pos, pred in zip(checked.valid_rows, predictions, strict=True):
        out.loc[out.index[pos], OUTPUT_COLUMNS] = [
            "estimé",
            pred["price_usd"],
            pred["interval"]["lower_usd"],
            pred["interval"]["upper_usd"],
            " | ".join(pred["warnings"]),
            "",
        ]
    for pos, message in checked.errors.items():
        out.loc[out.index[pos], ["statut", "erreur"]] = ["erreur", message]
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV UTF-8 avec BOM : s'ouvre correctement (accents) dans Excel."""
    return df.to_csv(index=False).encode("utf-8-sig")
