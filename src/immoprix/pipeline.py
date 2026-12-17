"""Étapes du pipeline de données, appelées par DVC (voir dvc.yaml).

python -m immoprix.pipeline get-data   # scikit-learn -> data/raw/california_housing.csv
python -m immoprix.pipeline validate   # schéma Pandera -> reports/data_validation.json
python -m immoprix.pipeline prepare    # nettoyage + split -> data/processed/{train,test}.csv
"""

import argparse
import json
import sys

import pandas as pd
from pandera.errors import SchemaErrors

from immoprix.config import (
    FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
    TEST_PATH,
    TEST_SIZE,
    TRAIN_PATH,
    VALIDATION_REPORT_PATH,
)
from immoprix.console import utf8_console
from immoprix.data import clean, fetch_raw, split
from immoprix.schemas import validate_raw


def get_data() -> None:
    df = fetch_raw()
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"{len(df)} lignes écrites dans {RAW_DATA_PATH}")


def validate() -> int:
    """Valide le jeu brut et écrit un rapport JSON. Renvoie le code de sortie (1 si invalide)."""
    df = pd.read_csv(RAW_DATA_PATH)
    report = {"n_rows": len(df), "n_columns": df.shape[1]}
    try:
        validate_raw(df)
    except SchemaErrors as exc:
        cases = exc.failure_cases
        report |= {
            "valid": False,
            "n_failures": len(cases),
            "failures": cases.head(50).astype(str).to_dict(orient="records"),
        }
        print(f"Données invalides : {len(cases)} erreur(s)\n{cases.head(20)}", file=sys.stderr)
    else:
        report |= {"valid": True, "n_failures": 0}
        print(f"Données valides ({len(df)} lignes)")

    VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["valid"] else 1


def prepare() -> None:
    df = clean(validate_raw(pd.read_csv(RAW_DATA_PATH)))
    X_train, X_test, y_train, y_test = split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    for X, y, path in [(X_train, y_train, TRAIN_PATH), (X_test, y_test, TEST_PATH)]:
        X[FEATURES].assign(**{TARGET: y}).to_csv(path, index=False)
        print(f"{len(X)} lignes écrites dans {path}")


def main(argv: list[str] | None = None) -> int:
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["get-data", "validate", "prepare"])
    stage = parser.parse_args(argv).stage
    if stage == "get-data":
        get_data()
    elif stage == "validate":
        return validate()
    else:
        prepare()
    return 0


if __name__ == "__main__":
    sys.exit(main())
