"""Modèles de référence : chaque famille, avec et sans feature engineering.

    python -m immoprix.train

Un run MLflow parent « baselines » regroupe un run enfant par combinaison. Le classement
(RMSE en validation croisée) est écrit dans reports/baselines.json, lu par `immoprix.tuning`.
"""

import json
from typing import Any

import mlflow

from immoprix.config import BASELINES_REPORT_PATH, TEST_PATH, TRAIN_PARAMS, TRAIN_PATH
from immoprix.data import load_split
from immoprix.models import MODEL_FAMILIES
from immoprix.tracking import evaluate_and_log, setup_mlflow

FEATURE_SETS = {"raw": False, "engineered": True}


def run_baselines(families: list[str] | None = None, cv_folds: int | None = None) -> list[dict]:
    """Entraîne et trace chaque (famille, jeu de features). Renvoie les résultats triés."""
    families = families or list(MODEL_FAMILIES)
    cv_folds = cv_folds or TRAIN_PARAMS["cv_folds"]
    X_train, y_train = load_split(TRAIN_PATH)
    X_test, y_test = load_split(TEST_PATH)

    results: list[dict[str, Any]] = []
    with mlflow.start_run(run_name="baselines", tags={"stage": "baseline"}):
        for name in families:
            for feature_set, fe in FEATURE_SETS.items():
                tags = {"stage": "baseline", "model_family": name, "feature_set": feature_set}
                with mlflow.start_run(run_name=f"{name}-{feature_set}", nested=True, tags=tags):
                    pipeline = MODEL_FAMILIES[name].build(feature_engineering=fe)
                    out = evaluate_and_log(pipeline, X_train, y_train, X_test, y_test, cv_folds)
                m = out["metrics"]
                print(
                    f"{name:14s} {feature_set:10s} CV RMSE={m['cv_rmse']:.4f} R²={m['cv_r2']:.4f}"
                )
                results.append({"model_family": name, "feature_set": feature_set, **m})

    return sorted(results, key=lambda r: r["cv_rmse"])


def main() -> None:
    setup_mlflow()
    results = run_baselines()
    BASELINES_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {"best": results[0], "results": results}
    BASELINES_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best = results[0]
    print(f"\nMeilleur : {best['model_family']} ({best['feature_set']}) RMSE={best['cv_rmse']:.4f}")


if __name__ == "__main__":
    main()
