"""Export du modèle `champion` du Registry vers models/, pour l'API.

    python -m immoprix.export_model

L'API (et son image Docker) n'a pas besoin de serveur MLflow : elle charge
models/model.joblib, et lit models/metadata.json (version, métriques, fourchettes).
"""

import json
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from immoprix.config import (
    CHAMPION_ALIAS,
    FEATURE_BOUNDS,
    FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    REGISTERED_MODEL_NAME,
)
from immoprix.intervals import ConformalRegressor
from immoprix.tracking import setup_mlflow

# Bibliothèques nécessaires pour charger le modèle (à garder alignées avec l'image Docker)
RUNTIME_PACKAGES = ["scikit-learn", "lightgbm", "numpy", "pandas"]


def export_champion(alias: str = CHAMPION_ALIAS) -> dict[str, Any]:
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, alias)
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{alias}")
    if not isinstance(model, ConformalRegressor):
        raise TypeError(f"Modèle sans fourchettes ({type(model).__name__}) : export refusé")

    metrics = client.get_run(mv.run_id).data.metrics
    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": int(mv.version),
        "alias": alias,
        "run_id": mv.run_id,
        "model_family": mv.tags.get("model_family"),
        "feature_set": mv.tags.get("feature_set"),
        "features": FEATURES,
        "feature_bounds": FEATURE_BOUNDS,
        "target_unit": "100 K$",
        "interval": {
            "confidence": 1 - model.alpha,
            "quantile": model.quantile_,
            "scale_power": model.scale_power,
            "min_scale": model.min_scale,
        },
        "metrics": {k: round(v, 4) for k, v in sorted(metrics.items()) if k.startswith("test_")},
        "data": {k: v for k, v in mv.tags.items() if k.startswith("data_md5_")},
        "packages": {p: version(p) for p in RUNTIME_PACKAGES},
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def main() -> None:
    setup_mlflow()
    meta = export_champion()
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(
        f"{meta['model_name']} v{meta['model_version']} ({meta['model_family']}) exporté "
        f"dans {MODEL_PATH} ({size_mb:.1f} Mo)"
    )


if __name__ == "__main__":
    main()
