"""Runs et versions de modèles pour la page Admin « Modèles ».

Source principale : le serveur MLflow, via son API REST (pas besoin du paquet mlflow, lourd,
dans l'image de l'interface). Si le serveur est injoignable, on se rabat sur les exports
versionnés dans git (`reports/mlflow/*.csv`, produits par `python -m immoprix.mlflow_report`).
"""

from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from immoprix.config import MLFLOW_EXPERIMENT, REGISTERED_MODEL_NAME, REPORTS_DIR

EXPORT_DIR = REPORTS_DIR / "mlflow"
METRICS = ["cv_rmse", "test_rmse", "test_mae", "test_r2", "test_interval_coverage"]


@dataclass
class ModelsView:
    source: str  # « MLflow (serveur) » ou « export CSV »
    runs: pd.DataFrame  # une ligne par modèle (références et optimisés), triée par RMSE de test
    versions: pd.DataFrame  # versions du Registry et leurs alias


def _from_mlflow(uri: str, timeout: float) -> ModelsView:
    api = httpx.Client(base_url=uri.rstrip("/") + "/api/2.0/mlflow", timeout=timeout)
    exp = api.get("/experiments/get-by-name", params={"experiment_name": MLFLOW_EXPERIMENT})
    exp.raise_for_status()
    exp_id = exp.json()["experiment"]["experiment_id"]
    found = api.post(
        "/runs/search",
        json={
            "experiment_ids": [exp_id],
            "filter": "attributes.status = 'FINISHED' and tags.stage != 'trial'",
            "max_results": 1000,
        },
    )
    found.raise_for_status()
    rows = []
    for run in found.json().get("runs", []):
        tags = {t["key"]: t["value"] for t in run["data"].get("tags", [])}
        metrics = {m["key"]: m["value"] for m in run["data"].get("metrics", [])}
        # Runs parents (« baselines ») exclus : seuls les modèles évalués ont un cv_rmse
        if tags.get("stage") not in ("baseline", "tuning") or "cv_rmse" not in metrics:
            continue
        rows.append(
            {
                "run": tags.get("mlflow.runName", run["info"]["run_id"][:8]),
                "étape": tags["stage"],
                "famille": tags.get("model_family"),
                "features": tags.get("feature_set"),
                **{m: metrics.get(m) for m in METRICS},
                "run_id": run["info"]["run_id"],
            }
        )

    model = api.get("/registered-models/get", params={"name": REGISTERED_MODEL_NAME})
    model.raise_for_status()
    aliases: dict[str, list[str]] = {}
    for a in model.json()["registered_model"].get("aliases", []):
        aliases.setdefault(a["version"], []).append(a["alias"])
    found_versions = api.get(
        "/model-versions/search", params={"filter": f"name='{REGISTERED_MODEL_NAME}'"}
    )
    found_versions.raise_for_status()
    versions = [
        {
            "version": int(v["version"]),
            "alias": ", ".join(sorted(aliases.get(v["version"], []))),
            "description": v.get("description", ""),
            "créée le": pd.to_datetime(int(v["creation_timestamp"]), unit="ms", utc=True),
            "run_id": v.get("run_id"),
        }
        for v in found_versions.json().get("model_versions", [])
    ]
    return ModelsView("MLflow (serveur)", _sort(pd.DataFrame(rows)), _sort_versions(versions))


def _from_export(directory: Path) -> ModelsView:
    runs = pd.read_csv(directory / "runs.csv")
    runs = pd.DataFrame(
        {
            "run": runs["run"],
            "étape": runs["stage"],
            "famille": runs["model_family"],
            "features": runs["feature_set"],
            **{m: runs.get(f"metrics.{m}") for m in METRICS},
            "run_id": runs["run_id"],
        }
    )
    reg = pd.read_csv(directory / "registry.csv").fillna({"aliases": ""})
    versions = [
        {
            "version": int(v["version"]),
            "alias": v["aliases"].replace(",", ", "),
            "description": v.get("description", ""),
            "run_id": v["run_id"],
        }
        for v in reg.to_dict("records")
    ]
    return ModelsView("export CSV (reports/mlflow)", _sort(runs), _sort_versions(versions))


def _sort(runs: pd.DataFrame) -> pd.DataFrame:
    if len(runs):  # métriques absentes : NaN (et non None) pour l'affichage et le tri
        runs[METRICS] = runs[METRICS].apply(pd.to_numeric, errors="coerce")
    return runs.sort_values("test_rmse").reset_index(drop=True) if len(runs) else runs


def _sort_versions(versions: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(versions)
    return df.sort_values("version", ascending=False).reset_index(drop=True) if len(df) else df


def load_models(
    tracking_uri: str, timeout: float = 3.0, export_dir: Path = EXPORT_DIR
) -> ModelsView:
    try:
        return _from_mlflow(tracking_uri, timeout)
    except (httpx.HTTPError, KeyError, ValueError):
        return _from_export(export_dir)
