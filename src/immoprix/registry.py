"""Enregistrement du meilleur modèle dans le Model Registry MLflow.

    python -m immoprix.registry

Lit reports/tuning.json et enregistre le meilleur candidat sous `california-housing`
(une nouvelle version, sauf s'il y est déjà). La version reçoit :
- des tags : famille, jeu de features, métriques de test, empreinte DVC des données ;
- un alias : `champion` si elle bat le champion actuel sur le RMSE de test (même jeu de
  test pour tous), sinon `challenger`. L'API sert toujours le `champion`.

La décision est écrite dans reports/registry.json.
"""

import json
from typing import Any

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from immoprix.config import (
    CHAMPION_ALIAS,
    REGISTERED_MODEL_NAME,
    REGISTRY_REPORT_PATH,
    ROOT_DIR,
    TUNING_REPORT_PATH,
)
from immoprix.tracking import setup_mlflow

CHALLENGER_ALIAS = "challenger"
DECISION_METRIC = "test_rmse"
TAGGED_METRICS = [
    "test_rmse",
    "test_mae",
    "test_r2",
    "cv_rmse",
    "test_interval_coverage",
    "test_interval_mean_width",
    "conformal_quantile",
]


def data_fingerprint() -> dict[str, str]:
    """Empreintes md5 (dvc.lock) des jeux train / test utilisés : traçabilité des données."""
    lock_path = ROOT_DIR / "dvc.lock"
    if not lock_path.exists():
        return {}
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    outs = lock.get("stages", {}).get("prepare", {}).get("outs", [])
    return {f"data_md5_{o['path'].split('/')[-1].removesuffix('.csv')}": o["md5"] for o in outs}


def _find_version(client: MlflowClient, model_uri: str) -> ModelVersion | None:
    for mv in client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'"):
        if mv.source == model_uri:
            return mv
    return None


def _champion(client: MlflowClient) -> ModelVersion | None:
    try:
        return client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    except mlflow.exceptions.MlflowException:
        return None


def register_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Enregistre un candidat (entrée de reports/tuning.json) et lui attribue un alias."""
    client = MlflowClient()
    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(
            REGISTERED_MODEL_NAME,
            description="Prix médian des maisons d'un secteur de Californie (100 K$), "
            "avec fourchette de prédiction à 90 %.",
        )

    mv = _find_version(client, candidate["model_uri"])
    newly_registered = mv is None
    if newly_registered:
        tags = {
            "model_family": candidate["model_family"],
            "feature_set": candidate["feature_set"],
            **{m: f"{candidate[m]:.4f}" for m in TAGGED_METRICS if m in candidate},
            **data_fingerprint(),
        }
        mv = mlflow.register_model(candidate["model_uri"], REGISTERED_MODEL_NAME, tags=tags)
        client.update_model_version(
            REGISTERED_MODEL_NAME,
            mv.version,
            description=f"{candidate['model_family']} optimisé par Optuna "
            f"({candidate['feature_set']}) — RMSE test {candidate['test_rmse']:.4f}",
        )

    champion = _champion(client)
    score = candidate[DECISION_METRIC]
    if champion is None or champion.version == mv.version:
        alias, reason = CHAMPION_ALIAS, "premier champion" if champion is None else "déjà champion"
    else:
        champion_score = float(champion.tags[DECISION_METRIC])
        if score < champion_score:
            alias = CHAMPION_ALIAS
            reason = f"{DECISION_METRIC} {score:.4f} < champion v{champion.version} "
            reason += f"({champion_score:.4f})"
        else:
            alias = CHALLENGER_ALIAS
            reason = f"{DECISION_METRIC} {score:.4f} >= champion v{champion.version} "
            reason += f"({champion_score:.4f})"
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, alias, mv.version)

    return {
        "model_name": REGISTERED_MODEL_NAME,
        "version": int(mv.version),
        "alias": alias,
        "reason": reason,
        "newly_registered": newly_registered,
        "model_family": candidate["model_family"],
        DECISION_METRIC: score,
    }


def main() -> None:
    setup_mlflow()
    best = json.loads(TUNING_REPORT_PATH.read_text(encoding="utf-8"))["best"]
    decision = register_candidate(best)
    REGISTRY_REPORT_PATH.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(
        f"{decision['model_name']} v{decision['version']} -> @{decision['alias']} "
        f"({decision['reason']})"
    )


if __name__ == "__main__":
    main()
