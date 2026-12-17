"""Aligne le Model Registry sur la production : la version servie devient `champion`.

    python -m immoprix.promote                      # lit /health de l'API de production
    python -m immoprix.promote --version 3 --commit abc1234

Lancé par le déploiement continu (cd.yml) après le test de fumée, si le serveur MLflow est
joignable depuis GitHub (secret MLFLOW_TRACKING_URI) ; sinon, à la main (`make promote`)
avec le serveur MLflow local. La version reçoit des tags de traçabilité : commit déployé,
date et URL du déploiement.

Un modèle réentraîné par le workflow retrain.yml a été tracé dans le MLflow éphémère du
runner : il n'existe pas encore dans ce Registry. Il y est alors enregistré depuis models/
(modèle exporté, versionné par git) avant de recevoir l'alias.
"""

import argparse
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from immoprix.config import (
    CHAMPION_ALIAS,
    METADATA_PATH,
    MODEL_PATH,
    PRODUCTION_API_URL,
    REGISTERED_MODEL_NAME,
)
from immoprix.tracking import PACKAGE_DIR, setup_mlflow


def served_model(url: str, http: httpx.Client | None = None) -> dict[str, Any]:
    """Version du modèle et commit servis par l'API déployée (route publique /health)."""
    http = http or httpx.Client(timeout=120)  # l'offre gratuite de Render met ~1 min à se réveiller
    resp = http.get(f"{url.rstrip('/')}/health")
    resp.raise_for_status()
    body = resp.json()
    return {"version": int(body["model_version"]), "commit": body.get("commit")}


def register_exported() -> str:
    """Enregistre le modèle de models/ (réentraîné hors de ce Registry). Renvoie sa version."""
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    retrain = meta.get("retrain", {})
    tags = {"stage": "import", "model_family": meta.get("model_family", "")}
    with mlflow.start_run(run_name=f"import-v{meta['model_version']}", tags=tags):
        mlflow.log_params({"source_run_id": meta.get("run_id"), "retrain_id": retrain.get("id")})
        mlflow.log_metrics(meta.get("metrics", {}))
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            code_paths=[str(PACKAGE_DIR)],
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
    version_tags = {
        "model_family": str(meta.get("model_family")),
        "feature_set": str(meta.get("feature_set")),
        "source": "retrain.yml" if retrain else "models/",
        **{k: f"{v:.4f}" for k, v in meta.get("metrics", {}).items()},
    }
    mv = mlflow.register_model(info.model_uri, REGISTERED_MODEL_NAME, tags=version_tags)
    if int(mv.version) != int(meta["model_version"]):
        print(
            f"Attention : enregistré comme v{mv.version}, l'API annonce "
            f"v{meta['model_version']} (Registry local désynchronisé)"
        )
    return mv.version


def promote(version: int, commit: str | None = None, url: str | None = None) -> dict[str, Any]:
    """Donne l'alias `champion` à `version` et la marque comme déployée. Si cette version
    manque au Registry mais que models/ la contient (réentraînement), elle y est enregistrée."""
    client = MlflowClient()
    try:
        mv = client.get_model_version(REGISTERED_MODEL_NAME, str(version))
    except MlflowException:
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if int(meta["model_version"]) != version:
            raise
        mv = client.get_model_version(REGISTERED_MODEL_NAME, register_exported())
    try:
        previous = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
        previous_version = int(previous.version)
    except MlflowException:  # pas encore de champion
        previous_version = None

    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, mv.version)
    tags = {"deployed_at": datetime.now(UTC).isoformat(timespec="seconds")}
    tags |= {"deployed_commit": commit} if commit else {}
    tags |= {"deployed_url": url} if url else {}
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_MODEL_NAME, mv.version, key, value)
    return {
        "version": int(mv.version),
        "previous_champion": previous_version,
        "changed": previous_version != int(mv.version),
        **tags,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=PRODUCTION_API_URL, help="API de production")
    parser.add_argument("--version", type=int, help="version déployée (sinon lue dans /health)")
    parser.add_argument("--commit", help="commit déployé (sinon lu dans /health)")
    args = parser.parse_args(argv)

    setup_mlflow()
    if args.version is None:
        served = served_model(args.url)
        args.version, args.commit = served["version"], args.commit or served["commit"]
    out = promote(args.version, args.commit, args.url)
    before = f"v{out['previous_champion']}" if out["previous_champion"] else "aucun"
    state = "nouveau champion" if out["changed"] else "déjà champion"
    print(f"{REGISTERED_MODEL_NAME} v{out['version']} -> @{CHAMPION_ALIAS}", end=" ")
    print(f"({state} ; avant : {before})")


if __name__ == "__main__":
    main()
