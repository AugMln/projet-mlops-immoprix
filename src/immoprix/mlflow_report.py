"""Export des expériences MLflow en CSV, consultables sans serveur (dossier reports/mlflow/).

    python -m immoprix.mlflow_report

- runs.csv          : modèles de référence et modèles optimisés (paramètres, métriques, tags) ;
- optuna_trials.csv : tous les essais Optuna ;
- registry.csv      : versions du Model Registry et leurs alias.
"""

import mlflow
import pandas as pd
from mlflow import MlflowClient

from immoprix.config import MLFLOW_EXPERIMENT, REGISTERED_MODEL_NAME, REPORTS_DIR
from immoprix.tracking import setup_mlflow

MLFLOW_REPORT_DIR = REPORTS_DIR / "mlflow"
ID_COLUMNS = [
    "run_id",
    "tags.mlflow.runName",
    "tags.stage",
    "tags.model_family",
    "tags.feature_set",
]


def _tidy(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = sorted(c for c in runs.columns if c.startswith("metrics."))
    params = sorted(c for c in runs.columns if c.startswith("params."))
    cols = [c for c in ID_COLUMNS if c in runs.columns] + ["start_time"] + metrics + params
    out = runs[cols].dropna(axis=1, how="all")
    return out.rename(columns=lambda c: c.removeprefix("tags.").replace("mlflow.runName", "run"))


def export_runs() -> dict[str, pd.DataFrame]:
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.cv_rmse ASC"],
    )
    models = runs[runs["tags.stage"].isin(["baseline", "tuning"]) & runs["metrics.cv_rmse"].notna()]
    trials = runs[runs["tags.stage"] == "trial"]

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    # search_model_versions ne renvoie pas les alias : on les lit sur le modèle enregistré
    aliases: dict[str, list[str]] = {}
    for alias, version in client.get_registered_model(REGISTERED_MODEL_NAME).aliases.items():
        aliases.setdefault(str(version), []).append(alias)
    registry = pd.DataFrame(
        [
            {
                "version": int(v.version),
                "aliases": ",".join(sorted(aliases.get(str(v.version), []))),
                "run_id": v.run_id,
                "description": v.description,
                **v.tags,
            }
            for v in versions
        ]
    )
    return {"runs": _tidy(models), "optuna_trials": _tidy(trials), "registry": registry}


def main() -> None:
    setup_mlflow()
    MLFLOW_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in export_runs().items():
        path = MLFLOW_REPORT_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"{len(df):4d} lignes -> {path}")


if __name__ == "__main__":
    main()
