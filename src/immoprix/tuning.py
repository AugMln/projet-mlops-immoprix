"""Optimisation des hyperparamètres (Optuna) des meilleures familles de modèles.

    python -m immoprix.tuning

Lit reports/baselines.json, retient les `top_k` meilleures familles optimisables (avec
leur meilleur jeu de features), puis pour chacune :
- un run MLflow parent « optuna-<famille> » et un run enfant par essai Optuna ;
- le meilleur jeu d'hyperparamètres réentraîné sur tout le train, évalué sur le test,
  enregistré comme modèle MLflow, avec les graphiques d'optimisation.

Résultat dans reports/tuning.json (le meilleur candidat sera enregistré au Registry en 2.e).
"""

import json
import warnings
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import optuna
from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

from immoprix.config import (
    BASELINES_REPORT_PATH,
    INTERVAL_ALPHA,
    RANDOM_STATE,
    TEST_PATH,
    TRAIN_PARAMS,
    TRAIN_PATH,
    TUNING_PARAMS,
    TUNING_REPORT_PATH,
)
from immoprix.data import load_split
from immoprix.models import MODEL_FAMILIES
from immoprix.tracking import cross_val_metrics, evaluate_and_log, setup_mlflow
from immoprix.train import FEATURE_SETS


def select_candidates(baselines: list[dict], top_k: int) -> list[dict]:
    """Meilleur jeu de features des `top_k` meilleures familles ayant un espace de recherche."""
    chosen: dict[str, dict] = {}
    for r in sorted(baselines, key=lambda r: r["cv_rmse"]):
        family = r["model_family"]
        if MODEL_FAMILIES[family].search_space is not None and family not in chosen:
            chosen[family] = r
    return list(chosen.values())[:top_k]


def _log_study_figures(study: optuna.Study) -> None:
    plots = {"optimization_history.png": plot_optimization_history}
    if len(study.trials) > 1:
        plots["param_importances.png"] = plot_param_importances
    for name, plot in plots.items():
        fig = plot(study).figure
        fig.tight_layout()
        mlflow.log_figure(fig, f"optuna/{name}")
        plt.close(fig)


def tune_family(
    family: str,
    feature_set: str,
    n_trials: int,
    cv_folds: int,
    timeout_s: float | None = None,
    final_cv_folds: int | None = None,
) -> dict[str, Any]:
    spec = MODEL_FAMILIES[family]
    fe = FEATURE_SETS[feature_set]
    X_train, y_train = load_split(TRAIN_PATH)
    X_test, y_test = load_split(TEST_PATH)
    tags = {"stage": "tuning", "model_family": family, "feature_set": feature_set}

    with mlflow.start_run(run_name=f"optuna-{family}", tags=tags) as parent:

        def objective(trial: optuna.Trial) -> float:
            params = spec.search_space(trial)
            with mlflow.start_run(
                run_name=f"trial-{trial.number:03d}", nested=True, tags=tags | {"stage": "trial"}
            ):
                mlflow.log_params(params)
                metrics = cross_val_metrics(spec.build(fe, **params), X_train, y_train, cv_folds)
                mlflow.log_metrics(metrics)
            return metrics["cv_rmse"]

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
            study_name=f"{family}-{feature_set}",
        )
        study.optimize(objective, n_trials=n_trials, timeout=timeout_s)

        mlflow.log_params({"n_trials": len(study.trials), "trial_cv_folds": cv_folds})
        mlflow.log_metric("best_trial_cv_rmse", study.best_value)
        _log_study_figures(study)

        best_pipeline = spec.build(fe, **study.best_params)
        out = evaluate_and_log(
            best_pipeline,
            X_train,
            y_train,
            X_test,
            y_test,
            cv_folds=final_cv_folds or TRAIN_PARAMS["cv_folds"],
            log_model=True,
            alpha=INTERVAL_ALPHA,
        )

    return {
        "model_family": family,
        "feature_set": feature_set,
        "run_id": parent.info.run_id,
        "model_uri": out["model_uri"],
        "best_params": study.best_params,
        **out["metrics"],
    }


def main() -> None:
    setup_mlflow()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    baselines = json.loads(BASELINES_REPORT_PATH.read_text(encoding="utf-8"))["results"]
    candidates = select_candidates(baselines, TUNING_PARAMS["top_k"])

    results = []
    for c in candidates:
        print(f"Optimisation de {c['model_family']} ({c['feature_set']}) …")
        r = tune_family(
            c["model_family"],
            c["feature_set"],
            n_trials=TUNING_PARAMS["n_trials"],
            cv_folds=TUNING_PARAMS["cv_folds"],
            timeout_s=TUNING_PARAMS["timeout_s"],
        )
        gain = c["cv_rmse"] - r["cv_rmse"]
        print(f"  CV RMSE {c['cv_rmse']:.4f} -> {r['cv_rmse']:.4f} (gain {gain:.4f})")
        print(f"  Test RMSE={r['test_rmse']:.4f}  R²={r['test_r2']:.4f}")
        print(
            f"  Fourchette ±{r['conformal_quantile']:.3f} : couverture test "
            f"{r['test_interval_coverage']:.1%}, largeur {r['test_interval_mean_width']:.3f}"
        )
        results.append(r | {"baseline_cv_rmse": c["cv_rmse"]})

    results.sort(key=lambda r: r["cv_rmse"])
    report = {"best": results[0], "candidates": results}
    TUNING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nMeilleur modèle : {results[0]['model_family']} -> {results[0]['model_uri']}")


if __name__ == "__main__":
    main()
