"""Réentraînement déclenché par le drift : challenger contre champion, décision traçable.

    python -m immoprix.monitoring.retrain                 # production, 7 derniers jours
    python -m immoprix.monitoring.retrain --force         # réentraîne même sans alerte
    python -m immoprix.monitoring.retrain --request-prefix sim-hausse_revenus-

Étapes (paramètres : section `retrain` de params.yaml) :
1. analyse du drift sur le trafic récent (`drift.analyze`) ; sans alerte -> arrêt ;
2. les biens récents dont le vrai prix est connu sont coupés en deux : de quoi entraîner
   (70 %) et un holdout (30 %) pour juger. Un même secteur ne peut pas être des deux côtés ;
3. challenger = même famille que le champion, entraîné sur train + données récentes, avec
   Optuna (budget réduit, 1er essai = réglages du champion) et sa fourchette conforme ;
   tout est tracé dans MLflow (`MLFLOW_TRACKING_URI` : en CI, une base SQLite du runner) ;
4. décision : le challenger doit faire mieux sur le holdout (gain minimal, confirmé par un
   bootstrap apparié), sans se dégrader sur la référence fixe (moitié « référence » du jeu
   de test, voir `datasets.py`), avec une fourchette qui couvre encore les vrais prix ;
5. s'il est retenu : exporté dans models/ (version du champion + 1). models/ contient
   toujours le modèle servi une fois la branche fusionnée : il y porte donc l'alias
   `champion`, et son origine est notée dans le bloc `retrain` des métadonnées. Le workflow
   retrain.yml ouvre alors une Pull Request : la validation reste humaine, et le merge
   déclenche le déploiement (CI puis CD).

Sorties dans reports/retrain/<id>/ : decision.json, comparison.md (corps de la PR) et
l'analyse de drift (drift/).
"""

import argparse
import json
import os
import uuid
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from immoprix.config import (
    CHAMPION_ALIAS,
    FEATURES,
    INTERVAL_ALPHA,
    METADATA_PATH,
    MODEL_PATH,
    MONITORING_PARAMS,
    RANDOM_STATE,
    RETRAIN_DIR,
    RETRAIN_PARAMS,
    TARGET,
)
from immoprix.console import utf8_console
from immoprix.export_model import build_metadata, write_model
from immoprix.intervals import ConformalRegressor
from immoprix.models import MODEL_FAMILIES
from immoprix.monitoring.datasets import reference_set, train_set
from immoprix.monitoring.drift import ACTUAL, analyze, load_current, reference_frame
from immoprix.tracking import cross_val_metrics, evaluate_and_log, setup_mlflow
from immoprix.train import FEATURE_SETS
from immoprix.ui.client import ApiClient
from immoprix.ui.settings import UISettings


def split_recent(
    labeled: pd.DataFrame, holdout_size: float, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Données récentes -> (entraînement, holdout). Les secteurs identiques (même trafic
    rejoué, tirage avec remise) restent du même côté : pas de fuite vers le holdout."""
    groups = pd.util.hash_pandas_object(labeled[FEATURES], index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
    fit_idx, hold_idx = next(splitter.split(labeled, groups=groups))
    return labeled.iloc[fit_idx], labeled.iloc[hold_idx]


def evaluate(model: ConformalRegressor, X: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    pred, lower, upper = model.predict_interval(X)
    return {
        "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        "mae": float(np.mean(np.abs(pred - y))),
        "interval_coverage": float(np.mean((y >= lower) & (y <= upper))),
        "_pred": pred,
    }


def paired_bootstrap(
    y: np.ndarray, pred_champion: np.ndarray, pred_challenger: np.ndarray, n: int, seed: int = 0
) -> float:
    """Part des rééchantillonnages (mêmes biens pour les deux modèles) où le challenger a un
    RMSE plus bas : la confiance dans son avantage, malgré un holdout de quelques centaines."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    err_champion = np.sqrt(np.mean((pred_champion[idx] - y[idx]) ** 2, axis=1))
    err_challenger = np.sqrt(np.mean((pred_challenger[idx] - y[idx]) ** 2, axis=1))
    return float(np.mean(err_challenger < err_champion))


def train_challenger(
    family: str,
    feature_set: str,
    champion: ConformalRegressor,
    X: pd.DataFrame,
    y: pd.Series,
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    params: dict[str, Any],
    run_name: str,
) -> tuple[ConformalRegressor, dict[str, Any]]:
    """Optuna (1er essai : réglages du champion) puis modèle final avec fourchette conforme,
    tracés dans un run MLflow parent."""
    spec = MODEL_FAMILIES[family]
    fe = FEATURE_SETS[feature_set]
    tags = {"stage": "retrain", "model_family": family, "feature_set": feature_set}
    space_keys = spec.search_space(optuna.create_study().ask()).keys()
    champion_params = champion.estimator_.named_steps["model"].get_params()

    with mlflow.start_run(run_name=run_name, tags=tags) as parent:

        def objective(trial: optuna.Trial) -> float:
            trial_params = spec.search_space(trial)
            with mlflow.start_run(
                run_name=f"trial-{trial.number:03d}",
                nested=True,
                tags=tags | {"stage": "retrain-trial"},
            ):
                mlflow.log_params(trial_params)
                pipeline = spec.build(fe, **trial_params)
                metrics = cross_val_metrics(pipeline, X, y, params["cv_folds"])
                mlflow.log_metrics(metrics)
            return metrics["cv_rmse"]

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
        )
        study.enqueue_trial({k: champion_params[k] for k in space_keys})
        study.optimize(objective, n_trials=params["n_trials"])
        mlflow.log_params({"n_trials": len(study.trials), "train_rows": len(X)})

        out = evaluate_and_log(
            spec.build(fe, **study.best_params),
            X,
            y,
            X_ref,
            y_ref,
            cv_folds=params["cv_folds"],
            log_model=True,
            alpha=INTERVAL_ALPHA,
        )
    model = mlflow.sklearn.load_model(out["model_uri"])
    return model, {
        "run_id": parent.info.run_id,
        "model_uri": out["model_uri"],
        "best_params": study.best_params,
        "best_trial": study.best_trial.number,  # 0 : les réglages du champion restent les meilleurs
        "metrics": out["metrics"],
    }


def _fmt_delta(new: float, old: float) -> str:
    return f"{new / old - 1:+.1%}" if old else "—"


def comparison_markdown(decision: dict[str, Any]) -> str:
    champ_v, chal_v = decision["champion_version"], decision.get("challenger_version")
    drift_msg = decision["drift"]["message"]
    data = decision.get("data", {})
    lines = [
        f"## Réentraînement {decision['id']} : "
        + (
            f"challenger v{chal_v} proposé"
            if decision["accepted"]
            else "challenger non retenu"
            if "comparison" in decision
            else "pas de réentraînement"
        ),
        "",
        f"**Déclencheur :** {drift_msg}",
        "",
    ]
    if data:
        lines += [
            f"**Données :** {data['recent_rows']} estimations récentes, dont "
            f"{data['labeled_rows']} avec leur vrai prix → {data['fit_rows']} ajoutées au train "
            f"({data['train_rows']} secteurs), {data['holdout_rows']} gardées en holdout. "
            f"Référence fixe : {data['reference_rows']} secteurs du jeu de test.",
            "",
        ]
    comparison = decision.get("comparison")
    if comparison:
        lines += [
            f"| | Champion v{champ_v} | Challenger | Écart |",
            "|---|---|---|---|",
        ]
        for where, label in [("holdout", "Données récentes"), ("reference", "Référence fixe")]:
            for metric, name in [("rmse", "RMSE"), ("mae", "MAE")]:
                old = comparison[where]["champion"][metric]
                new = comparison[where]["challenger"][metric]
                delta = _fmt_delta(new, old)
                lines.append(f"| {label} — {name} | {old:.4f} | {new:.4f} | {delta} |")
            old = comparison[where]["champion"]["interval_coverage"]
            new = comparison[where]["challenger"]["interval_coverage"]
            lines.append(f"| {label} — couverture 90 % | {old:.1%} | {new:.1%} | |")
        lines += ["", "**Critères :**", ""]
        for check in decision["checks"]:
            lines.append(f"- {'✅' if check['ok'] else '❌'} {check['label']}")
        training = decision["training"]
        lines += [
            "",
            f"**Entraînement :** {training['family']} ({training['feature_set']}), "
            f"{training['n_trials']} essais Optuna, meilleur essai n° {training['best_trial']}"
            + (" (réglages du champion)" if training["best_trial"] == 0 else "")
            + f". Run MLflow `{training['run_id']}`.",
            "",
        ]
    if decision["accepted"]:
        lines += [
            "**Merger cette PR** déploie le challenger : CI, puis CD (Render, test de fumée).",
            "Ensuite, `make promote` l'enregistre comme `champion` dans le Registry local.",
            "",
        ]
    lines.append(f"_Décision : {decision['reason']}_")
    return "\n".join(lines) + "\n"


def retrain(
    current: pd.DataFrame,
    out_dir: Path,
    force: bool = False,
    params: dict[str, Any] = RETRAIN_PARAMS,
    monitoring: dict[str, Any] = MONITORING_PARAMS,
) -> dict[str, Any]:
    """Décision complète à partir du trafic récent (lignes de /admin/monitoring)."""
    champion: ConformalRegressor = joblib.load(MODEL_PATH)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    decision: dict[str, Any] = {
        "id": out_dir.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "champion_version": int(meta["model_version"]),
        "accepted": False,
        "params": dict(params),
    }
    drift = analyze(current, reference_frame(), monitoring, out_dir=out_dir / "drift")
    decision["drift"] = {k: drift[k] for k in ("status", "message", "rows", "labeled_rows")}

    labeled = current[current[ACTUAL].notna()]
    if not drift["drift_detected"] and not force:
        decision["reason"] = "pas d'alerte de drift : le champion reste en place"
    elif len(labeled) < params["min_new_rows"]:
        decision["reason"] = (
            f"{len(labeled)} vrais prix récents : moins de {params['min_new_rows']}, "
            "trop peu pour réentraîner"
        )
    else:
        decision |= _challenge(champion, meta, labeled, current, out_dir, params)

    out_dir.mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in decision.items() if not k.startswith("_")}
    (out_dir / "decision.json").write_text(
        json.dumps(public, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "comparison.md").write_text(comparison_markdown(decision), encoding="utf-8")
    return decision


def _challenge(
    champion: ConformalRegressor,
    meta: dict[str, Any],
    labeled: pd.DataFrame,
    current: pd.DataFrame,
    out_dir: Path,
    params: dict[str, Any],
) -> dict[str, Any]:
    fit_new, holdout = split_recent(labeled, params["holdout_size"])
    train, ref = train_set(), reference_set()
    recent = fit_new[FEATURES].assign(**{TARGET: fit_new[ACTUAL].to_numpy()})
    data = pd.concat([train, recent], ignore_index=True)
    family = meta.get("model_family", "lightgbm")
    feature_set = meta.get("feature_set", "engineered")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        challenger, training = train_challenger(
            family,
            feature_set,
            champion,
            data[FEATURES],
            data[TARGET],
            ref[FEATURES],
            ref[TARGET],
            params,
            run_name=f"retrain-{out_dir.name}",
        )

    y_hold, y_ref = holdout[ACTUAL].to_numpy(), ref[TARGET].to_numpy()
    scores = {
        "holdout": {
            "champion": evaluate(champion, holdout[FEATURES], y_hold),
            "challenger": evaluate(challenger, holdout[FEATURES], y_hold),
        },
        "reference": {
            "champion": evaluate(champion, ref[FEATURES], y_ref),
            "challenger": evaluate(challenger, ref[FEATURES], y_ref),
        },
    }
    hold, refs = scores["holdout"], scores["reference"]
    gain = 1 - hold["challenger"]["rmse"] / hold["champion"]["rmse"]
    confidence = paired_bootstrap(
        y_hold, hold["champion"]["_pred"], hold["challenger"]["_pred"], params["bootstrap"]
    )
    degradation = refs["challenger"]["rmse"] / refs["champion"]["rmse"] - 1
    coverage = hold["challenger"]["interval_coverage"]
    checks = [
        {
            "label": f"gain de RMSE sur les données récentes : {gain:+.1%} "
            f"(exigé : au moins {params['min_improvement']:.0%})",
            "ok": gain >= params["min_improvement"],
        },
        {
            "label": f"le challenger gagne dans {confidence:.0%} des rééchantillonnages bootstrap "
            f"(exigé : {params['min_confidence']:.0%})",
            "ok": confidence >= params["min_confidence"],
        },
        {
            "label": f"RMSE sur la référence fixe : {degradation:+.1%} "
            f"(tolérance : +{params['max_reference_degradation']:.0%})",
            "ok": degradation <= params["max_reference_degradation"],
        },
        {
            "label": f"couverture de la fourchette sur les données récentes : {coverage:.0%} "
            f"(exigé : {params['min_coverage']:.0%})",
            "ok": coverage >= params["min_coverage"],
        },
    ]
    accepted = all(c["ok"] for c in checks)
    version = int(meta["model_version"]) + 1
    result: dict[str, Any] = {
        "accepted": accepted,
        "reason": "challenger meilleur sur tous les critères"
        if accepted
        else "critère(s) non rempli(s) : le champion reste en place",
        "checks": checks,
        "gain": gain,
        "confidence": confidence,
        "reference_degradation": degradation,
        "comparison": {
            where: {who: {k: v for k, v in s.items() if k != "_pred"} for who, s in side.items()}
            for where, side in scores.items()
        },
        "data": {
            "recent_rows": len(current),
            "labeled_rows": len(labeled),
            "fit_rows": len(fit_new),
            "holdout_rows": len(holdout),
            "train_rows": len(train),
            "reference_rows": len(ref),
        },
        "training": {
            "family": family,
            "feature_set": feature_set,
            "n_trials": params["n_trials"],
            **{k: training[k] for k in ("run_id", "best_params", "best_trial")},
        },
    }
    if accepted:
        result["challenger_version"] = version
        metadata = build_metadata(
            challenger,
            version=version,
            alias=CHAMPION_ALIAS,  # servi dès que la PR est fusionnée
            run_id=training["run_id"],
            family=family,
            feature_set=feature_set,
            metrics=training["metrics"],  # test_* : mesurées sur la référence fixe
            extra={
                "retrain": {
                    "id": out_dir.name,
                    "replaces_version": int(meta["model_version"]),
                    "holdout": result["comparison"]["holdout"]["challenger"],
                    "gain": round(gain, 4),
                    "confidence": confidence,
                    "train_rows": len(data),
                }
            },
        )
        write_model(challenger, metadata)
    return result


def _github_output(values: dict[str, Any]) -> None:
    """Sorties lues par les étapes suivantes du workflow (fichier GITHUB_OUTPUT)."""
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            for key, value in values.items():
                f.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    utf8_console()
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")  # logs lisibles
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, help="fenêtre en jours (défaut : params.yaml)")
    parser.add_argument("--request-prefix", help="trafic analysé (ex. sim-hausse_revenus-)")
    parser.add_argument("--force", action="store_true", help="réentraîner même sans alerte")
    parser.add_argument("--url", help="API lue (défaut : API_URL)")
    parser.add_argument("--trials", type=int, help="essais Optuna (défaut : params.yaml)")
    parser.add_argument("--out-dir", type=Path, help="dossier de sortie")
    args = parser.parse_args(argv)

    run_id = f"{datetime.now(UTC):%Y%m%d-%H%M}-{uuid.uuid4().hex[:4]}"
    out_dir = args.out_dir or RETRAIN_DIR / run_id
    params = RETRAIN_PARAMS | ({"n_trials": args.trials} if args.trials else {})
    settings = UISettings()
    client = ApiClient(args.url or settings.api_url, settings.api_key, settings.admin_api_key)
    since = None
    if not args.request_prefix:
        days = args.days or MONITORING_PARAMS["window_days"]
        since = datetime.now(UTC) - timedelta(days=days)

    setup_mlflow()
    current = load_current(client, since, args.request_prefix)
    print(f"{len(current)} estimations récentes lues sur {client.base_url}", flush=True)
    decision = retrain(current, out_dir, force=args.force, params=params)
    print(comparison_markdown(decision))
    _github_output(
        {
            "accepted": str(decision["accepted"]).lower(),
            "out_dir": out_dir.as_posix(),
            "id": decision["id"],
            "version": decision.get("challenger_version", ""),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
