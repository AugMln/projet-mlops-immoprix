"""Suivi du drift et de la performance en production, avec Evidently.

    python -m immoprix.monitoring.drift                        # 7 derniers jours (production)
    python -m immoprix.monitoring.drift --scenario hausse_revenus   # trafic simulé
    python -m immoprix.monitoring.drift --scenario tous

Compare les estimations du journal (lues par l'API : `/admin/monitoring`) à la référence :
la moitié « référence » du jeu de test (jamais vue à l'entraînement ni par la simulation,
voir `datasets.py`), avec les prédictions du modèle servi. Le jeu de test vient du même
découpage aléatoire que le train : même distribution, et il donne un RMSE de référence
honnête (le RMSE sur le train serait trop optimiste).

Deux indicateurs, car un drift de concept ne se voit pas dans les entrées :
- **drift des données** : distance de Wasserstein normée de chaque feature (Evidently) ;
- **performance** : RMSE et couverture de la fourchette sur les biens dont le vrai prix est
  connu (`/admin/feedback`), comparés à la référence.

Sorties dans reports/drift/<nom>/ : `donnees.html` et `performance.html` (rapports
Evidently, autonomes, non versionnés car lourds) et `summary.json` (indicateurs et décision,
lus par la page Admin « Drift » et par le réentraînement).
"""

import argparse
import json
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from immoprix.config import DRIFT_DIR, FEATURES, MODEL_PATH, MONITORING_PARAMS, TARGET
from immoprix.console import utf8_console
from immoprix.monitoring.datasets import reference_set
from immoprix.monitoring.simulate import SCENARIOS
from immoprix.ui.client import ApiClient
from immoprix.ui.settings import UISettings

ACTUAL, PREDICTION = "actual", "prediction"


# Préfixe des request_id du trafic simulé (immoprix.monitoring.simulate)
SIM_PREFIX = "sim-"


def reference_frame(model_path: Path = MODEL_PATH) -> pd.DataFrame:
    """Moitié « référence » du test + prédictions du modèle : référence des deux indicateurs."""
    ref = reference_set()
    model = joblib.load(model_path)
    pred, lower, upper = model.predict_interval(ref[FEATURES])
    return ref[FEATURES].assign(
        **{ACTUAL: ref[TARGET].to_numpy(), PREDICTION: pred, "lower": lower, "upper": upper}
    )


def _performance(df: pd.DataFrame) -> dict[str, float]:
    error = df[PREDICTION] - df[ACTUAL]
    covered = (df[ACTUAL] >= df["lower"]) & (df[ACTUAL] <= df["upper"])
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),  # < 0 : le modèle sous-estime
        "interval_coverage": float(covered.mean()),
    }


def _evidently_reports(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    labeled: pd.DataFrame,
    threshold: float,
    drift_share: float,
):
    """Rapport de drift (toutes les estimations) et de performance (vrais prix connus)."""
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.presets import DataDriftPreset, RegressionPreset

    definition = DataDefinition(
        numerical_columns=FEATURES + [ACTUAL, PREDICTION],
        regression=[Regression(target=ACTUAL, prediction=PREDICTION)],
    )

    def dataset(df: pd.DataFrame):
        return Dataset.from_pandas(df[FEATURES + [ACTUAL, PREDICTION]], data_definition=definition)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avertissements internes d'Evidently (pandas, scipy)
        # drift_share : même règle d'alerte que la nôtre, pour que le rapport dise la même chose
        drift_preset = DataDriftPreset(
            columns=FEATURES, method="wasserstein", threshold=threshold, drift_share=drift_share
        )
        features_only = DataDefinition(numerical_columns=FEATURES)
        drift = Report([drift_preset]).run(
            Dataset.from_pandas(current[FEATURES], data_definition=features_only),
            Dataset.from_pandas(reference[FEATURES], data_definition=features_only),
        )
        perf = None
        if len(labeled):
            perf = Report([RegressionPreset()]).run(dataset(labeled), dataset(reference))
    return drift, perf


def _feature_scores(snapshot) -> dict[str, float]:
    """Distance de chaque feature, lue dans les résultats Evidently (métriques ValueDrift)."""
    scores = {}
    for metric in snapshot.dict()["metrics"]:
        name = metric["metric_name"]
        if name.startswith("ValueDrift(column="):
            column = name.removeprefix("ValueDrift(column=").split(",")[0]
            scores[column] = float(metric["value"])
    return scores


def analyze(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    params: dict[str, Any] = MONITORING_PARAMS,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Indicateurs et décision. `current` : lignes de /admin/monitoring (actual peut manquer)."""
    labeled = current[current[ACTUAL].notna()] if ACTUAL in current else current.iloc[:0]
    summary: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": len(current),
        "labeled_rows": len(labeled),
        "model_versions": sorted({int(v) for v in current.get("model_version", [])}),
        "params": dict(params),
    }
    if len(current) < params["min_rows"]:
        return summary | {
            "status": "insuffisant",
            "drift_detected": False,
            "data_drift": None,
            "performance": None,
            "message": f"{len(current)} estimations : moins de {params['min_rows']}, "
            "pas de conclusion.",
        }

    threshold = params["feature_drift_threshold"]
    drift_report, perf_report = _evidently_reports(
        current,
        reference,
        labeled if len(labeled) >= params["min_labeled_rows"] else labeled.iloc[:0],
        threshold,
        params["alert_drift_share"],
    )
    scores = _feature_scores(drift_report)
    drifted = sorted((f for f, s in scores.items() if s >= threshold), key=lambda f: -scores[f])
    share = len(drifted) / len(FEATURES)
    data_drift = {
        "method": "Wasserstein (normée)",
        "feature_threshold": threshold,
        "scores": {f: round(scores[f], 4) for f in FEATURES},
        "drifted_features": drifted,
        "drift_share": share,
        "alert": share >= params["alert_drift_share"] and bool(drifted),
    }

    performance = None
    if perf_report is not None:
        ref_perf, cur_perf = _performance(reference), _performance(labeled)
        increase = cur_perf["rmse"] / ref_perf["rmse"] - 1
        performance = {
            **{k: round(v, 4) for k, v in cur_perf.items()},
            "reference": {k: round(v, 4) for k, v in ref_perf.items()},
            "rmse_increase": round(increase, 4),
            "alert": increase > params["alert_rmse_increase"]
            or cur_perf["interval_coverage"] < params["alert_min_coverage"],
        }

    reasons = []
    if data_drift["alert"]:
        reasons.append(f"drift des données ({', '.join(drifted)})")
    if performance and performance["alert"]:
        reasons.append(
            f"performance dégradée (RMSE {performance['rmse']:.3f}, "
            f"{performance['rmse_increase']:+.0%} ; fourchette "
            f"{performance['interval_coverage']:.0%})"
        )
    if reasons:
        message = "Alerte : " + " et ".join(reasons) + "."
    else:
        message = "Pas de drift des données"
        message += (
            f", performance stable (RMSE {performance['rmse']:.3f}, "
            f"{performance['rmse_increase']:+.0%})."
            if performance
            else f" ; performance non évaluée ({len(labeled)} vrais prix connus)."
        )
    summary |= {
        "status": "alerte" if reasons else "ok",
        "drift_detected": bool(reasons),
        "data_drift": data_drift,
        "performance": performance,
        "message": message,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        drift_report.save_html(str(out_dir / "donnees.html"))
        if perf_report is not None:
            perf_report.save_html(str(out_dir / "performance.html"))
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summary


def load_current(
    client: ApiClient, since: datetime | None = None, request_prefix: str | None = None
) -> pd.DataFrame:
    """Estimations journalisées par l'API, avec leur vrai prix s'il est connu.

    Sans `request_prefix` (analyse de la production), le trafic simulé (`sim-…`) est exclu :
    il est analysé à part, par son préfixe, et ne doit pas déclencher l'analyse hebdomadaire.
    """
    rows = client.monitoring(
        since=since.isoformat() if since else None, request_prefix=request_prefix
    )
    columns = ["id", "created_at", "request_id", "model_version", *FEATURES]
    columns += [PREDICTION, "lower", "upper", ACTUAL]
    current = pd.DataFrame(rows, columns=columns).astype({ACTUAL: float})
    if not request_prefix:
        simulated = current["request_id"].astype(str).str.startswith(SIM_PREFIX)
        current = current.loc[~simulated].reset_index(drop=True)
    return current


def main(argv: list[str] | None = None) -> int:
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=[*SCENARIOS, "tous"], help="trafic simulé")
    parser.add_argument("--days", type=float, help="fenêtre en jours (défaut : params.yaml)")
    parser.add_argument("--url", help="API lue (défaut : API_URL)")
    parser.add_argument("--name", help="nom du rapport (défaut : scénario ou date)")
    parser.add_argument("--fail-on-alert", action="store_true", help="code de sortie 1 si alerte")
    args = parser.parse_args(argv)

    settings = UISettings()
    client = ApiClient(args.url or settings.api_url, settings.api_key, settings.admin_api_key)
    reference = reference_frame()
    if args.scenario:  # tout le trafic simulé de ce scénario, quelle que soit sa date
        names = list(SCENARIOS) if args.scenario == "tous" else [args.scenario]
        runs = [(name, None, f"{SIM_PREFIX}{name}-") for name in names]
    else:
        days = args.days or MONITORING_PARAMS["window_days"]
        since = datetime.now(UTC) - timedelta(days=days)
        runs = [(args.name or f"production-{datetime.now(UTC):%Y%m%d-%H%M}", since, None)]

    alert = False
    for name, since, prefix in runs:
        current = load_current(client, since, prefix)
        summary = analyze(current, reference, out_dir=DRIFT_DIR / (args.name or name))
        alert |= summary["drift_detected"]
        status = f"[{summary['status']}] {summary['rows']} estimations"
        print(f"{name:18s} {status} : {summary['message']}")
    return 1 if alert and args.fail_on_alert else 0


if __name__ == "__main__":
    raise SystemExit(main())
