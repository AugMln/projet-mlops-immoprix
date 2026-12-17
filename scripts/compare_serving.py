"""Compare le serving MLflow (`mlflow models serve`) et l'API FastAPI sur le même modèle.

    make mlflow-server                                    # Registry (port 5000)
    make mlflow-serve                                     # champion servi par MLflow (5001)
    RATE_LIMIT=1000000/minute make api                    # API FastAPI (8000), sans limite
    uv run python scripts/compare_serving.py              # → reports/serving/

Mesures sur des secteurs du jeu de test (data/processed/test.csv) :
- concordance des prédictions (mêmes entrées, écart maximal) ;
- latence d'une requête unitaire (médiane, p95) et d'un lot ;
- comportement sur des entrées invalides.
La clé d'API est lue dans la configuration de l'API (.env), jamais affichée.
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd

from immoprix.api.settings import Settings
from immoprix.config import FEATURES, REPORTS_DIR, TARGET, TEST_PATH
from immoprix.console import utf8_console

OUT_DIR = REPORTS_DIR / "serving"
HOUSE = dict(zip(FEATURES, [8.3, 41.0, 6.98, 1.02, 322.0, 2.56, 37.88, -122.23], strict=True))
INVALID = {
    "latitude hors Californie": HOUSE | {"Latitude": 99.0},
    "champ manquant": {k: v for k, v in HOUSE.items() if k != "MedInc"},
    "texte au lieu d'un nombre": HOUSE | {"MedInc": "beaucoup"},
    "chambres > pièces": HOUSE | {"AveBedrms": 9.0},
}


class MlflowServing:
    name = "MLflow (`mlflow models serve`)"

    def __init__(self, url: str) -> None:
        self.http = httpx.Client(base_url=url, timeout=60)

    def predict(self, rows: list[dict]) -> httpx.Response:
        return self.http.post("/invocations", json={"dataframe_records": rows})

    def prices(self, rows: list[dict]) -> np.ndarray:
        resp = self.predict(rows)
        resp.raise_for_status()
        return np.asarray(resp.json()["predictions"], dtype=float)


class FastApiServing:
    name = "API FastAPI (`/predict`)"

    def __init__(self, url: str, api_key: str) -> None:
        headers = {"X-API-Key": api_key} if api_key else {}
        self.http = httpx.Client(base_url=url, timeout=60, headers=headers)

    def predict(self, rows: list[dict]) -> httpx.Response:
        if len(rows) == 1:
            return self.http.post("/predict", json=rows[0])
        return self.http.post("/predict/batch", json={"items": rows})

    def prices(self, rows: list[dict]) -> np.ndarray:
        resp = self.predict(rows)
        resp.raise_for_status()
        return np.asarray([p["price"] for p in resp.json()["predictions"]], dtype=float)


def timed(fn: Callable[[], httpx.Response], n: int) -> list[float]:
    """Durées (ms) de n appels réussis, après 5 appels de chauffe."""
    for _ in range(5):
        fn().raise_for_status()
    durations = []
    for _ in range(n):
        start = time.perf_counter()
        fn().raise_for_status()
        durations.append((time.perf_counter() - start) * 1000)
    return durations


def summary(durations: list[float]) -> dict[str, float]:
    return {
        "median_ms": round(statistics.median(durations), 2),
        "p95_ms": round(float(np.percentile(durations, 95)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mlflow-url", default="http://127.0.0.1:5001")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--rows", type=int, default=1000, help="secteurs comparés")
    parser.add_argument("--single", type=int, default=200, help="requêtes unitaires mesurées")
    parser.add_argument("--batch", type=int, default=20, help="lots mesurés")
    args = parser.parse_args()
    utf8_console()

    test = pd.read_csv(TEST_PATH).sample(args.rows, random_state=0)
    rows = test[FEATURES].to_dict(orient="records")
    mlflow_srv = MlflowServing(args.mlflow_url)
    api_srv = FastApiServing(args.api_url, Settings().api_key)
    servers = [mlflow_srv, api_srv]

    print(f"Concordance sur {len(rows)} secteurs du jeu de test…")
    preds = {s.name: s.prices(rows) for s in servers}
    diff = np.abs(preds[mlflow_srv.name] - preds[api_srv.name])
    rmse = float(np.sqrt(np.mean((preds[api_srv.name] - test[TARGET].to_numpy()) ** 2)))

    print(f"Latence : {args.single} requêtes unitaires et {args.batch} lots par serveur…")
    latency = {
        s.name: {
            "single": summary(timed(lambda s=s: s.predict([HOUSE]), args.single)),
            "batch": summary(timed(lambda s=s: s.predict(rows), args.batch)),
        }
        for s in servers
    }

    invalid = {
        case: {s.name: s.predict([body]).status_code for s in servers}
        for case, body in INVALID.items()
    }

    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": len(rows),
        "agreement": {
            "max_abs_diff_100k": float(diff.max()),
            "max_abs_diff_usd": round(float(diff.max()) * 100_000, 4),
            "test_rmse_on_sample": round(rmse, 4),
        },
        "latency": latency,
        "batch_size": len(rows),
        "invalid_inputs_status": invalid,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = to_markdown(report, [s.name for s in servers])
    (OUT_DIR / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


def to_markdown(report: dict, names: list[str]) -> str:
    a = report["agreement"]
    lines = [
        "# Serving MLflow vs API FastAPI",
        "",
        f"Mesuré le {report['date']} en local (même machine, un processus par serveur).",
        "",
        f"**Concordance** sur {report['rows']} secteurs du jeu de test : écart maximal "
        f"{a['max_abs_diff_100k']:.2e} (100 K$), soit {a['max_abs_diff_usd']} $ ; "
        f"RMSE sur cet échantillon {a['test_rmse_on_sample']}.",
        "",
        f"| Latence | {' | '.join(names)} |",
        f"|---|{'---|' * len(names)}",
    ]
    for kind, label in [("single", "1 secteur"), ("batch", f"lot de {report['batch_size']}")]:
        for stat in ["median_ms", "p95_ms"]:
            values = " | ".join(f"{report['latency'][n][kind][stat]:.1f} ms" for n in names)
            lines.append(
                f"| {label}, {stat.removesuffix('_ms').replace('median', 'médiane')} | {values} |"
            )
    lines += ["", f"| Entrée invalide | {' | '.join(names)} |", f"|---|{'---|' * len(names)}"]
    for case, codes in report["invalid_inputs_status"].items():
        lines.append(f"| {case} | {' | '.join(str(codes[n]) for n in names)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
