"""Simulation de trafic de production vers l'API, avec les vrais prix « connus plus tard ».

    python -m immoprix.monitoring.simulate --scenario neutre [--rows 1000] [--url URL]

Chaque scénario part de secteurs du jeu de test (jamais vus à l'entraînement), puis les
modifie pour imiter une évolution du marché :

| Scénario            | Entrées envoyées à l'API              | Vrais prix                    |
|---------------------|---------------------------------------|-------------------------------|
| neutre              | inchangées                            | inchangés                     |
| hausse_revenus      | revenu médian × 1,3                   | × 1,12 (moins que les revenus)|
| vieillissement      | logements plus vieux de 15 ans        | × 0,92                        |
| concentration_geo   | uniquement la baie de San Francisco   | inchangés                     |
| marche_en_hausse    | inchangées                            | × 1,25 (drift de concept)     |

Les estimations sont envoyées par lots (`/predict/batch`) avec un identifiant
`sim-<scénario>-<exécution>-<lot>`, puis les vrais prix sont envoyés à `/admin/feedback`.
Limite assumée : en réalité, les prix de vente arrivent des semaines plus tard ; ici, juste
après l'estimation.

Clés et URL lues comme pour l'interface (API_URL, API_KEY, ADMIN_API_KEY, fichier .env).
"""

import argparse
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from immoprix.config import FEATURE_BOUNDS, FEATURES, TARGET, TARGET_CAP, TEST_PATH
from immoprix.console import utf8_console
from immoprix.ui.client import ApiClient
from immoprix.ui.settings import UISettings

MIN_PRICE = 0.15  # plus petit prix du jeu de données (100 K$)
MAX_PRICE = TARGET_CAP - 1e-5  # le jeu de données plafonne les prix à 500 K$


@dataclass(frozen=True)
class Scenario:
    description: str
    transform: Callable[[pd.DataFrame], pd.DataFrame]
    pool: Callable[[pd.DataFrame], pd.DataFrame] = lambda df: df  # secteurs tirables


def _clip(df: pd.DataFrame, column: str) -> pd.Series:
    low, high = FEATURE_BOUNDS[column]
    return df[column].clip(low, high)


def _scale_price(df: pd.DataFrame, factor: float) -> pd.Series:
    return (df[TARGET] * factor).clip(MIN_PRICE, MAX_PRICE)


def _bay_area(df: pd.DataFrame) -> pd.DataFrame:
    in_bay = df["Latitude"].between(37.2, 38.1) & (df["Longitude"] <= -121.8)
    return df[in_bay]


SCENARIOS: dict[str, Scenario] = {
    "neutre": Scenario("Secteurs du jeu de test, sans changement", lambda df: df),
    "hausse_revenus": Scenario(
        "Revenus en hausse de 30 %, prix en hausse de 12 %",
        lambda df: df.assign(
            MedInc=_clip(df.assign(MedInc=df["MedInc"] * 1.3), "MedInc"),
            **{TARGET: _scale_price(df, 1.12)},
        ),
    ),
    "vieillissement": Scenario(
        "Parc vieilli de 15 ans, prix en baisse de 8 %",
        lambda df: df.assign(
            HouseAge=_clip(df.assign(HouseAge=df["HouseAge"] + 15), "HouseAge"),
            **{TARGET: _scale_price(df, 0.92)},
        ),
    ),
    "concentration_geo": Scenario(
        "Demandes concentrées sur la baie de San Francisco", lambda df: df, pool=_bay_area
    ),
    "marche_en_hausse": Scenario(
        "Mêmes secteurs, prix réels en hausse de 25 % (drift de concept)",
        lambda df: df.assign(**{TARGET: _scale_price(df, 1.25)}),
    ),
}


def reference_pool() -> pd.DataFrame:
    """Secteurs du jeu de test (produit par `dvc repro`, sinon reconstruit depuis sklearn)."""
    if TEST_PATH.exists():
        df = pd.read_csv(TEST_PATH)
    else:
        from immoprix.data import clean, fetch_raw, split

        _, X_test, _, y_test = split(clean(fetch_raw()))
        df = X_test.assign(**{TARGET: y_test})
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def make_scenario(
    name: str, n: int, seed: int = 0, pool: pd.DataFrame | None = None
) -> pd.DataFrame:
    """n secteurs du scénario : 8 features + vrai prix (MedHouseVal), déterministe."""
    scenario = SCENARIOS[name]
    candidates = scenario.pool(reference_pool() if pool is None else pool)
    sample = candidates.sample(n, replace=n > len(candidates), random_state=seed)
    return scenario.transform(sample.reset_index(drop=True))[FEATURES + [TARGET]]


def run(
    name: str,
    n: int,
    client: ApiClient,
    seed: int = 0,
    chunk_size: int = 500,
    send_actuals: bool = True,
    pool: pd.DataFrame | None = None,
) -> dict:
    """Envoie le scénario à l'API (estimations puis vrais prix). Renvoie un résumé."""
    data = make_scenario(name, n, seed, pool)
    run_id = uuid.uuid4().hex[:8]
    predictions, request_ids = [], []
    for k, start in enumerate(range(0, len(data), chunk_size)):
        chunk = data.iloc[start : start + chunk_size]
        request_id = f"sim-{name}-{run_id}-{k:03d}"
        rows = chunk[FEATURES].to_dict(orient="records")
        predictions += client.predict_batch_once(rows, request_id)
        request_ids.append((request_id, chunk[TARGET].tolist()))
    if send_actuals:
        for request_id, actual in request_ids:
            client.send_feedback(request_id, actual)

    pred = np.array([p["price"] for p in predictions])
    lower = np.array([p["interval"]["lower"] for p in predictions])
    upper = np.array([p["interval"]["upper"] for p in predictions])
    truth = data[TARGET].to_numpy()
    return {
        "scenario": name,
        "run_id": run_id,
        "request_prefix": f"sim-{name}-{run_id}-",
        "rows": len(data),
        "requests": len(request_ids),
        "actuals_sent": send_actuals,
        "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "interval_coverage": float(np.mean((truth >= lower) & (truth <= upper))),
    }


def main(argv: list[str] | None = None) -> None:
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=[*SCENARIOS, "tous"], default="neutre")
    parser.add_argument("--rows", type=int, default=1000, help="secteurs par scénario")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--url", help="API visée (défaut : API_URL)")
    parser.add_argument("--no-actuals", action="store_true", help="ne pas envoyer les vrais prix")
    args = parser.parse_args(argv)

    settings = UISettings()
    client = ApiClient(args.url or settings.api_url, settings.api_key, settings.admin_api_key)
    names = list(SCENARIOS) if args.scenario == "tous" else [args.scenario]
    for name in names:
        out = run(name, args.rows, client, seed=args.seed, send_actuals=not args.no_actuals)
        print(
            f"{name:18s} {out['rows']} secteurs envoyés à {client.base_url} "
            f"(préfixe {out['request_prefix']}) : RMSE {out['rmse']:.3f}, "
            f"couverture de la fourchette {out['interval_coverage']:.0%}"
        )


if __name__ == "__main__":
    main()
