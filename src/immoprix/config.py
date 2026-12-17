"""Constantes partagées par l'entraînement, l'API, les tests et le monitoring."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.getenv("IMMOPRIX_MODELS_DIR") or ROOT_DIR / "models")
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
PARAMS_PATH = ROOT_DIR / "params.yaml"

# Données gérées par le pipeline DVC (dvc.yaml), non versionnées par git
RAW_DATA_PATH = DATA_DIR / "raw" / "california_housing.csv"
TRAIN_PATH = DATA_DIR / "processed" / "train.csv"
TEST_PATH = DATA_DIR / "processed" / "test.csv"
VALIDATION_REPORT_PATH = REPORTS_DIR / "data_validation.json"
BASELINES_REPORT_PATH = REPORTS_DIR / "baselines.json"
TUNING_REPORT_PATH = REPORTS_DIR / "tuning.json"
REGISTRY_REPORT_PATH = REPORTS_DIR / "registry.json"

MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET = "MedHouseVal"

# Valeur à laquelle la cible est plafonnée dans le jeu de données (500 K$)
TARGET_CAP = 5.00001

# Plages plausibles de chaque feature : (min, max). Plus larges que les valeurs observées
# pour accepter des biens réalistes, assez strictes pour rejeter les saisies absurdes.
# Utilisées par le schéma Pandera (données) et, plus tard, par la validation de l'API.
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "MedInc": (0.0, 20.0),  # 10 K$ : jusqu'à 200 K$ de revenu médian
    "HouseAge": (0.0, 100.0),  # années
    "AveRooms": (0.0, 200.0),
    "AveBedrms": (0.0, 50.0),
    "Population": (1.0, 50_000.0),
    "AveOccup": (0.0, 1_500.0),
    "Latitude": (32.0, 42.5),  # Californie
    "Longitude": (-125.0, -114.0),  # Californie
}


def _load_params() -> dict:
    """Lit params.yaml s'il est présent (absent de l'image Docker de l'API)."""
    try:
        import yaml

        with open(PARAMS_PATH, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (ImportError, FileNotFoundError):
        return {}


PARAMS = _load_params()
RANDOM_STATE: int = PARAMS.get("base", {}).get("random_state", 42)
TEST_SIZE: float = PARAMS.get("prepare", {}).get("test_size", 0.2)
N_GEO_CLUSTERS: int = PARAMS.get("features", {}).get("n_geo_clusters", 10)
CLUSTER_GAMMA: float = PARAMS.get("features", {}).get("cluster_gamma", 1.0)
INTERVAL_ALPHA: float = PARAMS.get("intervals", {}).get("alpha", 0.1)
INTERVAL_SCALE_POWER: float = PARAMS.get("intervals", {}).get("scale_power", 1.0)
TRAIN_PARAMS: dict = {"cv_folds": 5} | PARAMS.get("train", {})
TUNING_PARAMS: dict = {"top_k": 2, "n_trials": 50, "cv_folds": 3, "timeout_s": 1500} | PARAMS.get(
    "tuning", {}
)
MONITORING_PARAMS: dict = {
    "window_days": 7,
    "min_rows": 1000,
    "min_labeled_rows": 1000,
    "feature_drift_threshold": 0.25,
    "alert_drift_share": 0.1,
    "alert_rmse_increase": 0.15,
    "alert_min_coverage": 0.85,
} | PARAMS.get("monitoring", {})
RETRAIN_PARAMS: dict = {
    "min_new_rows": 500,
    "holdout_size": 0.3,
    "n_trials": 20,
    "cv_folds": 3,
    "min_improvement": 0.02,
    "min_confidence": 0.9,
    "max_reference_degradation": 0.02,
    "min_coverage": 0.85,
    "bootstrap": 1000,
} | PARAMS.get("retrain", {})
RETRAIN_DIR = REPORTS_DIR / "retrain"
# Analyses de drift (reports/drift/<nom>/) ; modifiable pour l'interface et les tests
DRIFT_DIR = Path(os.getenv("IMMOPRIX_DRIFT_DIR") or REPORTS_DIR / "drift")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT = "immoprix-california-housing"
REGISTERED_MODEL_NAME = "california-housing"
CHAMPION_ALIAS = "champion"

# API déployée sur Render (Mission 4.b) : cible du déploiement continu
PRODUCTION_API_URL = os.getenv("PRODUCTION_API_URL", "https://immoprix-api-5pkj.onrender.com")
