import json

import pandas as pd
import pytest

from immoprix import pipeline
from immoprix.config import FEATURES, TARGET


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Redirige les fichiers du pipeline vers un dossier temporaire."""
    p = {
        "RAW_DATA_PATH": tmp_path / "raw" / "data.csv",
        "TRAIN_PATH": tmp_path / "processed" / "train.csv",
        "TEST_PATH": tmp_path / "processed" / "test.csv",
        "VALIDATION_REPORT_PATH": tmp_path / "reports" / "validation.json",
    }
    for name, value in p.items():
        monkeypatch.setattr(pipeline, name, value)
    return p


@pytest.fixture
def small_raw(monkeypatch) -> pd.DataFrame:
    n = 50
    df = pd.DataFrame(
        {
            "MedInc": [3.0 + i * 0.1 for i in range(n)],
            "HouseAge": [20.0] * n,
            "AveRooms": [5.0] * n,
            "AveBedrms": [1.0] * n,
            "Population": [1000.0 + i for i in range(n)],
            "AveOccup": [3.0] * n,
            "Latitude": [36.0] * n,
            "Longitude": [-120.0] * n,
            TARGET: [1.0 + i * 0.05 for i in range(n)],
        }
    )
    monkeypatch.setattr(pipeline, "fetch_raw", lambda: df)
    return df


def test_full_pipeline(paths, small_raw):
    pipeline.main(["get-data"])
    assert pipeline.main(["validate"]) == 0
    report = json.loads(paths["VALIDATION_REPORT_PATH"].read_text(encoding="utf-8"))
    assert report["valid"] is True and report["n_rows"] == len(small_raw)

    pipeline.main(["prepare"])
    train = pd.read_csv(paths["TRAIN_PATH"])
    test = pd.read_csv(paths["TEST_PATH"])
    assert list(train.columns) == FEATURES + [TARGET]
    assert len(train) + len(test) == len(small_raw)


def test_validate_fails_on_invalid_data(paths, small_raw):
    small_raw.loc[0, "Latitude"] = 99.0
    pipeline.main(["get-data"])
    assert pipeline.main(["validate"]) == 1
    report = json.loads(paths["VALIDATION_REPORT_PATH"].read_text(encoding="utf-8"))
    assert report["valid"] is False and report["n_failures"] >= 1
