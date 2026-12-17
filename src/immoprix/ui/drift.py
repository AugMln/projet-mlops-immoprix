"""Analyses de drift pour la page Admin « Drift » (produites par `make drift`)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from immoprix.config import DRIFT_DIR, FEATURES


@dataclass
class Analysis:
    name: str
    directory: Path
    summary: dict[str, Any]

    @property
    def reports(self) -> dict[str, Path]:
        """Rapports Evidently présents (non versionnés : absents d'un clone neuf)."""
        files = {"Drift des données": "donnees.html", "Performance": "performance.html"}
        return {
            label: self.directory / name
            for label, name in files.items()
            if (self.directory / name).exists()
        }

    def feature_table(self) -> pd.DataFrame:
        drift = self.summary.get("data_drift") or {}
        scores = drift.get("scores", {})
        threshold = drift.get("feature_threshold", 0.1)
        return pd.DataFrame(
            {
                "feature": FEATURES,
                "distance": [scores.get(f) for f in FEATURES],
                "drift": [scores.get(f, 0) >= threshold for f in FEATURES],
            }
        )


def list_analyses(directory: Path | None = None) -> list[Analysis]:
    """Analyses (dossiers contenant un summary.json), les plus récentes d'abord."""
    directory = directory or DRIFT_DIR
    found = []
    for path in directory.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        found.append(Analysis(path.parent.name, path.parent, summary))
    return sorted(found, key=lambda a: a.summary.get("created_at", ""), reverse=True)
