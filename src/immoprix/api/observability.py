"""Observabilité : logs JSON avec identifiant de requête, et métriques Prometheus.

- Chaque requête reçoit un identifiant (en-tête `X-Request-ID` repris s'il est fourni, sinon
  généré), renvoyé dans la réponse, présent dans toutes les lignes de log et dans le journal
  des prédictions : on peut suivre une estimation de bout en bout.
- Les logs sont des objets JSON d'une ligne, lisibles par les outils de collecte (Render, etc.).
- `GET /metrics` expose les compteurs au format Prometheus. Chaque application a son propre
  registre (pas de registre global), ce qui permet d'en créer plusieurs dans les tests.
"""

import json
import logging
import re
import sys
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
)

from immoprix.console import utf8_console

disable_created_metrics()  # séries *_created inutiles ici

LOGGER_NAME = "immoprix.api"
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def new_request_id(incoming: str | None) -> str:
    """Reprend l'identifiant du client s'il est raisonnable, sinon en génère un."""
    if incoming and _VALID_REQUEST_ID.match(incoming):
        return incoming
    return uuid.uuid4().hex


class JsonFormatter(logging.Formatter):
    """Une ligne JSON par log ; les champs passés dans `extra={"fields": {...}}` sont ajoutés."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> logging.Logger:
    utf8_console()  # Windows : sortie redirigée en cp1252 par défaut, accents illisibles
    logger = logging.getLogger(LOGGER_NAME)
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "immoprix_http_requests",
            "Requêtes HTTP reçues",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "immoprix_http_request_duration_seconds",
            "Durée de traitement des requêtes",
            ["route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
            registry=self.registry,
        )
        self.predictions = Counter(
            "immoprix_predictions",
            "Biens estimés",
            ["endpoint"],
            registry=self.registry,
        )
        self.predicted_price = Histogram(
            "immoprix_predicted_price_100k",
            "Prix estimés (100 K$) : leur distribution révèle un changement de clientèle",
            buckets=(0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5),
            registry=self.registry,
        )
        self.log_errors = Counter(
            "immoprix_prediction_log_errors",
            "Échecs d'écriture dans le journal des prédictions",
            registry=self.registry,
        )
        self.model_info = Gauge(
            "immoprix_model_info",
            "Modèle servi (valeur 1)",
            ["version", "family"],
            registry=self.registry,
        )
