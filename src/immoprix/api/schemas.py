"""Schémas Pydantic des requêtes et réponses de l'API.

Les bornes des features sont celles du contrat de données (`FEATURE_BOUNDS`, déjà utilisées
par le schéma Pandera) : une saisie hors des plages plausibles est refusée avec une erreur 422.
Les prix sont donnés en 100 K$ (unité du jeu de données) et en dollars.
"""

from datetime import UTC, datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from immoprix.config import FEATURE_BOUNDS


def _feature(name: str, description: str, example: float):
    low, high = FEATURE_BOUNDS[name]
    return Field(
        ge=low,
        le=high,
        allow_inf_nan=False,
        description=f"{description} (entre {low:g} et {high:g})",
        examples=[example],
    )


class HouseFeatures(BaseModel):
    """Les 8 caractéristiques d'un secteur (îlot de recensement), comme dans le jeu de données."""

    model_config = ConfigDict(extra="forbid")

    MedInc: float = _feature("MedInc", "Revenu médian des ménages, en 10 K$", 3.87)
    HouseAge: float = _feature("HouseAge", "Âge médian des logements, en années", 29.0)
    AveRooms: float = _feature("AveRooms", "Nombre moyen de pièces par logement", 5.4)
    AveBedrms: float = _feature("AveBedrms", "Nombre moyen de chambres par logement", 1.1)
    Population: float = _feature("Population", "Nombre d'habitants du secteur", 1166.0)
    AveOccup: float = _feature("AveOccup", "Nombre moyen d'occupants par logement", 2.9)
    Latitude: float = _feature("Latitude", "Latitude", 34.26)
    Longitude: float = _feature("Longitude", "Longitude", -118.49)

    @model_validator(mode="after")
    def bedrooms_within_rooms(self):
        if self.AveBedrms > self.AveRooms:
            raise ValueError("AveBedrms (chambres) ne peut pas dépasser AveRooms (pièces)")
        return self


class PriceInterval(BaseModel):
    confidence: float = Field(description="Probabilité que le vrai prix soit dans la fourchette")
    lower: float = Field(description="Borne basse, en 100 K$")
    upper: float = Field(description="Borne haute, en 100 K$")
    lower_usd: int
    upper_usd: int


class Prediction(BaseModel):
    price: float = Field(description="Prix médian estimé, en 100 K$")
    price_usd: int = Field(description="Prix médian estimé, en dollars")
    interval: PriceInterval
    warnings: list[str] = Field(
        default_factory=list, description="Points d'attention sur la fiabilité de l'estimation"
    )


class PredictionResponse(Prediction):
    model_version: int
    request_id: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[HouseFeatures] = Field(min_length=1, description="Biens à estimer")


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    model_version: int
    request_id: str


class Contribution(BaseModel):
    theme: str
    contribution: float = Field(description="Effet sur le prix, en 100 K$ (négatif : fait baisser)")
    contribution_usd: int
    sentence: str = Field(description="Explication en langage courant")


class ExplanationResponse(PredictionResponse):
    base_price: float = Field(description="Prix moyen prédit sur les données d'entraînement")
    base_price_usd: int
    contributions: list[Contribution] = Field(
        description="Effet de chaque thème, du plus fort au plus faible ; leur somme ajoutée au "
        "prix moyen redonne le prix estimé"
    )
    feature_contributions: dict[str, float] = Field(
        description="Détail par feature vue par le modèle (brutes et construites), en 100 K$"
    )


class FieldError(BaseModel):
    field: str = Field(examples=["MedInc"])
    message: str = Field(examples=["doit être inférieur ou égal à 20.0"])


class ValidationErrorResponse(BaseModel):
    detail: str = Field(examples=["Données invalides"])
    errors: list[FieldError]


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: str
    model_version: int
    model_family: str
    auth_enabled: bool
    database_ok: bool = Field(description="Le journal des prédictions est joignable")
    commit: str | None = Field(description="Commit git déployé (inconnu en local)")


class PredictionRecord(BaseModel):
    """Une ligne du journal des prédictions."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    request_id: str
    endpoint: str
    model_version: int
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float
    prediction: float
    lower: float
    upper: float
    latency_ms: float

    @field_validator("created_at")
    @classmethod
    def assume_utc(cls, value: datetime) -> datetime:
        # SQLite ne conserve pas le fuseau horaire : les dates sont enregistrées en UTC
        return value if value.tzinfo else value.replace(tzinfo=UTC)


class PredictionLogPage(BaseModel):
    total: int
    items: list[PredictionRecord]


# --- Suivi en production : vrais prix de vente et données de monitoring -------------------

REQUEST_ID_PATTERN = r"^[A-Za-z0-9._-]{1,64}$"
ActualPrice = Annotated[float, Field(gt=0, le=50, allow_inf_nan=False)]


class FeedbackRequest(BaseModel):
    """Vrais prix de vente des biens d'une requête déjà estimée, connus après coup."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(
        pattern=REQUEST_ID_PATTERN,
        description="Identifiant de la requête d'estimation (en-tête X-Request-ID renvoyé)",
        examples=["sim-neutre-1a2b3c4d-000"],
    )
    actual: list[ActualPrice] = Field(
        min_length=1,
        max_length=10_000,
        description="Vrai prix de chaque bien, en 100 K$, dans l'ordre de la requête",
    )


class FeedbackResponse(BaseModel):
    request_id: str
    received: int


class MonitoringRecord(BaseModel):
    """Une prédiction du journal, avec son vrai prix s'il est connu."""

    id: int
    created_at: datetime
    request_id: str
    item_index: int = Field(description="Position du bien dans sa requête")
    model_version: int
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float
    prediction: float
    lower: float
    upper: float
    actual: float | None = Field(description="Vrai prix (100 K$), inconnu tant que non reçu")

    @field_validator("created_at")
    @classmethod
    def assume_utc(cls, value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=UTC)


class MonitoringPage(BaseModel):
    total: int
    items: list[MonitoringRecord]
