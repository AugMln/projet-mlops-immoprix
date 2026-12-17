"""Journal des prédictions (SQLAlchemy) : SQLite en local et en test, Postgres (Neon) en production.

Chaque prédiction servie est enregistrée avec ses entrées, sa sortie, la version du modèle et
la latence. Ce journal alimente la section Admin de Streamlit et le suivi du drift (Mission 6).
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, default=lambda: datetime.now(UTC)
    )
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    endpoint: Mapped[str] = mapped_column(String(16))  # predict, batch, explain
    model_version: Mapped[int] = mapped_column(Integer, index=True)
    # Entrées : mêmes noms que les features du modèle (réutilisables telles quelles pour le drift)
    MedInc: Mapped[float] = mapped_column(Float)
    HouseAge: Mapped[float] = mapped_column(Float)
    AveRooms: Mapped[float] = mapped_column(Float)
    AveBedrms: Mapped[float] = mapped_column(Float)
    Population: Mapped[float] = mapped_column(Float)
    AveOccup: Mapped[float] = mapped_column(Float)
    Latitude: Mapped[float] = mapped_column(Float)
    Longitude: Mapped[float] = mapped_column(Float)
    # Sortie, en 100 K$
    prediction: Mapped[float] = mapped_column(Float)
    lower: Mapped[float] = mapped_column(Float)
    upper: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)


def normalize_database_url(url: str) -> str:
    """Neon fournit `postgresql://…` (ou `postgres://…`) : on impose le pilote psycopg 3."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url.removeprefix(prefix)
    return url


class PredictionStore:
    def __init__(self, database_url: str):
        self.engine: Engine = create_engine(
            normalize_database_url(database_url),
            pool_pre_ping=True,  # Neon coupe les connexions inactives : on les vérifie avant usage
        )
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def create_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    def add(self, rows: list[dict[str, Any]]) -> None:
        with self._session.begin() as session:
            session.add_all(PredictionLog(**row) for row in rows)

    def count(self) -> int:
        with self._session() as session:
            return session.scalar(select(func.count()).select_from(PredictionLog)) or 0

    def latest(self, limit: int = 100, offset: int = 0) -> list[PredictionLog]:
        """Prédictions les plus récentes d'abord."""
        query = (
            select(PredictionLog)
            .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
            .limit(limit)
            .offset(offset)
        )
        with self._session() as session:
            return list(session.scalars(query))

    def dispose(self) -> None:
        self.engine.dispose()
