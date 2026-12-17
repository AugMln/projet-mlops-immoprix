"""Journal des prédictions (SQLAlchemy) : SQLite en local et en test, Postgres (Neon) en production.

Chaque prédiction servie est enregistrée avec ses entrées, sa sortie, la version du modèle et
la latence. Ce journal alimente la section Admin de Streamlit et le suivi du drift (Mission 6).

Les vrais prix de vente arrivent plus tard (table `feedback`) : ils sont rattachés à une
prédiction par l'identifiant de la requête et la position du bien dans la requête (0 pour
/predict, i pour le i-ème bien d'un lot).
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    UniqueConstraint,
    and_,
    create_engine,
    delete,
    func,
    not_,
    select,
)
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


class Feedback(Base):
    """Vrai prix de vente d'un bien estimé (connu après coup), en 100 K$."""

    __tablename__ = "feedback"
    __table_args__ = (UniqueConstraint("request_id", "item_index"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    item_index: Mapped[int] = mapped_column(Integer)
    actual: Mapped[float] = mapped_column(Float)


# Requêtes du test de fumée du déploiement continu : jamais comptées dans le suivi
SMOKE_PREFIX = "smoke-"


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

    def count_request(self, request_id: str) -> int:
        """Nombre de biens journalisés pour une requête."""
        query = select(func.count()).where(PredictionLog.request_id == request_id)
        with self._session() as session:
            return session.scalar(query) or 0

    def add_feedback(self, request_id: str, actuals: list[float]) -> None:
        """Enregistre les vrais prix d'une requête (dans l'ordre des biens). Un nouvel envoi
        pour la même requête remplace le précédent."""
        with self._session.begin() as session:
            session.execute(delete(Feedback).where(Feedback.request_id == request_id))
            session.add_all(
                Feedback(request_id=request_id, item_index=i, actual=float(a))
                for i, a in enumerate(actuals)
            )

    def monitoring(
        self,
        since: datetime | None = None,
        request_prefix: str | None = None,
        include_smoke: bool = False,
        limit: int = 1000,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Prédictions (ordre chronologique) avec leur vrai prix s'il est connu.

        La position d'un bien dans sa requête est calculée sur tout le journal, avant les
        filtres : une fenêtre de dates qui couperait un lot ne décale pas les rattachements.
        """
        item_index = func.row_number().over(
            partition_by=PredictionLog.request_id, order_by=PredictionLog.id
        )
        ranked = select(PredictionLog, (item_index - 1).label("item_index")).subquery()
        filters = []
        if since is not None:
            utc = since.astimezone(UTC) if since.tzinfo else since.replace(tzinfo=UTC)
            filters.append(ranked.c.created_at >= utc)
        if request_prefix:
            filters.append(ranked.c.request_id.startswith(request_prefix, autoescape=True))
        if not include_smoke:
            filters.append(not_(ranked.c.request_id.startswith(SMOKE_PREFIX)))

        joined = select(ranked, Feedback.actual).outerjoin(
            Feedback,
            and_(
                Feedback.request_id == ranked.c.request_id,
                Feedback.item_index == ranked.c.item_index,
            ),
        )
        query = joined.where(*filters).order_by(ranked.c.id).limit(limit).offset(offset)
        count = select(func.count()).select_from(ranked).where(*filters)
        with self._session() as session:
            total = session.scalar(count) or 0
            rows = [dict(r._mapping) for r in session.execute(query)]
        return total, rows

    def dispose(self) -> None:
        self.engine.dispose()
