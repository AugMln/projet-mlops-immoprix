"""API ImmoPrix : prix médian estimé d'un secteur californien, fourchette et explication.

    uv run fastapi dev src/immoprix/api/main.py      # ou : make api
    → documentation interactive sur http://127.0.0.1:8000/docs

Le modèle servi est le `champion` exporté dans models/ (pas besoin de serveur MLflow).
"""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from immoprix import __version__
from immoprix.api.db import PredictionStore
from immoprix.api.observability import Metrics, new_request_id, request_id_var, setup_logging
from immoprix.api.schemas import (
    BatchRequest,
    BatchResponse,
    ErrorResponse,
    ExplanationResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    HouseFeatures,
    MonitoringPage,
    MonitoringRecord,
    PredictionLogPage,
    PredictionRecord,
    PredictionResponse,
    ValidationErrorResponse,
)
from immoprix.api.security import RateLimiter, rate_limit, require_admin_key, require_api_key
from immoprix.api.service import ModelService
from immoprix.api.settings import Settings, get_settings
from immoprix.config import FEATURES, MODELS_DIR

# Traduction des erreurs de validation Pydantic les plus courantes
_ERROR_MESSAGES = {
    "greater_than_equal": "doit être supérieur ou égal à {ge}",
    "less_than_equal": "doit être inférieur ou égal à {le}",
    "missing": "champ obligatoire",
    "float_parsing": "doit être un nombre",
    "float_type": "doit être un nombre",
    "finite_number": "doit être un nombre fini",
    "extra_forbidden": "champ inconnu",
    "too_short": "doit contenir au moins {min_length} élément(s)",
    "model_attributes_type": "doit être un objet JSON",
    "list_type": "doit être une liste",
}


def _validation_errors(exc: RequestValidationError) -> list[dict[str, str]]:
    errors = []
    for err in exc.errors():
        template = _ERROR_MESSAGES.get(err["type"])
        if template:
            message = template.format(**err.get("ctx", {}))
        else:
            message = str(err["msg"]).removeprefix("Value error, ")
        field = ".".join(str(part) for part in err["loc"] if part != "body") or "corps"
        errors.append({"field": field, "message": message})
    return errors


def create_app(settings: Settings | None = None, models_dir: Path | None = None) -> FastAPI:
    settings = settings or get_settings()
    models_dir = models_dir or MODELS_DIR
    logger = setup_logging(settings.log_level)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = ModelService(models_dir)  # échoue au démarrage si le modèle est absent
        store = PredictionStore(settings.database_url)
        store.create_tables()
        app.state.service, app.state.store = service, store
        metrics.model_info.labels(str(service.version), service.family).set(1)
        logger.info(
            "API démarrée",
            extra={
                "fields": {
                    "model_version": service.version,
                    "model_family": service.family,
                    "auth_enabled": bool(settings.api_key),
                    "admin_enabled": bool(settings.admin_api_key),
                    "database": store.engine.url.get_backend_name(),
                }
            },
        )
        if not settings.api_key:
            logger.warning("API_KEY non définie : routes de prédiction sans authentification")
        yield
        store.dispose()

    app = FastAPI(
        title="ImmoPrix API",
        version=__version__,
        description=(
            "Estimation du prix médian des logements d'un secteur californien (jeu de données "
            "*California Housing*), avec une fourchette à 90 % et l'explication de "
            "l'estimation.\n\n"
            "Les prix sont donnés en 100 K$ (unité du jeu de données) et en dollars. "
            "Authentification : en-tête `X-API-Key`."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.rate_limiter = RateLimiter(settings.rate_limit)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["X-API-Key", "X-Request-ID", "Content-Type"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = new_request_id(request.headers.get("X-Request-ID"))
        token = request_id_var.set(request_id)
        request.state.request_id = request_id
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - start
            # Modèle de route (/predict…) ; « non_trouvee » pour les 404, pour ne pas créer une
            # série de métriques par URL inconnue
            route = getattr(request.scope.get("route"), "path", None) or (
                "non_trouvee" if status_code == 404 else request.url.path
            )
            metrics.requests.labels(request.method, route, str(status_code)).inc()
            metrics.latency.labels(route).observe(elapsed)
            logger.info(
                "requête",
                extra={
                    "fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "status": status_code,
                        "latency_ms": round(elapsed * 1000, 1),
                        "client": request.client.host if request.client else None,
                    }
                },
            )
            request_id_var.reset(token)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": "Données invalides", "errors": _validation_errors(exc)},
        )

    def service_of(request: Request) -> ModelService:
        return request.app.state.service

    Service = Annotated[ModelService, Depends(service_of)]
    protected = [Depends(require_api_key), Depends(rate_limit)]
    # Formats d'erreur réels, pour la documentation OpenAPI
    auth_errors: dict[int | str, dict[str, Any]] = {
        401: {"model": ErrorResponse, "description": "Clé d'API manquante ou invalide"},
    }
    errors: dict[int | str, dict[str, Any]] = auth_errors | {
        422: {"model": ValidationErrorResponse, "description": "Données invalides"},
        429: {"model": ErrorResponse, "description": "Trop de requêtes (en-tête Retry-After)"},
    }

    def log_predictions(
        background: BackgroundTasks,
        request: Request,
        endpoint: str,
        inputs: list[dict[str, float]],
        outputs: list[dict[str, Any]],
        start: float,
    ) -> None:
        """Compte les prédictions et les écrit dans le journal après l'envoi de la réponse."""
        latency_ms = (time.perf_counter() - start) * 1000 / len(inputs)
        version = request.app.state.service.version
        metrics.predictions.labels(endpoint).inc(len(inputs))
        for out in outputs:
            metrics.predicted_price.observe(out["price"])
        rows = [
            {
                "request_id": request.state.request_id,
                "endpoint": endpoint,
                "model_version": version,
                **features,
                "prediction": out["price"],
                "lower": out["interval"]["lower"],
                "upper": out["interval"]["upper"],
                "latency_ms": latency_ms,
            }
            for features, out in zip(inputs, outputs, strict=True)
        ]
        background.add_task(write_log, request.app.state.store, rows, request.state.request_id)

    def write_log(store: PredictionStore, rows: list[dict], request_id: str) -> None:
        token = request_id_var.set(request_id)
        try:
            store.add(rows)
        except Exception:  # le journal ne doit jamais faire échouer une estimation déjà servie
            metrics.log_errors.inc()
            logger.exception("Échec d'écriture dans le journal des prédictions")
        finally:
            request_id_var.reset(token)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get(
        "/health", response_model=HealthResponse, tags=["Supervision"], summary="État de l'API"
    )
    def health(request: Request, service: Service) -> HealthResponse:
        """État de l'API, sans authentification (utilisé par Docker et Render)."""
        try:
            with request.app.state.store.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            database_ok = True
        except Exception:
            database_ok = False
        return HealthResponse(
            status="ok",
            model_version=service.version,
            model_family=service.family,
            auth_enabled=bool(settings.api_key),
            database_ok=database_ok,
            commit=settings.deployed_commit,
        )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get(
        "/model-info",
        tags=["Modèle"],
        summary="Modèle servi",
        dependencies=[Depends(require_api_key)],
        responses=auth_errors,
    )
    def model_info(service: Service) -> dict[str, Any]:
        """Version, métriques de test, fourchette et bornes des features du modèle servi."""
        return service.metadata

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["Estimation"],
        summary="Estimer un secteur",
        dependencies=protected,
        responses=errors,
    )
    def predict(
        house: HouseFeatures, request: Request, background: BackgroundTasks, service: Service
    ) -> dict[str, Any]:
        """Prix estimé d'un secteur, avec sa fourchette à 90 % et d'éventuels points d'attention."""
        start = time.perf_counter()
        features = house.model_dump()
        out = service.predict(pd.DataFrame([features]))[0]
        log_predictions(background, request, "predict", [features], [out], start)
        return out | {"model_version": service.version, "request_id": request.state.request_id}

    @app.post(
        "/predict/batch",
        response_model=BatchResponse,
        tags=["Estimation"],
        summary="Estimer une liste de secteurs",
        dependencies=protected,
        responses=errors
        | {413: {"model": ErrorResponse, "description": "Trop de biens dans la requête"}},
    )
    def predict_batch(
        batch: BatchRequest, request: Request, background: BackgroundTasks, service: Service
    ) -> dict[str, Any]:
        """Estimation d'une liste de secteurs (au plus `BATCH_MAX_SIZE`, 1 000 par défaut)."""
        if len(batch.items) > settings.batch_max_size:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"Trop de biens : {len(batch.items)} (maximum {settings.batch_max_size})",
            )
        start = time.perf_counter()
        inputs = [item.model_dump() for item in batch.items]
        outputs = service.predict(pd.DataFrame(inputs, columns=FEATURES))
        log_predictions(background, request, "batch", inputs, outputs, start)
        return {
            "predictions": outputs,
            "model_version": service.version,
            "request_id": request.state.request_id,
        }

    @app.post(
        "/explain",
        response_model=ExplanationResponse,
        tags=["Estimation"],
        summary="Estimer et expliquer",
        dependencies=protected,
        responses=errors,
    )
    def explain(
        house: HouseFeatures, request: Request, background: BackgroundTasks, service: Service
    ) -> dict[str, Any]:
        """Estimation détaillée : contribution de chaque thème (revenu, emplacement…) au prix.

        prix estimé = prix moyen + somme des contributions (valeurs SHAP).
        """
        start = time.perf_counter()
        features = house.model_dump()
        out = service.explain(features)
        log_predictions(background, request, "explain", [features], [out], start)
        return out | {"model_version": service.version, "request_id": request.state.request_id}

    @app.get(
        "/admin/predictions",
        response_model=PredictionLogPage,
        tags=["Administration"],
        summary="Journal des prédictions",
        dependencies=[Depends(require_admin_key)],
        responses=auth_errors
        | {503: {"model": ErrorResponse, "description": "ADMIN_API_KEY non définie"}},
    )
    def admin_predictions(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> PredictionLogPage:
        """Journal des prédictions, les plus récentes d'abord (clé d'administration)."""
        store: PredictionStore = request.app.state.store
        return PredictionLogPage(
            total=store.count(),
            items=[PredictionRecord.model_validate(r) for r in store.latest(limit, offset)],
        )

    admin_errors = auth_errors | {
        503: {"model": ErrorResponse, "description": "ADMIN_API_KEY non définie"}
    }

    @app.post(
        "/admin/feedback",
        response_model=FeedbackResponse,
        tags=["Administration"],
        summary="Vrais prix de vente",
        dependencies=[Depends(require_admin_key)],
        responses=admin_errors
        | {
            404: {"model": ErrorResponse, "description": "Requête absente du journal"},
            422: {"model": ErrorResponse, "description": "Nombre de prix incohérent"},
        },
    )
    def feedback(body: FeedbackRequest, request: Request) -> FeedbackResponse:
        """Rattache les vrais prix de vente (connus après coup) aux biens d'une requête
        d'estimation : ils servent à mesurer la performance du modèle en production.

        Un prix par bien, dans l'ordre de la requête. Un nouvel envoi remplace le précédent.
        """
        store: PredictionStore = request.app.state.store
        logged = store.count_request(body.request_id)
        if logged == 0:  # le journal est écrit juste après la réponse : réessayer plus tard
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                f"Aucune prédiction journalisée pour la requête {body.request_id}",
            )
        if logged != len(body.actual):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"{len(body.actual)} prix reçus pour {logged} biens estimés",
            )
        store.add_feedback(body.request_id, body.actual)
        return FeedbackResponse(request_id=body.request_id, received=len(body.actual))

    @app.get(
        "/admin/monitoring",
        response_model=MonitoringPage,
        tags=["Administration"],
        summary="Données de suivi (prédictions et vrais prix)",
        dependencies=[Depends(require_admin_key)],
        responses=admin_errors,
    )
    def monitoring(
        request: Request,
        since: Annotated[datetime | None, Query(description="Depuis cette date (UTC)")] = None,
        request_prefix: Annotated[
            str | None,
            Query(pattern=r"^[A-Za-z0-9._-]{1,64}$", description="Ex. sim-neutre-"),
        ] = None,
        include_smoke: Annotated[
            bool, Query(description="Inclure les tests de fumée du déploiement")
        ] = False,
        limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> MonitoringPage:
        """Prédictions dans l'ordre chronologique, avec leur vrai prix s'il est connu : la
        matière du suivi du drift et du réentraînement."""
        store: PredictionStore = request.app.state.store
        total, rows = store.monitoring(since, request_prefix, include_smoke, limit, offset)
        return MonitoringPage(total=total, items=[MonitoringRecord.model_validate(r) for r in rows])

    return app


app = create_app()
