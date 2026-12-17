"""Clés d'API et limitation de débit (dépendances FastAPI).

- `X-API-Key` : exigée sur les routes de prédiction si `API_KEY` est définie.
- Routes `/admin` : exigent `ADMIN_API_KEY`, et restent fermées tant qu'elle n'est pas définie.
- Limitation de débit par client (empreinte de la clé d'API, sinon adresse IP), fenêtre
  glissante, stockage en mémoire : suffisant pour une seule instance (Render gratuit).
"""

import hashlib
import secrets
import time

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from limits import parse
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter

api_key_header = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="Clé d'API (variable API_KEY)"
)


def _matches(given: str | None, expected: str) -> bool:
    return given is not None and secrets.compare_digest(given.encode(), expected.encode())


def require_api_key(request: Request, key: str | None = Security(api_key_header)) -> None:
    expected = request.app.state.settings.api_key
    if expected and not _matches(key, expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Clé d'API manquante ou invalide (en-tête X-API-Key)"
        )


def require_admin_key(request: Request, key: str | None = Security(api_key_header)) -> None:
    expected = request.app.state.settings.admin_api_key
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Routes d'administration désactivées : définir ADMIN_API_KEY",
        )
    if not _matches(key, expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Clé d'administration manquante ou invalide"
        )


class RateLimiter:
    def __init__(self, limit: str):
        self.limit = parse(limit)
        self._limiter = MovingWindowRateLimiter(MemoryStorage())

    @staticmethod
    def client_key(request: Request) -> str:
        key = request.headers.get("X-API-Key")
        if key:  # jamais la clé en clair, même en mémoire
            return "key:" + hashlib.sha256(key.encode()).hexdigest()[:16]
        return "ip:" + (request.client.host if request.client else "inconnu")

    def check(self, request: Request) -> None:
        client = self.client_key(request)
        if not self._limiter.hit(self.limit, client):
            reset_at, _ = self._limiter.get_window_stats(self.limit, client)
            retry_after = max(1, int(reset_at - time.time()) + 1)
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Trop de requêtes : limite de {self.limit} par client",
                headers={"Retry-After": str(retry_after)},
            )


def rate_limit(request: Request) -> None:
    request.app.state.rate_limiter.check(request)
