"""Réglages de l'API, lus dans les variables d'environnement (ou un fichier `.env`).

Voir `.env.example`. En production (Render), toutes les valeurs sensibles sont des
variables d'environnement du service.
"""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from immoprix.config import ROOT_DIR

DEFAULT_DATABASE_URL = f"sqlite:///{(ROOT_DIR / 'predictions.db').as_posix()}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Clé exigée dans l'en-tête X-API-Key. Vide : pas d'authentification (développement local).
    api_key: str = ""
    # Clé des routes /admin. Vide : routes /admin désactivées (jamais ouvertes sans clé).
    admin_api_key: str = ""
    # Journal des prédictions : SQLite en local, Postgres (Neon) en production.
    database_url: str = DEFAULT_DATABASE_URL
    # Limite par client (clé d'API, sinon adresse IP), syntaxe de la bibliothèque `limits`.
    rate_limit: str = "60/minute"
    # Origines autorisées par CORS (navigateur), séparées par des virgules ; "*" : toutes.
    cors_origins: str = "*"
    # Nombre maximal de biens par requête /predict/batch.
    batch_max_size: int = 1000
    log_level: str = "INFO"
    # Commit déployé, affiché par /health : le CD attend d'y voir le commit qu'il a déployé.
    # GIT_COMMIT : argument de construction de l'image (vide si non fourni) ;
    # RENDER_GIT_COMMIT : fourni par Render au démarrage du service.
    git_commit: str = ""
    render_git_commit: str = ""

    @field_validator("database_url")
    @classmethod
    def default_when_empty(cls, value: str) -> str:
        return value or DEFAULT_DATABASE_URL  # « DATABASE_URL= » vide dans .env

    @property
    def deployed_commit(self) -> str | None:
        return self.git_commit or self.render_git_commit or None

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
