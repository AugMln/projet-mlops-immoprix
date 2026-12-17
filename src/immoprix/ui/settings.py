"""Réglages de l'interface Streamlit (variables d'environnement ou `.env`)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class UISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API appelée : locale (`make api`), Docker (http://api:8000) ou Render
    api_url: str = "http://127.0.0.1:8000"
    api_key: str = ""
    # Section Admin affichée seulement si cette clé est définie
    admin_api_key: str = ""
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"

    @property
    def admin_enabled(self) -> bool:
        return bool(self.admin_api_key)
