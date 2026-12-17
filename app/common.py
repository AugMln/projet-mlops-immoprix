"""Ressources partagées par les pages : réglages, client de l'API, données de marché, formats."""

import streamlit as st

from immoprix.ui.client import ApiClient, ApiError
from immoprix.ui.market import Comparables, load_market
from immoprix.ui.settings import UISettings


@st.cache_resource
def get_settings() -> UISettings:
    return UISettings()


@st.cache_resource
def get_client() -> ApiClient:
    s = get_settings()
    return ApiClient(s.api_url, s.api_key, s.admin_api_key)


@st.cache_data(show_spinner="Chargement des données de marché…")
def get_market():
    return load_market()


@st.cache_resource(show_spinner="Préparation des biens comparables…")
def get_comparables() -> Comparables:
    return Comparables(get_market())


@st.cache_data(ttl=60, show_spinner=False)
def api_health() -> dict | None:
    try:
        return get_client().health()
    except ApiError:
        return None


def usd(value: float) -> str:
    return f"{value:,.0f} $".replace(",", "\u202f")


def k_usd(value: float, signed: bool = False) -> str:
    text = f"{value / 1000:+,.0f} K$" if signed else f"{value / 1000:,.0f} K$"
    return text.replace(",", "\u202f").replace("-", "−")


def api_status_sidebar() -> None:
    settings = get_settings()
    with st.sidebar:
        health = api_health()
        if health:
            st.success(
                f"API connectée · modèle v{health['model_version']}", icon=":material/check_circle:"
            )
        else:
            st.error("API injoignable", icon=":material/error:")
        st.caption(f"API : {settings.api_url}")


def show_api_error(exc: ApiError) -> None:
    st.error(str(exc), icon=":material/error:")
    for err in exc.errors:
        st.caption(f"• {err['field']} : {err['message']}")
