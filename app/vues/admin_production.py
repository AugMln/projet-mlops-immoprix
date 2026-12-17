"""Admin · Production : historique des prédictions servies par l'API (journal)."""

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st
from common import get_client, show_api_error, usd

from immoprix.ui.client import ApiError

st.title("Production")
MAX_ROWS = 5000


@st.cache_data(ttl=30, show_spinner="Lecture du journal des prédictions…")
def load_log() -> pd.DataFrame:
    log = pd.DataFrame(get_client().predictions_log(max_rows=MAX_ROWS))
    if not log.empty:
        log["created_at"] = pd.to_datetime(log["created_at"], utc=True)
        log["prix_usd"] = log["prediction"] * 100_000
    return log


if st.button("Actualiser", icon=":material/refresh:"):
    load_log.clear()
try:
    log = load_log()
except ApiError as exc:
    show_api_error(exc)
    st.stop()
if log.empty:
    st.info("Aucune prédiction enregistrée pour l'instant.")
    st.stop()

st.caption(
    f"{len(log)} prédictions les plus récentes"
    + (f" (limite {MAX_ROWS})" if len(log) == MAX_ROWS else "")
    + f", du {log['created_at'].min():%Y-%m-%d %H:%M}"
    + f" au {log['created_at'].max():%Y-%m-%d %H:%M} (UTC)."
)
c = st.columns(5)
c[0].metric("Prédictions", len(log))
c[1].metric("Requêtes", log["request_id"].nunique())
c[2].metric("Latence médiane", f"{log['latency_ms'].median():.0f} ms")
c[3].metric("Latence p95", f"{log['latency_ms'].quantile(0.95):.0f} ms")
c[4].metric("Prix médian estimé", usd(log["prix_usd"].median()))
st.caption("Latence : temps de calcul par bien dans l'API (hors réseau).")

span = log["created_at"].max() - log["created_at"].min()
# En secondes : pd.Timedelta(days=…) émet un avertissement avec NumPy 2.5
freq, unit = ("h", "heure") if span.total_seconds() <= 3 * 86_400 else ("D", "jour")
volume = (
    log.assign(periode=log["created_at"].dt.floor(freq).dt.tz_localize(None))
    .groupby(["periode", "endpoint"])
    .size()
    .rename("prédictions")
    .reset_index()
)
left, right = st.columns(2, gap="large")
with left:
    st.subheader(f"Volume par {unit}")
    st.altair_chart(
        alt.Chart(volume)
        .mark_bar()
        .encode(
            x=alt.X("periode:T", title=None),
            y=alt.Y("prédictions:Q"),
            color=alt.Color("endpoint:N", legend=alt.Legend(orient="bottom", title=None)),
        )
        .properties(height=250),
        width="stretch",
    )
with right:
    st.subheader("Prix estimés")
    st.altair_chart(
        alt.Chart(log.assign(prix_k=log["prix_usd"] / 1000))
        .mark_bar()
        .encode(
            x=alt.X("prix_k:Q", bin=alt.Bin(maxbins=30), title="Prix estimé (K$)"),
            y=alt.Y("count():Q", title="Prédictions"),
        )
        .properties(height=250),
        width="stretch",
    )

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Biens estimés")
    st.pydeck_chart(
        pdk.Deck(
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=log[["Latitude", "Longitude"]],
                    get_position=["Longitude", "Latitude"],
                    get_fill_color=[31, 111, 235, 160],
                    get_radius=1500,
                    radius_min_pixels=3,
                )
            ],
            initial_view_state=pdk.ViewState(latitude=36.8, longitude=-119.5, zoom=4.6),
            map_style="light",
        ),
        height=320,
    )
with right:
    st.subheader("Par version du modèle")
    st.dataframe(
        log.groupby("model_version")
        .agg(
            prédictions=("id", "size"),
            latence_médiane_ms=("latency_ms", "median"),
            prix_médian=("prix_usd", "median"),
        )
        .assign(prix_médian=lambda d: d["prix_médian"].map(usd))
        .round(1),
        width="stretch",
    )

st.subheader("Dernières prédictions")
st.dataframe(
    log.head(50).drop(columns=["prediction", "lower", "upper"]),
    hide_index=True,
    width="stretch",
)
