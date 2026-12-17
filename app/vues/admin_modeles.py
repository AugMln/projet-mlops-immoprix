"""Admin · Modèles : modèle en production, comparaison des runs MLflow, Model Registry."""

import altair as alt
import pandas as pd
import streamlit as st
from common import get_client, get_settings, show_api_error

from immoprix.ui.client import ApiError
from immoprix.ui.models import load_models

st.title("Modèles")


@st.cache_data(ttl=60, show_spinner="Lecture de MLflow…")
def models_view(uri: str):
    return load_models(uri)


st.subheader("En production")
try:
    info = get_client().model_info()
    m = info["metrics"]
    c = st.columns(5)
    c[0].metric(f"Version servie ({info['alias']})", f"v{info['model_version']}")
    c[1].metric("Famille", info["model_family"])
    c[2].metric("RMSE test", f"{m['test_rmse'] * 100:.1f} K$")
    c[3].metric("R² test", f"{m['test_r2']:.3f}")
    c[4].metric("Couverture fourchette", f"{m['test_interval_coverage']:.1%}")
    st.caption(
        f"Exporté le {info['exported_at']} · run MLflow {info['run_id']} · "
        f"fourchette à {info['interval']['confidence']:.0%} (± {info['interval']['quantile']:.0%} "
        "du prix estimé)"
    )
except ApiError as exc:
    show_api_error(exc)

settings = get_settings()
view = models_view(settings.mlflow_tracking_uri)
st.subheader("Comparaison des modèles")
st.caption(
    f"Source : {view.source}"
    + (
        f" — interface MLflow : {settings.mlflow_tracking_uri}"
        if view.source.startswith("MLflow")
        else " — serveur MLflow non joignable (`make mlflow-server` pour les données en direct)"
    )
)
if not view.runs.empty:
    runs = view.runs.assign(rmse_k=view.runs["test_rmse"] * 100)
    st.altair_chart(
        alt.Chart(runs)
        .mark_bar()
        .encode(
            x=alt.X("rmse_k:Q", title="RMSE sur le test (K$) — plus petit = meilleur"),
            y=alt.Y("run:N", sort="x", title=None, axis=alt.Axis(labelLimit=250)),
            color=alt.Color(
                "étape:N",
                scale=alt.Scale(domain=["tuning", "baseline"], range=["#1f6feb", "#9aa4b2"]),
                legend=alt.Legend(title="Étape", orient="bottom"),
            ),
            tooltip=["run", "famille", "features", alt.Tooltip("rmse_k:Q", format=".1f")],
        )
        .properties(height=alt.Step(26)),
        width="stretch",
    )
    st.dataframe(
        view.runs.drop(columns="run_id").style.format(
            {c: "{:.4f}" for c in ["cv_rmse", "test_rmse", "test_mae", "test_r2"]}
            | {"test_interval_coverage": "{:.1%}"},
            na_rep="—",
        ),
        hide_index=True,
        width="stretch",
    )

st.subheader("Model Registry")
if view.versions.empty:
    st.info("Aucune version enregistrée.")
else:
    versions = view.versions.copy()
    if "créée le" in versions:
        versions["créée le"] = pd.to_datetime(versions["créée le"]).dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(versions, hide_index=True, width="stretch")
    st.caption(
        "Alias `champion` : version servie par l'API. `challenger` : candidate en attente "
        "de validation (réentraînement, Mission 6)."
    )
