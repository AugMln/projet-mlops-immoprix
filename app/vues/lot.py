"""Estimation par lot : import CSV → contrôle → estimations → CSV enrichi à télécharger."""

import altair as alt
import streamlit as st
from common import get_client, show_api_error, usd

from immoprix.config import FEATURES
from immoprix.ui.batch import TEMPLATE, check, enrich, read_csv, to_csv_bytes
from immoprix.ui.client import ApiError

st.title("Estimation par lot")
st.markdown(
    "Importez un fichier CSV avec une ligne par secteur et ces 8 colonnes : "
    + ", ".join(f"`{c}`" for c in FEATURES)
    + ". Séparateur virgule ou point-virgule (Excel). `MedInc` est en dizaines de K$ "
    "(3,5 = 35 K$ de revenu médian annuel)."
)
st.download_button(
    "Télécharger un modèle de fichier",
    to_csv_bytes(TEMPLATE),
    file_name="modele_immoprix.csv",
    mime="text/csv",
    icon=":material/download:",
)

uploaded = st.file_uploader("Fichier CSV", type=["csv"])
if uploaded is None:
    st.stop()

try:
    data = read_csv(uploaded.getvalue())
except Exception as exc:  # fichier illisible : message clair plutôt qu'une trace
    st.error(f"Fichier illisible : {exc}")
    st.stop()

checked = check(data)
if checked.missing_columns:
    st.error("Colonnes manquantes : " + ", ".join(checked.missing_columns))
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Lignes", len(data))
c2.metric("Lignes valides", len(checked.valid_rows))
c3.metric("Lignes en erreur", len(checked.errors))
if checked.errors:
    with st.expander(
        f"Détail des {len(checked.errors)} erreurs", expanded=len(checked.errors) <= 10
    ):
        st.dataframe(
            [{"ligne": pos + 2, "motif": msg} for pos, msg in checked.errors.items()],
            hide_index=True,
            width="stretch",
        )
        st.caption("Numéro de ligne dans le fichier (la ligne 1 est l'en-tête).")
if not checked.valid_rows:
    st.stop()

if st.button(
    f"Estimer les {len(checked.valid_rows)} biens valides", type="primary", icon=":material/sell:"
):
    try:
        with st.spinner("Estimation en cours…"):
            st.session_state.batch_result = enrich(checked, get_client().predict_batch)
            st.session_state.batch_name = uploaded.name
    except ApiError as exc:
        show_api_error(exc)

result = st.session_state.get("batch_result")
if result is not None and st.session_state.get("batch_name") == uploaded.name:
    done = result[result["statut"] == "estimé"]
    st.success(
        f"{len(done)} biens estimés · prix médian {usd(done['prix_estime_usd'].median())}",
        icon=":material/check_circle:",
    )
    flagged = (done["points_attention"] != "").sum()
    if flagged:
        st.warning(f"{flagged} estimations ont un point d'attention (colonne points_attention).")
    st.download_button(
        "Télécharger le CSV enrichi",
        to_csv_bytes(result),
        file_name=uploaded.name.removesuffix(".csv") + "_estimations.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )
    st.altair_chart(
        alt.Chart(done.assign(prix_k=done["prix_estime_usd"].astype(float) / 1000))
        .mark_bar()
        .encode(
            x=alt.X("prix_k:Q", bin=alt.Bin(maxbins=30), title="Prix estimé (K$)"),
            y=alt.Y("count():Q", title="Biens"),
        )
        .properties(height=220),
        width="stretch",
    )
    st.dataframe(result, hide_index=True, width="stretch")
