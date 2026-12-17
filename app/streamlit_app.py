"""Application ImmoPrix pour les agents immobiliers (Streamlit, multi-pages).

    uv run streamlit run app/streamlit_app.py      # ou : make ui

Deux sections dans le menu : « Agents » (estimer, lots CSV, marché) et « Admin » (modèles,
production, drift), affichée seulement si ADMIN_API_KEY est définie.
Toutes les estimations passent par l'API (API_URL), qui journalise chaque prédiction.
"""

import streamlit as st
from common import api_status_sidebar, get_settings

st.set_page_config(page_title="ImmoPrix", page_icon=":material/home_work:", layout="wide")

pages = {
    "Agents": [
        st.Page("vues/accueil.py", title="Accueil", icon=":material/home:", default=True),
        st.Page("vues/estimer.py", title="Estimer un bien", icon=":material/sell:"),
        st.Page("vues/lot.py", title="Estimation par lot", icon=":material/upload_file:"),
        st.Page("vues/marche.py", title="Explorer le marché", icon=":material/map:"),
    ]
}
if get_settings().admin_enabled:
    pages["Admin"] = [
        st.Page("vues/admin_modeles.py", title="Modèles", icon=":material/model_training:"),
        st.Page("vues/admin_production.py", title="Production", icon=":material/monitoring:"),
        st.Page("vues/admin_drift.py", title="Drift", icon=":material/trending_up:"),
    ]

navigation = st.navigation(pages)
api_status_sidebar()
navigation.run()
