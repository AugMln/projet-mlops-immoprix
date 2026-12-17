"""Admin · Drift : dernier rapport Evidently (produit par `make drift`, Mission 6)."""

import json

import streamlit as st
import streamlit.components.v1 as components

from immoprix.config import REPORTS_DIR

DRIFT_DIR = REPORTS_DIR / "drift"

st.title("Drift des données")
reports = sorted(DRIFT_DIR.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
if not reports:
    st.info(
        "Aucun rapport de drift pour l'instant. Le suivi du drift (Evidently) arrive avec la "
        "Mission 6 : `make drift` comparera les données d'entraînement au journal des "
        "prédictions et déposera son rapport dans `reports/drift/`.",
        icon=":material/info:",
    )
    st.stop()

summary_path = DRIFT_DIR / "summary.json"
if summary_path.exists():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("drift_detected"):
        st.error(
            f"Alerte : drift détecté — {summary.get('message', '')}", icon=":material/warning:"
        )
    else:
        st.success(f"Pas de drift — {summary.get('message', '')}", icon=":material/check_circle:")

choice = st.selectbox("Rapport", reports, format_func=lambda p: p.name)
components.html(choice.read_text(encoding="utf-8"), height=1000, scrolling=True)
