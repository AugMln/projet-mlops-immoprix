"""Admin · Drift : analyses Evidently du trafic de production (`make drift`, Mission 6)."""

import streamlit as st
import streamlit.components.v1 as components

from immoprix.ui.drift import list_analyses

st.title("Drift et performance")
analyses = list_analyses()
if not analyses:
    st.info(
        "Aucune analyse pour l'instant. `make drift` analyse les 7 derniers jours du journal "
        "des prédictions ; `make simulate SCENARIO=…` puis `make drift-scenarios` produisent "
        "les analyses du trafic simulé.",
        icon=":material/info:",
    )
    st.stop()

analysis = st.selectbox(
    "Analyse",
    analyses,
    format_func=lambda a: f"{a.name} ({a.summary.get('created_at', '?')[:16].replace('T', ' ')})",
)
summary = analysis.summary
status = summary.get("status")
if status == "alerte":
    st.error(summary["message"], icon=":material/warning:")
elif status == "ok":
    st.success(summary["message"], icon=":material/check_circle:")
else:
    st.warning(summary.get("message", "Analyse incomplète"), icon=":material/hourglass_empty:")

drift, perf = summary.get("data_drift"), summary.get("performance")
cols = st.columns(4)
cols[0].metric("Estimations analysées", f"{summary.get('rows', 0):,}".replace(",", " "))
cols[1].metric("Vrais prix connus", f"{summary.get('labeled_rows', 0):,}".replace(",", " "))
if drift:
    cols[2].metric(
        "Features en drift", f"{len(drift['drifted_features'])} / {len(drift['scores'])}"
    )
if perf:
    cols[3].metric(
        "RMSE",
        f"{perf['rmse']:.3f}",
        f"{perf['rmse_increase']:+.0%} vs référence",
        delta_color="inverse",
        help=f"Référence : {perf['reference']['rmse']:.3f}. Fourchette à 90 % : "
        f"{perf['interval_coverage']:.0%} des vrais prix dedans.",
    )

if drift:
    st.subheader("Distance de chaque feature à la référence")
    st.caption(
        f"{drift['method']} entre le trafic analysé et la référence (moitié du jeu de "
        f"test) ; drift au-delà de {drift['feature_threshold']}."
    )
    st.dataframe(
        analysis.feature_table(),
        hide_index=True,
        column_config={
            "distance": st.column_config.ProgressColumn(
                "distance", format="%.3f", min_value=0, max_value=1.5
            )
        },
    )

reports = analysis.reports
if reports:
    tabs = st.tabs(list(reports))
    for tab, path in zip(tabs, reports.values(), strict=True):
        with tab:
            components.html(path.read_text(encoding="utf-8"), height=900, scrolling=True)
elif drift:
    st.caption("Rapports Evidently absents (non versionnés) : relancer `make drift`.")
