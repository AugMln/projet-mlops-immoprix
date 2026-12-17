"""Estimer un bien : emplacement sur la carte, description du secteur, prix expliqué."""

import altair as alt
import folium
import pandas as pd
import streamlit as st
from common import get_client, get_comparables, k_usd, show_api_error, usd
from streamlit_folium import st_folium

from immoprix.config import FEATURE_BOUNDS
from immoprix.ui.client import ApiError

LAT_BOUNDS, LON_BOUNDS = FEATURE_BOUNDS["Latitude"], FEATURE_BOUNDS["Longitude"]
DEFAULTS = {  # un secteur de Berkeley (première ligne du jeu de données)
    "lat": 37.88,
    "lon": -122.23,
    "income_k": 83.0,
    "age": 41,
    "rooms": 7.0,
    "bedrooms": 1.0,
    "population": 322,
    "occupants": 2.6,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

st.title("Estimer un bien")
st.caption(
    "Cliquez sur la carte pour placer le bien, décrivez le secteur, puis lancez l'estimation."
)

result = st.session_state.get("result")
col_map, col_form = st.columns([3, 2], gap="large")

with col_map:
    fmap = folium.Map(
        location=[st.session_state.lat, st.session_state.lon],
        zoom_start=10,
        tiles="OpenStreetMap",
    )
    folium.Marker(
        [st.session_state.lat, st.session_state.lon],
        tooltip="Bien à estimer",
        icon=folium.Icon(color="red", icon="home"),
    ).add_to(fmap)
    if result:
        for _, row in result["comparables"].iterrows():
            folium.CircleMarker(
                [row["Latitude"], row["Longitude"]],
                radius=7,
                color="#1f6feb",
                fill=True,
                fill_opacity=0.7,
                tooltip=f"Comparable : {usd(row['price_usd'])} (à {row['distance_km']} km)",
            ).add_to(fmap)
    clicked = st_folium(
        fmap, height=480, use_container_width=True, returned_objects=["last_clicked"], key="carte"
    )
    point = (clicked or {}).get("last_clicked")
    if point and (point["lat"], point["lng"]) != st.session_state.get("last_click"):
        st.session_state.last_click = (point["lat"], point["lng"])
        st.session_state.lat = round(min(max(point["lat"], LAT_BOUNDS[0]), LAT_BOUNDS[1]), 4)
        st.session_state.lon = round(min(max(point["lng"], LON_BOUNDS[0]), LON_BOUNDS[1]), 4)
        st.session_state.pop("result", None)  # l'estimation précédente ne correspond plus
        st.rerun()
    if result:
        st.caption("Marqueur rouge : le bien. Points bleus : les secteurs comparables.")

with col_form:
    with st.form("bien"):
        c1, c2 = st.columns(2)
        c1.number_input("Latitude", *LAT_BOUNDS, key="lat", format="%.4f", step=0.01)
        c2.number_input("Longitude", *LON_BOUNDS, key="lon", format="%.4f", step=0.01)
        st.number_input(
            "Revenu médian des ménages (K$ par an)",
            5.0,
            200.0,
            key="income_k",
            step=1.0,
            format="%.0f",
        )
        c1, c2 = st.columns(2)
        c1.number_input("Âge médian des logements (ans)", 1, 100, key="age")
        c2.number_input("Habitants du secteur", 3, 40_000, key="population", step=50)
        c1, c2 = st.columns(2)
        c1.number_input("Pièces par logement", 1.0, 30.0, key="rooms", step=0.1, format="%.1f")
        c2.number_input("Chambres par logement", 0.5, 10.0, key="bedrooms", step=0.1, format="%.1f")
        st.number_input(
            "Occupants par logement", 0.5, 15.0, key="occupants", step=0.1, format="%.1f"
        )
        submitted = st.form_submit_button("Estimer le prix", type="primary", width="stretch")

if submitted:
    features = {
        "MedInc": st.session_state.income_k / 10,  # le modèle attend des dizaines de K$
        "HouseAge": float(st.session_state.age),
        "AveRooms": st.session_state.rooms,
        "AveBedrms": st.session_state.bedrooms,
        "Population": float(st.session_state.population),
        "AveOccup": st.session_state.occupants,
        "Latitude": st.session_state.lat,
        "Longitude": st.session_state.lon,
    }
    try:
        with st.spinner("Estimation en cours…"):
            explanation = get_client().explain(features)
        st.session_state.result = {
            "explanation": explanation,
            "comparables": get_comparables().find(features, k=10),
        }
        st.rerun()  # redessine la carte avec les comparables
    except ApiError as exc:
        show_api_error(exc)

if result:
    exp = result["explanation"]
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Prix estimé", usd(exp["price_usd"]))
    m2.metric(
        "Fourchette à 90 %",
        f"{k_usd(exp['interval']['lower_usd'])} – {k_usd(exp['interval']['upper_usd'])}",
    )
    comps = result["comparables"]
    m3.metric(
        "Prix médian des 10 comparables",
        usd(comps["price_usd"].median()),
        # signe ASCII : Streamlit en déduit le sens de la flèche
        delta=f"{(comps['price_usd'].median() - exp['price_usd']) / 1000:+.0f} K$",
        delta_color="off",
        help="Écart entre les prix réels des secteurs comparables et l'estimation.",
    )
    for warning in exp["warnings"]:
        st.warning(warning, icon=":material/warning:")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Pourquoi ce prix ?")
        contrib = pd.DataFrame(exp["contributions"])
        contrib["K$"] = contrib["contribution_usd"] / 1000
        contrib["sens"] = contrib["K$"].map(lambda v: "fait monter" if v >= 0 else "fait baisser")
        chart = (
            alt.Chart(contrib)
            .mark_bar()
            .encode(
                x=alt.X("K$:Q", title="Effet sur le prix (K$)"),
                y=alt.Y("theme:N", sort=None, title=None, axis=alt.Axis(labelLimit=250)),
                color=alt.Color(
                    "sens:N",
                    scale=alt.Scale(
                        domain=["fait monter", "fait baisser"], range=["#2e7d32", "#c62828"]
                    ),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=["theme", alt.Tooltip("K$:Q", format="+.0f"), "sentence"],
            )
            .properties(height=alt.Step(30))
        )
        st.altair_chart(chart, width="stretch")
        st.markdown(
            f"Point de départ : le prix moyen du marché, **{k_usd(exp['base_price_usd'])}**. "
            "Chaque élément du secteur le fait monter ou baisser :"
        )
        st.markdown("\n".join(f"- {c['sentence']}" for c in exp["contributions"]))
        st.caption(
            f"Estimation : {k_usd(exp['base_price_usd'])} "
            + " ".join(k_usd(c["contribution_usd"], signed=True) for c in exp["contributions"])
            + f" = {k_usd(exp['price_usd'])} (valeurs SHAP, arrondies)."
        )
    with right:
        st.subheader("Biens comparables")
        table = pd.DataFrame(
            {
                "Prix réel": comps["price_usd"].map(usd),
                "Distance": comps["distance_km"].map(lambda d: f"{d:.1f} km"),
                "Revenu (K$/an)": (comps["MedInc"] * 10).round(0).astype(int),
                "Âge": comps["HouseAge"].astype(int),
                "Pièces": comps["AveRooms"].round(1),
                "Région": comps["region"],
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            "Secteurs du jeu de données les plus proches par l'emplacement et le profil "
            "(revenu, âge, taille, occupation), avec leur prix médian réel."
        )
    st.caption(f"Modèle v{exp['model_version']} · requête {exp['request_id']}")
