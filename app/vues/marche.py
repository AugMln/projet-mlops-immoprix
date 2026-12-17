"""Explorer le marché : carte des prix réels par secteur, avec filtres."""

import altair as alt
import numpy as np
import pydeck as pdk
import streamlit as st
from common import get_market, usd

st.title("Explorer le marché")
st.caption(
    "Prix médians réels des secteurs du jeu de données (recensement de 1990, plafonnés à 500 K$)."
)
market = get_market()

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 1, 1])
    regions = c1.multiselect(
        "Régions", sorted(market["region"].unique()), placeholder="Toutes les régions"
    )
    price = c2.slider("Prix (K$)", 0, 500, (0, 500), step=10)
    income = c3.slider("Revenu médian (K$/an)", 0, 150, (0, 150), step=5)

view = market[
    market["price_usd"].between(price[0] * 1000, price[1] * 1000)
    & (market["MedInc"] * 10).between(*income)
]
if regions:
    view = view[view["region"].isin(regions)]
if view.empty:
    st.info("Aucun secteur ne correspond à ces filtres.")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Secteurs", f"{len(view):,}".replace(",", "\u202f"))
m2.metric("Prix médian", usd(view["price_usd"].median()))
m3.metric("Revenu médian", f"{view['MedInc'].median() * 10:.0f} K$/an")

# Couleur : du bleu (bon marché) au rouge (cher), sur l'échelle fixe 0–500 K$
t = np.clip(view["price_usd"].to_numpy() / 500_000, 0, 1)
points = view.assign(
    r=(40 + 215 * t).astype(int),
    g=(90 + 60 * (1 - abs(2 * t - 1))).astype(int),
    b=(220 * (1 - t)).astype(int),
    prix=view["price_usd"].map(usd),
    revenu=(view["MedInc"] * 10).round(0).astype(int),
)
st.pydeck_chart(
    pdk.Deck(
        layers=[
            pdk.Layer(
                "ScatterplotLayer",
                data=points,
                get_position=["Longitude", "Latitude"],
                get_fill_color=["r", "g", "b", 170],
                get_radius=900,
                radius_min_pixels=2,
                pickable=True,
            )
        ],
        initial_view_state=pdk.ViewState(
            latitude=float(view["Latitude"].mean()),
            longitude=float(view["Longitude"].mean()),
            zoom=5 if not regions else 7,
        ),
        tooltip={"text": "{prix}\nRevenu : {revenu} K$/an\n{region}"},
        map_style="light",
    ),
    height=520,
)
st.caption("Couleur : du bleu (moins de 100 K$) au rouge (500 K$).")

by_region = (
    view.groupby("region")
    .agg(
        secteurs=("price_usd", "size"),
        prix_median=("price_usd", "median"),
        revenu_median=("MedInc", "median"),
    )
    .sort_values("prix_median", ascending=False)
    .reset_index()
)
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Prix par région")
    st.altair_chart(
        alt.Chart(view.assign(prix_k=view["price_usd"] / 1000))
        .mark_boxplot(extent="min-max")
        .encode(
            x=alt.X("prix_k:Q", title="Prix médian du secteur (K$)"),
            y=alt.Y("region:N", title=None, sort=list(by_region["region"])),
        )
        .properties(height=230),
        width="stretch",
    )
with right:
    st.subheader("Synthèse")
    st.dataframe(
        by_region.assign(
            prix_median=by_region["prix_median"].map(usd),
            revenu_median=(by_region["revenu_median"] * 10).round(0).astype(int),
        ).rename(
            columns={
                "region": "Région",
                "secteurs": "Secteurs",
                "prix_median": "Prix médian",
                "revenu_median": "Revenu médian (K$/an)",
            }
        ),
        hide_index=True,
        width="stretch",
    )
