import streamlit as st
from common import api_health, get_settings

st.title("ImmoPrix")
st.subheader("L'estimation des prix immobiliers en Californie, expliquée")

st.markdown(
    """
ImmoPrix estime le **prix médian des logements d'un secteur** (îlot de recensement) à partir de
huit caractéristiques : revenu des ménages, âge et taille des logements, population et
emplacement. Chaque estimation est accompagnée :

- d'une **fourchette** qui contient le vrai prix dans **9 cas sur 10** ;
- d'une **explication** : ce qui fait monter ou baisser le prix (revenu, emplacement…) ;
- de **biens comparables** : les secteurs les plus proches, avec leur prix réel.
"""
)

col1, col2, col3 = st.columns(3)
col1.page_link("vues/estimer.py", label="Estimer un bien", icon=":material/sell:")
col1.caption("Placer le bien sur la carte, décrire le secteur, obtenir le prix et son explication.")
col2.page_link("vues/lot.py", label="Estimation par lot", icon=":material/upload_file:")
col2.caption("Importer un fichier CSV de biens et télécharger les estimations.")
col3.page_link("vues/marche.py", label="Explorer le marché", icon=":material/map:")
col3.caption("Carte des prix par secteur, filtres par région, prix et revenu.")

st.divider()
health = api_health()
if health:
    st.caption(
        f"Modèle en service : version {health['model_version']} ({health['model_family']}). "
        f"Données : recensement californien de 1990, prix médians plafonnés à 500 K$."
    )
else:
    st.warning(
        f"L'API d'estimation ({get_settings().api_url}) ne répond pas. "
        "En local : lancer `make api`, ou vérifier API_URL dans le fichier .env."
    )
