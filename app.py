"""Pilotage de la rétention client : application Streamlit du projet churn."""
import warnings
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", message="LightGBM binary classifier")

AUTEUR = "Zakaria Tall"
GITHUB = "https://github.com/17Zak-tall/churn-bancaire"

RACINE = Path(__file__).parent
DONNEES = RACINE / "data" / "churn.csv"          
MODELE = RACINE / "outputs" / "modele_churn.joblib"


SEED = 42
COUT_ACQUISITION, COUT_RETENTION, TAUX_SUCCES = 500, 100, 0.4
SEUIL_CONTACT = 0.46
SEUIL_PRIORITE = 70                             

COULEURS = {"Priorité": "#d62728", "Vigilance": "#ff9f1c", "Stable": "#2ca02c"}
ICONES = {"Priorité": "🔴", "Vigilance": "🟠", "Stable": "🟢"}
ACTIONS = {"Priorité": "à contacter en premier",
           "Vigilance": "à contacter ensuite",
           "Stable": "pas de contact"}
LIBELLES = {"Age": "Âge", "NumOfProducts": "Nombre de produits",
            "IsActiveMember": "Client actif", "Gender": "Genre",
            "Balance": "Solde", "Geography": "Pays",
            "EstimatedSalary": "Salaire estimé",
            "CreditScore": "Score de crédit", "Tenure": "Ancienneté",
            "HasCrCard": "Carte de crédit"}
TRADUCTIONS = {"France": "France", "Germany": "Allemagne", "Spain": "Espagne",
               "Female": "Femme", "Male": "Homme"}


def nombre(v):
    """1234567 -> '1 234 567' (espaces insécables)."""
    return f"{v:,.0f}".replace(",", "\u00a0")


def euros(v):
    return f"{nombre(v)}\u00a0€"


def pourcent(p):
    return f"{p * 100:.0f}\u00a0%"


def valeur_lisible(variable, valeur):
    if variable in ("IsActiveMember", "HasCrCard"):
        return "oui" if valeur == 1 else "non"
    if variable in ("Balance", "EstimatedSalary"):
        return euros(valeur)
    if variable == "Age":
        return f"{int(valeur)} ans"
    if variable == "Tenure":
        return f"{int(valeur)} an" + ("s" if valeur > 1 else "")
    return TRADUCTIONS.get(valeur, valeur)


def clients_simules(n=2000):
    g = np.random.default_rng(SEED)
    solde = np.clip(g.normal(120_000, 30_000, n), 0, 250_000)
    return pd.DataFrame({
        "CustomerId": np.arange(1, n + 1),
        "CreditScore": np.clip(g.normal(650, 95, n), 350, 850).astype(int),
        "Geography": g.choice(["France", "Germany", "Spain"], n, p=[0.5, 0.25, 0.25]),
        "Gender": g.choice(["Female", "Male"], n, p=[0.45, 0.55]),
        "Age": np.clip(g.normal(39, 11, n), 18, 85).astype(int),
        "Tenure": g.integers(0, 11, n),
        "Balance": np.where(g.random(n) < 0.35, 0, solde).round(2),
        "NumOfProducts": g.choice([1, 2, 3, 4], n, p=[0.50, 0.46, 0.03, 0.01]),
        "HasCrCard": (g.random(n) < 0.7).astype(int),
        "IsActiveMember": (g.random(n) < 0.5).astype(int),
        "EstimatedSalary": g.uniform(10_000, 200_000, n).round(2),
    })


@st.cache_data(show_spinner="Calcul des risques…")
def preparer(contenu):
    if contenu is None:
        X = clients_simules()
    else:
        df = pd.read_csv(BytesIO(contenu)).drop(columns=["RowNumber", "Surname"])
        y = df.pop("Exited")
        _, X, _, _ = train_test_split(df, y, test_size=0.2, stratify=y,
                                      random_state=SEED)
    ids = X.pop("CustomerId")

    modele = joblib.load(MODELE)
    clients = X.copy()
    clients.insert(0, "CustomerId", ids)
    clients["proba"] = modele.predict_proba(X)[:, 1]

    noms = [n.split("__")[1] for n in modele[:-1].get_feature_names_out()]
    valeurs = shap.TreeExplainer(modele[-1]).shap_values(modele[:-1].transform(X))
    if isinstance(valeurs, list):
        valeurs = valeurs[1]
    sv = pd.DataFrame(valeurs, columns=noms, index=X.index)
    pays = [c for c in sv if c.startswith("Geography_")]
    sv["Geography"] = sv[pays].sum(axis=1)
    sv = sv.drop(columns=pays).rename(columns={"Gender_Male": "Gender"})
    return clients, sv


st.set_page_config(page_title="Churn bancaire · Zakaria Tall", page_icon="🏦")

st.title("Pilotage de la rétention client")

st.markdown(f"**{AUTEUR}** · [Code et analyse sur GitHub]({GITHUB})")

if not MODELE.exists():
    st.error("Le modèle est introuvable dans le dossier outputs.")
    st.stop()

contenu = DONNEES.read_bytes() if DONNEES.exists() else None
clients, sv = preparer(contenu)
BASE = "clients simulés" if contenu is None else "clients du jeu de test"

liste_clients, fiche, resultats= st.tabs(
    ["Clients à contacter","Fiche client", "Résultats"]
)



    


with liste_clients:
    if contenu is None:
        st.info("Démonstration sur 2 000 profils inventés. Ces montants ne sont "
                "pas des résultats : ceux-ci sont dans l'onglet « Résultats ».")

    priorite = st.slider(
        "Priorité à partir de ce risque (%)", 50, 95, SEUIL_PRIORITE,
        help="Répartit les clients à contacter entre Priorité et Vigilance. "
             "Leur nombre total et le gain ne changent pas.",
    )

    clients["groupe"] = np.select(
        [clients["proba"] >= priorite / 100, clients["proba"] >= SEUIL_CONTACT],
        ["Priorité", "Vigilance"], default="Stable")
    contacter = clients["proba"] >= SEUIL_CONTACT
    gain = clients["proba"] * TAUX_SUCCES * COUT_ACQUISITION - COUT_RETENTION
    clients["gain_espere"] = gain.where(contacter, 0)

    a, b = st.columns(2)
    a.metric(f"À contacter, sur {nombre(len(clients))} {BASE}",
             nombre(contacter.sum()))
    b.metric("Gain espéré", euros(clients["gain_espere"].sum()))

    effectifs = clients["groupe"].value_counts().reindex(list(COULEURS), fill_value=0)
    bornes = {
        "Priorité": f"{priorite} % et plus",
        "Vigilance": f"de {pourcent(SEUIL_CONTACT)} à moins de {priorite}\u00a0%",
        "Stable": f"moins de {pourcent(SEUIL_CONTACT)}",
    }
    for col, (nom, n) in zip(st.columns(3), effectifs.items()):
        with col.container(border=True):
            st.metric(f"{ICONES[nom]} {nom}", nombre(n))
            st.caption(f"Risque : {bornes[nom]}")

    barre = go.Figure()
    for nom, n in effectifs.items():
        part = n / len(clients)
        barre.add_bar(y=[""], x=[part], orientation="h", name=nom,
                      marker_color=COULEURS[nom],
                      hovertemplate=f"{nom} : {pourcent(part)}<extra></extra>")
    barre.update_layout(barmode="stack", height=40, showlegend=False,
                        margin=dict(l=0, r=0, t=0, b=0))
    barre.update_xaxes(visible=False, range=[0, 1], fixedrange=True)
    barre.update_yaxes(visible=False, fixedrange=True)
    st.plotly_chart(barre, config={"displayModeBar": False})

    selection = clients[contacter].sort_values("proba", ascending=False)
    tableau = selection[["CustomerId", "groupe", "proba", "gain_espere"]].assign(
        proba=selection["proba"] * 100)
    st.dataframe(
        tableau, hide_index=True, width="stretch",
        column_config={
            "CustomerId": st.column_config.NumberColumn("Client", format="%d"),
            "groupe": "Groupe",
            "proba": st.column_config.ProgressColumn(
                "Risque", format="%.0f %%", min_value=0, max_value=100),
            "gain_espere": st.column_config.NumberColumn("Gain espéré",
                                                         format="%.0f €"),
        },
    )
    export = tableau.round({"proba": 1, "gain_espere": 1}).rename(columns={
        "CustomerId": "client", "proba": "risque_pct",
        "gain_espere": "gain_espere_eur"})
    st.download_button("Télécharger la liste (CSV)", export.to_csv(index=False),
                       "liste_contact.csv", "text/csv")




with resultats:
    st.subheader("Sur 2 000 clients jamais vus par le modèle")
    a, b, c = st.columns(3)
    a.metric("Clients à contacter", "287")
    b.metric("Départs repérés", "218 sur 407")
    c.metric("Gain estimé", euros(14_900))
    d, e, f = st.columns(3)
    d.metric("Précision", "76,0\u00a0%",
             help="Part des clients contactés qui allaient réellement partir.")
    e.metric("Rappel", "53,6\u00a0%",
             help="Part des départs que le modèle repère.")
    f.metric("AUC-ROC", "0,872",
             help="Capacité à classer un partant avant un client fidèle "
                  "(0,5 : hasard ; 1 : parfait).")
    st.caption(
        f"Hypothèses, non mesurées : remplacer un client coûte {COUT_ACQUISITION} €, "
        f"le contacter {COUT_RETENTION} €, et l'offre retient "
        f"{pourcent(TAUX_SUCCES)} des partants contactés."
    )

    st.subheader("Comparaison avec d'autres stratégies")
    st.table(pd.DataFrame(
        {"Clients contactés": ["0", nombre(2000), "260", "287"],
         "Gain": [euros(0), "−" + euros(118_600), euros(10_600), euros(14_900)]},
        index=["Ne contacter personne", "Contacter tout le monde",
               "Règle manuelle", "Modèle LightGBM"],
    ))

    st.caption("Règle manuelle : 45 ans et plus et inactif, ou 3 produits et plus.")

    st.subheader(f"Rentabilité du contact selon le seuil de risque")
    
    st.table(pd.DataFrame(
        {"Clients contactés": [nombre(1823), nombre(1121), nombre(1015)],
         "Gain": [euros(36_300), euros(54_100), euros(53_500)]},
        index=["29 % (meilleur F1)", "46 % (retenu)", "50 % (seuil théorique)"],
    ))


with fiche:
    ordre = clients.sort_values("proba", ascending=False)["CustomerId"]
    choix = st.selectbox(
        "Numéro de client", ordre,
        help="Classés du plus risqué au moins risqué. Tapez un numéro pour chercher.",
    )
    index = clients.index[clients["CustomerId"] == choix][0]
    client = clients.loc[index]
    nom = client["groupe"]

    alerte = {"Priorité": st.error, "Vigilance": st.warning, "Stable": st.success}
    alerte[nom](f"**{nom}** : {ACTIONS[nom]}", icon=ICONES[nom])

    a, b = st.columns(2)
    a.metric("Risque de départ", pourcent(client["proba"]))
    b.metric("Gain espéré du contact",
             euros(client["gain_espere"]) if client["proba"] >= SEUIL_CONTACT else "—")

    st.subheader("Ce qui augmente le plus son risque")
    raisons = sv.loc[index]
    principales = raisons[raisons > 0].nlargest(3)
    if principales.empty:
        st.write("Aucune caractéristique n'augmente son risque.")
    else:
        st.markdown("\n".join(
            f"- **{LIBELLES[v]}** : {valeur_lisible(v, client[v])}"
            for v in principales.index))
    