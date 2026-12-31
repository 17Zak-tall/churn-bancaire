"""Pilotage de la rétention client.
"""
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split


DONNEES = Path("data/churn.csv")
MODELE = Path("outputs/modele_churn.joblib")
COURBE = Path("figures/06_seuil.png")
SEED = 42
COUT_ACQUISITION, COUT_RETENTION, TAUX_SUCCES = 500, 100, 0.4
SEUIL_CONTACT = 0.46             

COULEURS = {"Priorité": "#d62728", "Vigilance": "#ff9f1c", "Stable": "#2ca02c"}
ICONES = {"Priorité": "🔴", "Vigilance": "🟠", "Stable": "🟢"}
ACTIONS = {
    "Priorité": "À contacter en premier",
    "Vigilance": "À contacter ensuite",
    "Stable": "Pas de contact",
}
LIBELLES = {"Age": "Âge", "NumOfProducts": "Nombre de produits",
            "IsActiveMember": "Activité", "Gender": "Genre", "Balance": "Solde",
            "Geography": "Pays", "EstimatedSalary": "Salaire estimé",
            "CreditScore": "Score de crédit", "Tenure": "Ancienneté",
            "HasCrCard": "Carte de crédit"}

st.set_page_config(page_title="Churn bancaire", layout="wide")


def euros(v):
    return f"{v:,.0f} €".replace(",", " ")


def clients_fictifs(n=2000):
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


@st.cache_resource(show_spinner="Chargement du modèle…")
def preparer(contenu):
    if contenu is None:
        X_test, y_test = clients_fictifs(), None
    else:
        df = pd.read_csv(BytesIO(contenu)).drop(columns=["RowNumber", "Surname"])
        X, y = df.drop(columns="Exited"), df["Exited"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=SEED
        )
    ids = X_test.pop("CustomerId")

    modele = joblib.load(MODELE)

    clients = X_test.copy()
    clients.insert(0, "CustomerId", ids)
    if y_test is not None:
        clients["parti"] = y_test
    clients["proba"] = modele.predict_proba(X_test)[:, 1]

    transforme = modele[:-1].transform(X_test)
    noms = [n.split("__")[1] for n in modele[:-1].get_feature_names_out()]
    valeurs = shap.TreeExplainer(modele[-1]).shap_values(transforme)
    if isinstance(valeurs, list):
        valeurs = valeurs[1]
    sv = pd.DataFrame(valeurs, columns=noms, index=X_test.index)
    sv["Geography"] = sv.filter(like="Geography_").sum(axis=1)
    sv = sv.drop(columns=[c for c in sv if c.startswith("Geography_")])
    sv = sv.rename(columns={"Gender_Male": "Gender"})
    return clients, sv


if not MODELE.exists():
    st.error(f"Modèle introuvable : {MODELE}")
    st.stop()


if DONNEES.exists():
    contenu = DONNEES.read_bytes()
else:
    with st.sidebar.expander("Utiliser les vraies données (facultatif)"):
        st.markdown("Fichier [Churn Modelling](https://www.kaggle.com/datasets/"
                    "shrutimechlearn/churn-modelling)")
        fichier = st.file_uploader("Fichier CSV", type="csv")
    contenu = fichier.getvalue() if fichier else None

DEMO = contenu is None
clients, sv = preparer(contenu)
clients = clients.copy()


def reinitialiser_seuil():
    st.session_state["seuil_priorite"] = 70


st.session_state.setdefault("seuil_priorite", 70)
st.sidebar.header("Réglages")
haut = st.sidebar.slider(
    "Seuil de priorité (rouge) (%)", 46, 95, key="seuil_priorite",
    help="Répartit les clients contactés entre rouge et orange. "
         "Ne change ni la liste de contact ni le gain total.",
) / 100
st.sidebar.button("Revenir à 70 %", on_click=reinitialiser_seuil,
                  width="stretch")
st.sidebar.caption(f"Seuil de contact (fixe) : {SEUIL_CONTACT:.0%}")


clients["groupe"] = "Stable"
clients.loc[clients["proba"] >= SEUIL_CONTACT, "groupe"] = "Vigilance"
clients.loc[clients["proba"] >= haut, "groupe"] = "Priorité"


clients["contacter"] = clients["proba"] >= SEUIL_CONTACT


gain = clients["proba"] * TAUX_SUCCES * COUT_ACQUISITION - COUT_RETENTION
clients["gain_espere"] = gain.where(clients["contacter"], 0)


st.title("Pilotage de la rétention client")
if DEMO:
    st.caption("Mode démo · clients simulés")
portefeuille, fiche, performance = st.tabs(
    ["Vue portefeuille", "Fiche client", "Performance"]
)

with portefeuille:
    resume = (
        clients.groupby("groupe")
        .agg(clients=("proba", "size"), gain=("gain_espere", "sum"))
        .reindex(list(COULEURS), fill_value=0)
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Clients analysés" if DEMO else "Clients analysés (jeu de test)",
              len(clients))
    k2.metric("Clients à contacter", int(clients["contacter"].sum()))
    k3.metric("Gain espéré total", euros(clients["gain_espere"].sum()),
              help="Calculé avec les probabilités du modèle et un taux de "
                   "succès supposé de 40 %.")

    for col, (nom, r) in zip(st.columns(3), resume.iterrows()):
        with col.container(border=True):
            st.subheader(f"{ICONES[nom]} {nom}")
            st.metric("Clients", int(r["clients"]))
            st.metric("Gain espéré", euros(r["gain"]))

    barre = go.Figure()
    for nom, r in resume.iterrows():
        part = r["clients"] / len(clients)
        barre.add_bar(y=["Clients"], x=[part], name=nom, orientation="h",
                      marker_color=COULEURS[nom], text=f"{part:.0%}",
                      textposition="inside")
    barre.update_layout(barmode="stack", height=170, xaxis_tickformat=".0%",
                        margin=dict(l=0, r=0, t=10, b=0),
                        legend=dict(orientation="h"))
    st.plotly_chart(barre)

    st.subheader("Liste de contact, par risque décroissant")
    liste = clients[clients["contacter"]].sort_values("proba", ascending=False)
    tableau = liste[["CustomerId", "groupe", "proba", "gain_espere"]]
    st.dataframe(
        tableau.assign(proba=tableau["proba"] * 100),
        hide_index=True, width="stretch",
        column_config={
            "CustomerId": st.column_config.NumberColumn("Client", format="%d"),
            "groupe": "Groupe",
            "proba": st.column_config.ProgressColumn(
                "Risque de départ", format="%.0f%%", min_value=0, max_value=100),
            "gain_espere": st.column_config.NumberColumn(
                "Gain espéré", format="%.0f €"),
        },
    )
    st.download_button("Télécharger (CSV)", tableau.to_csv(index=False),
                       "liste_contact.csv", "text/csv")

with fiche:
    ordre = clients.sort_values("proba", ascending=False)["CustomerId"]
    choix = st.selectbox("Identifiant client (tape pour chercher)", ordre)
    index = clients.index[clients["CustomerId"] == choix][0]
    c = clients.loc[index]
    nom = c["groupe"]

    alerte = {"Priorité": st.error, "Vigilance": st.warning, "Stable": st.success}[nom]
    alerte(f"{ICONES[nom]} {nom} : probabilité de départ {c['proba']:.0%}")
    f1, f2, f3 = st.columns(3)
    f1.metric("Probabilité de départ", f"{c['proba']:.0%}")
    f2.metric("Gain espéré du contact",
              euros(c["gain_espere"]) if c["contacter"] else "-")
    f3.metric("Action", ACTIONS[nom])

    st.subheader("Ce qui augmente le plus son risque")
    raisons = sv.loc[index]
    top = raisons[raisons > 0].nlargest(3)
    if top.empty:
        st.write("Aucun facteur n'augmente son risque.")
    for variable in top.index:
        valeur = c[variable]
        if variable in ("IsActiveMember", "HasCrCard"):
            valeur = "oui" if valeur == 1 else "non"
        elif variable in ("Balance", "EstimatedSalary"):
            valeur = euros(valeur)
        st.write(f"- **{LIBELLES[variable]}** : {valeur}")

with performance:
    if DEMO:
        st.caption("Mode démo · clients simulés")
        st.subheader("Résultats réels sur le jeu de test (2 000 clients)")
        officiels = {"AUC-ROC": "0.872", "AUC-PR": "0.725",
                     "Précision": "76.0%", "Rappel": "53.6%",
                     "Clients contactés": "287", "Départs ciblés": "218 / 407",
                     "Gain sur le test": "14 900 €"}
        colonnes = st.columns(4)
        for i, (libelle, valeur) in enumerate(officiels.items()):
            colonnes[i % 4].metric(libelle, valeur)
        if COURBE.exists():
            st.subheader("Choix du seuil de contact")
            st.image(str(COURBE))
    else:
        reel = clients["parti"]

        def gain_reel(seuil):
            contact = clients["proba"] >= seuil
            touches = int((contact & (reel == 1)).sum())
            return (TAUX_SUCCES * COUT_ACQUISITION * touches
                    - COUT_RETENTION * int(contact.sum()))

        predit = clients["contacter"].astype(int)
        st.subheader("Qualité du modèle")
        qualite = {
            "AUC-ROC": f"{roc_auc_score(reel, clients['proba']):.3f}",
            "AUC-PR": f"{average_precision_score(reel, clients['proba']):.3f}",
            "Précision": f"{precision_score(reel, predit):.1%}",
            "Rappel": f"{recall_score(reel, predit):.1%}",
        }
        for col, (libelle, valeur) in zip(st.columns(4), qualite.items()):
            col.metric(libelle, valeur)

        st.subheader("Impact de la campagne")
        p1, p2, p3 = st.columns(3)
        p1.metric("Clients contactés", int(predit.sum()))
        p2.metric("Départs ciblés", f"{int((predit & reel).sum())} / {int(reel.sum())}")
        p3.metric("Gain sur le test", euros(gain_reel(SEUIL_CONTACT)))

        st.subheader("Gain selon le seuil de contact")
        seuils = [i / 100 for i in range(5, 96)]
        courbe = go.Figure(go.Scatter(x=seuils, y=[gain_reel(x) for x in seuils],
                                      line=dict(width=3)))
        courbe.add_vline(x=SEUIL_CONTACT, line_dash="dash", line_color="#d62728",
                         annotation_text=f"seuil retenu : {SEUIL_CONTACT:.0%}")
        courbe.update_layout(height=350, xaxis_tickformat=".0%",
                             xaxis_title="Seuil de contact", yaxis_title="Gain (€)",
                             margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(courbe)