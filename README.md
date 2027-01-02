# Prédiction du churn bancaire : qui contacter, et est-ce rentable ?

Une banque perd des clients. Ce projet estime le **risque de départ** de chaque client, puis décide **lesquels contacter** en fonction des coûts.

**[Tester l'application en ligne](https://churn-bancaire-zqeumalj5mhbeak9asnbdz.streamlit.app)**

La démo en ligne s'ouvre directement, avec des clients simulés. Les captures et les résultats ci-dessous proviennent du jeu de test.

## En bref

Sur 2 000 clients de test, jamais utilisés pour l'entraînement :

- **287 clients à contacter**, dont 218 allaient réellement partir (sur 407 départs) ;
- **14 900 € de gain estimé**, contre 10 600 € avec une règle manuelle ;
- AUC-ROC de **0,872**.

## Aperçu de l'application

### Vue portefeuille
![Indicateurs et groupes de risque](captures/streamlit1.png)

### Liste de contact
![Répartition des clients et liste classée par risque](captures/streamlit2.png)

### Fiche client
![Probabilité de départ et principaux facteurs d'un client](captures/streamlit3.png)

### Résultats
![Résultats sur le jeu de test et comparaison des stratégies](captures/streamlit4.png)

## Résultats

| Stratégie | Clients contactés | Coût total | Gain |
|---|---|---|---|
| Ne contacter personne | 0 | 203 500 € | 0 € |
| Contacter tout le monde | 2 000 | 322 100 € | −118 600 € |
| Règle manuelle | 260 | 192 900 € | 10 600 € |
| **Modèle LightGBM** | **287** | **188 600 €** | **14 900 €** |

- Le modèle réduit d'**environ 7 %** la facture liée aux départs, sous les hypothèses ci-dessous.
- AUC-PR : **0,725** (un classement au hasard donnerait environ 0,20).
- Rappel : **53,6 %** ; précision : **76,0 %**, au seuil de 0,46.

La règle manuelle (45 ans et plus et inactif, ou 3 produits et plus) est inspirée de l'exploration des données. La comparaison avec elle est indicative.

## Hypothèses économiques et seuil de contact

| Paramètre | Valeur |
|---|---|
| Remplacer un client perdu (`A`) | 500 € |
| Contacter un client avec une offre (`c`) | 100 € |
| Probabilité de retenir un futur partant contacté (`r`) | 40 % |

Ces valeurs sont **supposées**, pas mesurées. En théorie, un contact est rentable si le risque de départ `p` vérifie :

```
p × r × A ≥ c    →    p ≥ 0,50
```

Le seuil retenu est **0,46** : c'est celui qui maximise le gain en validation croisée sur l'entraînement (54 100 €, contre 53 500 € à 0,50). L'écart est faible. Le jeu de test n'a pas servi à choisir ce seuil.

Le résultat dépend fortement de `r` : à 20 % ou moins, la campagne n'est pas rentable.

## Ce que le modèle utilise

![Poids des variables](figures/08_shap_importance.png)

L'âge et le nombre de produits pèsent le plus, devant l'activité du client.

![Effet des variables](figures/09_shap_effets.png)

- Le risque prédit culmine entre 50 et 60 ans, surtout chez les clients inactifs.
- Détenir 2 produits est la situation la plus protectrice. Les clients à 3 ou 4 produits sont très à risque, mais peu nombreux.
- Ces valeurs SHAP décrivent le **modèle**, pas les causes réelles des départs.

## Démarche

1. Contrôle de la qualité et exploration des données
2. Découpage train/test stratifié (80 / 20)
3. Comparaison de modèles en validation croisée : référence aléatoire, régression logistique, forêt aléatoire, LightGBM
4. Réglage des hyperparamètres de LightGBM
5. Choix du seuil de contact à partir des coûts
6. Évaluation sur le test, calibration, interprétation et équité
7. Production de la liste des clients à contacter
8. Application Streamlit

## Équité

Le modèle utilise le genre et le pays : les femmes et les clients allemands sont plus souvent contactés. En validation croisée, retirer le genre ne change pas l'AUC-PR (0,706). Je recommande de l'exclure avant tout usage réel ; le modèle actuel le conserve encore.

## Limites

- Données synthétiques et sans date : pas d'horizon de prédiction ni de validation dans le temps.
- Le modèle prédit qui risque de partir, pas qui peut être retenu.

## Lancer le projet

Prérequis : Python 3.12 ou 3.13, sous Linux ou WSL.

```bash
git clone https://github.com/17Zak-tall/churn-bancaire.git
cd churn-bancaire
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

L'application démarre avec des clients simulés.

**Avec les données d'origine.** Télécharger [Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (licence non précisée, fichier non redistribué ici) et le placer dans `data/churn.csv`.

**Pour exécuter le notebook**, installer aussi :

```bash
pip install matplotlib seaborn scipy ipykernel
```

Ouvrir ensuite `churn_bancaire.ipynb` dans VS Code, choisir le noyau `.venv`, puis **Restart** et **Run All**.

## Contenu du dépôt

| Élément | Rôle |
|---|---|
| `churn_bancaire.ipynb` | Analyse complète |
| `app.py` | Application Streamlit |
| `data/` | Données d'entrée (non versionnées) |
| `figures/` | Graphiques produits par le notebook |
| `captures/` | Captures de l'application |
| `outputs/` | Comparaison des modèles, liste de contact et modèle sauvegardé |
| `requirements.txt` | Bibliothèques nécessaires à l'application |

**Outils :** Python, pandas, scikit-learn, LightGBM, SHAP, Matplotlib, Seaborn, Plotly, Streamlit.

## Pistes d'amélioration

- Retirer le genre et réévaluer l'équité
- Valider les coûts avec le métier et mesurer le taux de succès par un test A/B
- Estimer quels clients peuvent réellement être retenus (modèle d'uplift)