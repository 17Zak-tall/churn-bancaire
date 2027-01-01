# Prédiction du churn bancaire : qui contacter, et est-ce rentable ?

Une banque perd des clients. Ce projet estime le **risque de départ** de chaque client, puis décide **lesquels contacter** en fonction des coûts.

## Aperçu de l'application

### Vue portefeuille
![Vue portefeuille](captures/streamlit1.png)

### Liste client à risque
![Liste client à risque](captures/streamlit2.png)

### Fiche client
![Fiche client](captures/streamlit3.png)


**[Tester l'application en ligne](https://churn-bancaire-zqeumalj5mhbeak9asnbdz.streamlit.app)**

*La démo utilise des clients simulés.*


### Courbe de gain
![Courbe de gain](captures/streamlit4.png)

## Résultats 

Sur 2 000 clients de test, jamais utilisés pour l'entraînement :

| Stratégie | Clients contactés | Coût total | Gain |
|---|---|---|---|
| Ne contacter personne | 0 | 203 500 € | 0 € |
| Contacter tout le monde | 2 000 | 322 100 € | −118 600 € |
| Règle manuelle | 260 | 192 900 € | 10 600 € |
| **Modèle LightGBM** | **253** | **189 200 €** | **14 300 €** |

- Le modèle réduit d'**environ 7 %** la facture liée aux départs, sous les hypothèses ci-dessous.
- AUC-ROC : **0,872** ; AUC-PR : **0,725** (un classement au hasard donnerait environ 0,20).
- Rappel : 48,6 % ; précision : 78,3 %, au seuil de 0,50.

La règle manuelle (45 ans et plus et inactif, ou 3 produits et plus) est inspirée de l'exploration. La comparaison avec elle est indicative.

## Hypothèses économiques

| Paramètre | Valeur |
|---|---|
| Remplacer un client perdu (`A`) | 500 € |
| Contacter un client avec une offre (`c`) | 100 € |
| Probabilité de retenir un futur partant contacté (`r`) | 40 % |

Ces valeurs sont **supposées**, pas mesurées. On contacte un client si le gain espéré couvre le coût, soit si son risque `p` vérifie :

```
p × r × A ≥ c    →    p ≥ 0,50
```

Le gain dépend fortement de `r` : à 20 % ou moins, la campagne n'est pas rentable.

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
3. Comparaison de modèles en validation croisée : référence aléatoire, régression logistique, Random Forest, LightGBM
4. Réglage des hyperparamètres de LightGBM
5. Choix du seuil de contact à partir des coûts
6. Évaluation sur le test, calibration, interprétation et équité
7. Production d'une liste de clients à contacter

## Équité

Le modèle utilise le genre et le pays : les femmes et les clients allemands sont plus souvent contactés. En validation croisée, retirer le genre ne change pas l'AUC-PR (0,706). Je recommande de l'exclure avant tout usage réel ; le modèle actuel le conserve encore.

## Limites

- Données synthétiques et sans date : pas d'horizon de prédiction ni de validation dans le temps.
- Le modèle prédit qui risque de partir, pas qui peut être retenu.

## Lancer le projet

**Données :** télécharger [Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) et placer le fichier dans `data/churn.csv`.

**Installation** (Linux ou WSL) :

```bash
git clone https://github.com/17Zak-tall/churn-bancaire.git
cd churn-bancaire
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ouvrir ensuite `churn_bancaire.ipynb` dans VS Code, choisir le noyau `.venv`, puis **Restart** et **Run All**.

## Contenu du dépôt

| Élément | Rôle |
|---|---|
| `churn_bancaire.ipynb` | Analyse complète |
| `data/` | Données d'entrée |
| `figures/` | Graphiques produits par le notebook |
| `outputs/` | Comparaison des modèles, liste de contact et modèle sauvegardé (créés à l'exécution) |
| `requirements.txt` | Bibliothèques nécessaires |

**Outils :** Python, pandas, scikit-learn, LightGBM, SHAP, Matplotlib, Seaborn.

## Pistes d'amélioration

- Retirer le genre et réévaluer l'équité
- Construire un dashboard Streamlit

## Auteur

**Zakaria Tall**
