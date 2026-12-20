# Prédiction de l'attrition client (churn) dans une banque de détail

Projet de data science de bout en bout : un modèle LightGBM classe les clients par risque de départ,
et le **seuil de contact est choisi par un calcul de rentabilité** (et non par défaut à 0,5).

**Stack :** Python · Poetry · pandas · scikit-learn · LightGBM · SHAP · matplotlib / seaborn

## Problème métier

Une banque veut cibler une campagne de rétention. Contacter un client coûte de l'argent : la vraie question
n'est pas seulement « qui va partir ? » mais « **qui vaut la peine d'être contacté ?** ».
Le notebook compare donc le seuil qui maximise le F1 et celui qui maximise le gain net,
sous des hypothèses de coûts explicites (acquisition 500 €, rétention 100 €, taux de succès 40 %)
dont la sensibilité est testée.

## Résultats principaux

| Indicateur (jeu de test, 20 % des données) | Valeur |
|---|---|
| AUC-ROC | ≈ 0,86 |
| AUC-PR | ≈ 0,70 |
| Départs captés en contactant les 20 % de clients les mieux scorés | ≈ 63 % |

Les valeurs exactes de chaque exécution sont enregistrées dans [`outputs/resultats.json`](outputs/resultats.json).

![Seuil de contact : gain net et F1](figures/06_seuil.png)

## Méthode 

1. **Données** : 10 000 clients, cible `Exited` (20,4 % de départs). Qualité vérifiée, aucun doublon.
2. **Exploration** : taux de départ par modalité, effets non linéaires (âge en cloche, nombre de produits).
3. **Découpage** train/test (80/20, stratifié) réalisé **avant** toute transformation.
4. **Feature engineering** justifié par l'exploration, puis comparaison de modèles par validation croisée stratifiée
   (baseline aléatoire, régression logistique, forêt aléatoire, LightGBM).
5. **Optimisation** des hyperparamètres (recherche aléatoire) sur le jeu d'entraînement.
6. **Seuil de contact** choisi sur des prédictions *out-of-fold* du jeu d'entraînement, puis évalué une seule fois sur le test.
7. **Interprétation** avec SHAP et vérification de la calibration des probabilités.

## Limites

- Données synthétiques et statiques : pas de dimension temporelle, donc pas de suivi mensuel réel.
- Coûts et taux de succès supposés, non validés avec un métier : le gain est un ordre de grandeur.
- Le modèle prédit qui va partir, pas qui changerait d'avis après contact (il faudrait un modèle d'uplift).


## Structure du dépôt

```
.
├── churn_bancaire.ipynb      # analyse complète, du contexte à la livraison
├── data/                     # dossier des données (CSV non versionné, voir data/README.md)
├── figures/                  # graphiques générés par le notebook
├── outputs/                  # résultats : métriques, comparaison de modèles, clients prioritaires
├── pyproject.toml            # dépendances du projet (Poetry)
├── poetry.lock               # versions exactes des dépendances
├── .python-version           # version de Python (pyenv)
├── LICENSE
└── README.md
```

## Reproduire le projet

Prérequis : Git, [pyenv](https://github.com/pyenv/pyenv) (ou un Python 3.12 / 3.14) et [Poetry](https://python-poetry.org/) 2.x.

```bash
git clone https://github.com/17Zak-tall/churn-bancaire.git
cd churn-bancaire

pyenv install 3.13        # si cette version n'est pas déjà installée
pyenv local 3.13
poetry config virtualenvs.in-project true
poetry install            # crée .venv et installe les versions figées dans poetry.lock
```

1. Télécharger le jeu de données  et le placer dans `data/churn.csv` (voir [`data/README.md`](data/README.md)).
2. Ouvrir `churn_bancaire.ipynb` (VS Code ou Jupyter), choisir le noyau `.venv` (`.venv/bin/python`), puis tout exécuter.
   Les figures et les résultats sont régénérés dans `figures/` et `outputs/`.

## Pistes d'amélioration

1. Valider les coûts avec le métier et mesurer le taux de succès par un test A/B.
2. Industrialiser : script de scoring, API (FastAPI), conteneur Docker, suivi de la dérive.
3. Modèle d'uplift une fois les résultats d'une campagne pilote disponibles.

## Auteur



## Licence

Code publié sous licence MIT (voir [`LICENSE`](LICENSE)). 
