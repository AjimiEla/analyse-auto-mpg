# Analyse du dataset Auto-MPG : prédire la consommation d'une voiture

Projet réalisé dans le cadre du module **Initiation à la data science** (ING-A3, ISSAT Sousse, année universitaire 2026/2027).

L'objectif est de **prédire la consommation d'une voiture** (`mpg`, *miles per gallon*) à partir de ses caractéristiques techniques, en suivant toute la démarche d'un projet de data science : exploration, nettoyage, préparation des données, puis modélisation et évaluation.

> **mpg** = nombre de miles parcourus avec un gallon de carburant. Plus le mpg est **élevé**, plus la voiture est **économe** (environ 235,2 / mpg = L/100 km).

---

## Résultats en bref

| Modèle | MAE (mpg) | RMSE (mpg) | R² test | R² validation croisée |
|---|---|---|---|---|
| Baseline (prédit toujours la moyenne) | 5,96 | 7,35 | 0,00 | −0,02 |
| Régression linéaire | 2,28 | 2,88 | 0,85 | 0,81 |
| **Random Forest** | **1,72** | **2,26** | **0,91** | **0,84** |

- Les deux modèles battent largement la baseline : le **Random Forest** se trompe en moyenne de **1,7 mpg** (environ 7 % de la consommation moyenne).
- Le Random Forest fait mieux que la régression linéaire parce que la relation entre `mpg` et le poids ou la puissance est **légèrement courbe**.
- Les variables les plus importantes sont la **cylindrée**, le **poids**, le nombre de **cylindres**, la **puissance** et l'**année** du modèle.

![Valeurs réelles et prédites](images/reel_vs_predit.png)

---

## Le jeu de données

- **Fichier :** `mpg.csv`, 398 voitures (modèles de 1970 à 1982) et 9 colonnes.
- **Source :** *Auto MPG Data Set*, UCI Machine Learning Repository (R. Quinlan, 1993).

| Variable | Description |
|---|---|
| `mpg` | consommation en miles par gallon (**variable à prédire**) |
| `cylinders` | nombre de cylindres |
| `displacement` | cylindrée du moteur (pouces cubes) |
| `horsepower` | puissance (chevaux) |
| `weight` | poids (livres) |
| `acceleration` | temps pour passer de 0 à 60 mph (secondes) |
| `model_year` | année du modèle (70 = 1970) |
| `origin` | origine : usa, europe, japan |
| `name` | nom de la voiture |

---

## Démarche

### 1. Exploration des données
Dimensions, types des colonnes, statistiques descriptives, valeurs manquantes et doublons.
- **6 valeurs manquantes**, toutes dans `horsepower`.
- **0 doublon**.

### 2. Exploration graphique (données brutes)
Boîtes à moustaches, histogrammes, nuages de points, diagrammes en barres et matrice de corrélation.
- `mpg` diminue fortement quand le poids, la cylindrée et la puissance augmentent.
- Ces trois variables sont très liées entre elles (**multicolinéarité** : jusqu'à 0,95).
- Les voitures américaines sont plus lourdes et consomment davantage.

![Matrice de corrélation](images/correlation.png)

### 3. Manipulation des données
| Étape | Ce qui a été fait |
|---|---|
| Doublons | vérification (0 doublon) |
| Nouvelle variable `marque` | extraite de `name` avec `Series.map` |
| Incohérences | fautes de frappe corrigées (`chevroelt`, `toyouta`, `vw`…) : 37 → 30 marques |
| Colonnes inutiles | `name` (identifiant) et `marque` (trop de modalités) retirées du modèle |
| **Valeurs aberrantes** | détection par la **règle de Tukey (IQR)** : 18 valeurs (1 `mpg`, 10 `horsepower`, 7 `acceleration`), puis **plafonnement aux limites (winsorisation)**. Ce sont des voitures réelles : on les garde, sans valeur extrême. Résultat : 0 valeur aberrante, 398 voitures conservées. |
| Discrétisation | `classe_poids` (Léger / Moyen / Lourd) avec `pd.qcut`, pour l'analyse |
| Séparation train / test | 80 % / 20 % (318 / 80 voitures), `random_state=42` |
| Prétraitement | `Pipeline` + `ColumnTransformer` : médiane et **standardisation** pour les variables numériques, valeur la plus fréquente et **one-hot encoding** pour `origin` |

Les valeurs manquantes, la standardisation et l'encodage sont **appris uniquement sur le jeu d'entraînement** (`fit_transform`), puis appliqués au test (`transform`), pour éviter toute **fuite de données**.

![Boîtes à moustaches après traitement](images/boxplots_apres_traitement.png)

### 4. Exploration complémentaire (après manipulation)
Diagrammes en violon, nuages de points avec droite de régression, matrice de corrélation et pairplot.

![Pairplot](images/pairplot.png)

### 5. Modélisation
- **Baseline** (`DummyRegressor`) : point de comparaison, qui prédit toujours la moyenne.
- **Régression linéaire** : modèle simple et interprétable.
- **Random Forest** (`n_estimators=100`, `max_depth=5`) : capte les relations non linéaires.
- Évaluation : MAE, RMSE, R², **validation croisée à 5 plis**, comparaison des scores d'entraînement et de validation (surapprentissage), graphiques réel/prédit, distribution des erreurs et importance des variables.

![Importance des variables](images/importance_variables.png)

---

## Structure du dépôt

```
.
├── Analyse_mpg.ipynb    # notebook complet, commenté ligne par ligne et interprété
├── mpg.csv              # données
├── requirements.txt     # bibliothèques Python nécessaires
└── images/              # figures utilisées dans ce README
```

## Exécuter le projet

```bash
git clone https://github.com/AjimiEla/analyse-auto-mpg.git
cd analyse-auto-mpg
pip install -r requirements.txt
jupyter notebook Analyse_mpg.ipynb
```

Le notebook peut aussi être ouvert dans **Google Colab** : il suffit d'importer `mpg.csv` dans le même dossier.

## Outils

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter

## Limites et pistes

- Petit jeu de données (398 voitures) et voitures anciennes (1970–1982).
- Forte multicolinéarité entre poids, cylindrée et puissance : un modèle régularisé (Ridge) pourrait mieux la gérer.
- Pistes : transformer la cible ou les variables (`log(weight)`, `1/mpg`), régler les hyperparamètres (`GridSearchCV`), calculer les limites des valeurs aberrantes uniquement sur le jeu d'entraînement.

## Auteurs

Projet réalisé en groupe de trois étudiants, ING-A3 (Génie Logiciel), ISSAT Sousse :
- **Ajimi Ela** ([@AjimiEla](https://github.com/AjimiEla))
