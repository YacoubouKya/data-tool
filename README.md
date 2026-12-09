# data-tool

Application Streamlit qui déroule une étude de data science de bout en bout, sans écrire de
code : chargement d'un fichier, contrôle de qualité, exploration, comparaison de modèles,
évaluation et rapport HTML. Le dépôt contient aussi une démonstration reproductible sur un
portefeuille public d'assurance automobile.

Application en ligne : https://data-tool-koumai.streamlit.app/

## Contexte métier

En tarification non-vie, une étude commence presque toujours de la même façon : on contrôle
une base de contrats par rapport à un dictionnaire de données, on mesure la sinistralité par
segment, puis on compare des modèles qui expliquent la survenance d'un sinistre. Ces étapes
sont répétitives et souvent refaites à la main. Sur des événements rares (environ 5 % de
contrats sinistrés dans l'année), un modèle se juge sur sa capacité à classer les risques
(AUC ROC, Gini) et non sur son taux de bonnes prédictions : prédire « aucun sinistre » pour
tout le monde donne déjà 95 % d'accuracy.

## Objectif

- Outiller les premières étapes d'une étude (qualité, exploration, modélisation) dans une
  interface, avec des résultats téléchargeables.
- Contrôler une base selon des règles métier écrites dans un dictionnaire de données.
- Comparer des modèles avec des métriques adaptées aux événements rares.
- Montrer le fonctionnement sur des données publiques, avec un script que chacun peut rejouer.

## Méthode

**Qualité des données.** Deux modes de prétraitement :
- automatique : anomalies relevées par ydata-profiling (valeurs manquantes, colonnes
  constantes, cardinalité élevée, valeurs infinies, doublons), corrections au choix et
  journal téléchargeable ;
- par dictionnaire : contrôles de type, caractère obligatoire, modalités autorisées, bornes,
  format (e-mail, expression régulière, date), avec une action par règle (voir plus bas).

**Exploration.** Statistiques descriptives, rapport ydata-profiling, analyses bivariées
(quali/quali, quali/quanti, quanti/quanti), indicateurs de distribution (coefficient de
variation, asymétrie, aplatissement, test de Shapiro-Wilk, valeurs hors des bornes de Tukey),
détection d'outliers (IQR, z-score, Isolation Forest), corrélations de Pearson, Spearman et
Kendall.

**Modélisation.** Pipelines scikit-learn : imputation, standardisation optionnelle, encodage
one-hot, et Target Encoding pour les variables de plus de 100 modalités. Découpage aléatoire
apprentissage / test, validation croisée optionnelle.
- Classification : Random Forest, Gradient Boosting, régression logistique, arbre de
  décision, AdaBoost, Extra Trees, k plus proches voisins, SVM, Naive Bayes.
- Régression : Random Forest, Gradient Boosting, régression linéaire, Ridge, Lasso, arbre de
  décision, AdaBoost, Extra Trees, k plus proches voisins, SVR.

**Métriques.** En classification, les modèles sont classés sur l'AUC ROC ; le tableau donne
aussi le Gini (2 x AUC - 1), l'AUC précision-rappel, l'accuracy et les F1, précision et
rappel pondérés. En régression : R², MSE, RMSE. L'évaluation avancée ajoute SHAP, l'analyse
par décile de probabilité prédite (taux observé contre probabilité moyenne), les courbes
d'apprentissage et la courbe de calibration.

**Démonstration.** Le script [`scripts/demo_fremtpl2.py`](scripts/demo_fremtpl2.py) utilise
freMTPL2freq, portefeuille de responsabilité civile automobile d'un assureur français publié
dans le package R CASdatasets (Dutang et Charpentier) et téléchargé depuis OpenML
(identifiant 41214) : 678 013 contrats, avec le nombre de sinistres et l'exposition en années.
1. Le nombre de sinistres est plafonné à 4 et l'exposition à 1 an, comme dans Noll,
   Salzmann et Wüthrich (2018).
2. Fréquence observée = somme des sinistres / somme des expositions, globale et par segment.
3. Comparaison des modèles de l'application (mode rapide) sur la cible « au moins un sinistre »,
   à partir d'un échantillon de 100 000 contrats tiré avec la graine 42, découpé en 80 % pour
   l'apprentissage et 20 % pour le test. Variables : exposition, zone, puissance et âge du
   véhicule, âge du conducteur, bonus-malus, marque, carburant, densité, région.
4. Tableau par décile de probabilité pour le meilleur modèle.

## Résultats

Résultats produits par le script de démonstration, exécuté avec Python 3.13 et les versions de
[`requirements.txt`](requirements.txt). Deux exécutions successives ont donné des fichiers
identiques. Détail complet : [`docs/resultats_demo/resume.md`](docs/resultats_demo/resume.md).

**Fréquence observée.** 0,1006 sinistre par année d'exposition sur l'ensemble du portefeuille
(36 056 sinistres pour 358 360 années d'exposition).

| Segment | Fréquence |
|---|---|
| Conducteurs de 18 à 25 ans | 0,1751 |
| Conducteurs de 26 à 65 ans | entre 0,0955 et 0,0994 |
| Bonus-malus à 50 | 0,0800 |
| Bonus-malus au-delà de 100 | 0,3758 |
| Zone A (la moins dense) | 0,0816 |
| Zone F (la plus dense) | 0,1392 |

**Comparaison de modèles** (jeu de test : 20 000 contrats, dont 5,12 % sinistrés).

| Modèle | AUC ROC | Gini | AUC PR | Accuracy |
|---|---|---|---|---|
| Gradient Boosting | 0,6741 | 0,3481 | 0,1188 | 0,9487 |
| Random Forest | 0,6718 | 0,3436 | 0,1094 | 0,9488 |
| AdaBoost | 0,6502 | 0,3003 | 0,0871 | 0,9488 |
| Arbre de décision | 0,6450 | 0,2900 | 0,0915 | 0,9452 |
| Extra Trees | 0,6450 | 0,2900 | 0,0887 | 0,9488 |
| Régression logistique | 0,6370 | 0,2740 | 0,0890 | 0,9488 |
| Naive Bayes | 0,5744 | 0,1488 | 0,0629 | 0,8895 |

Lecture : l'accuracy est presque identique pour six modèles (0,9488 = 1 - 5,12 %), parce
qu'ils prédisent « aucun sinistre » pour presque tous les contrats. Elle ne permet pas de les
départager. L'AUC ROC les sépare : le Gradient Boosting classe le mieux les risques. Sur ses
déciles de probabilité, le taux de contrats sinistrés observé va de 1,3 % (premier décile) à
13,3 % (dernier décile).

## Limites

- **Exposition.** La cible de la démonstration est binaire et l'exposition n'y entre que comme
  variable explicative. L'approche actuarielle standard est un modèle de comptage (GLM de
  Poisson avec log(exposition) en offset), que l'application ne propose pas.
- **Sévérité.** Seule la fréquence est étudiée. Le coût des sinistres (freMTPL2sev) n'est pas
  utilisé : la démonstration ne produit pas de prime pure.
- **Protocole.** Échantillon de 100 000 contrats sur 678 013, un seul découpage aléatoire non
  stratifié, hyperparamètres du mode rapide sans affinage. SVM et k plus proches voisins sont
  écartés de la démonstration pour leur temps de calcul. Les scores dépendent de ce protocole.
- **Calibration.** Le tableau par décile permet de la lire, mais elle n'est ni testée
  formellement ni corrigée.
- **Dépendances.** ydata-profiling impose setuptools < 81. Le paramètre `probability` de SVC
  est déprécié et disparaîtra avec scikit-learn 1.11 : les versions sont figées en
  conséquence.
- **Volumétrie.** Au-delà de 10 000 lignes, le profiling travaille sur un échantillon.
  L'application en ligne dispose des ressources limitées de Streamlit Community Cloud.

## Installation et lancement

Python 3.13, version utilisée par le déploiement.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run data_tool_app.py
```

Tests et démonstration :

```bash
pip install -r requirements-dev.txt
pytest                                  # tests des calculs clés
python scripts/demo_fremtpl2.py         # télécharge freMTPL2freq, moins d'une minute en CI
```

Les tests portent sur les métriques (AUC, Gini, R²), les indicateurs de distribution, les
tableaux par décile, le contrôle par dictionnaire et la comparaison de modèles. Ils tournent
à chaque pull request (GitHub Actions). Un second workflow rejoue la démonstration quand le
code ou les dépendances changent.

## Démo en ligne

https://data-tool-koumai.streamlit.app/

| Chargement | Prétraitement | Comparaison de modèles |
|---|---|---|
| ![Chargement](docs/screenshots/01_chargement.png) | ![Prétraitement](docs/screenshots/02_pretraitement.png) | ![Comparaison](docs/screenshots/03_comparaison.png) |

Pour la tester sur un cas assurance, on peut charger freMTPL2freq, définir une cible
« sinistre » (ClaimNb > 0) et lancer la comparaison de modèles.

### Dictionnaire de données

Le dictionnaire est un fichier CSV ou Excel avec une ligne par colonne à contrôler :

| Colonne | Contenu |
|---|---|
| `Colonne` | Nom de la colonne dans les données |
| `Type` | `numerique`, `categorique`, `texte` ou `date` |
| `Obligatoire` | `oui` ou `non` |
| `Valeurs_Autorisées` | Liste séparée par des virgules (catégorielles) |
| `Min`, `Max` | Bornes (numériques ou dates) |
| `Format` | Format attendu : `email`, expression régulière ou format de date |
| `Action_Si_Anomalie` | `imputer_moyenne`, `imputer_mediane`, `imputer_mode`, `supprimer_ligne`, `mettre_vide` ou `ignorer` |

Exemple : [`docs/dictionnaire_exemple.csv`](docs/dictionnaire_exemple.csv).

## Structure du dépôt

```
data_tool_app.py            Point d'entrée Streamlit : navigation et sections
datatool/
    data_loader.py          Lecture CSV / Excel
    eda.py                  EDA rapide et rapport ydata-profiling
    preprocessing.py        Détection d'anomalies et corrections
    data_quality.py         Contrôles par dictionnaire de données
    exploratory_analysis.py Analyses bivariées, indicateurs de distribution, outliers
    model_utils.py          Fonctions communes de modélisation
    model_comparison.py     Comparaison de modèles
    modeling.py             Affinage d'un modèle
    metrics.py              Métriques (dont AUC ROC et Gini)
    evaluation.py           Évaluation du modèle
    advanced_evaluation.py  SHAP, déciles, apprentissage, calibration
    reporting.py            Rapport HTML
    validators.py           Validations avant chaque section
    error_handler.py        Gestion des erreurs par section
    assets/style.css        Thème visuel
scripts/demo_fremtpl2.py    Démonstration reproductible sur freMTPL2freq
tests/                      Tests pytest
docs/
    resultats_demo/         Résultats de la démonstration (générés par le script)
    dictionnaire_exemple.csv
    screenshots/
.github/workflows/          Tests et démonstration (GitHub Actions)
.streamlit/config.toml      Thème (contrastes vérifiés) et taille maximale des fichiers (1,1 Go)
requirements.txt            Dépendances de l'application, versions figées
requirements-dev.txt        Dépendances des tests et de la démonstration
```

Aucun fichier n'est écrit sur le serveur : modèles, jeux de données et rapports sont servis en
téléchargement, et chaque utilisateur garde ses résultats dans sa session.

## Licence et auteur

Licence MIT. Yacoubou KOUMAI.
