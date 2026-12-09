# Résultats de la démonstration freMTPL2freq

Fichier généré par `scripts/demo_fremtpl2.py` : ne pas modifier à la main.

- Source : OpenML, identifiant 41214 (freMTPL2freq, CASdatasets)
- Environnement : Python 3.13.18, scikit-learn 1.10.0, pandas 2.3.3, numpy 2.3.5
- Graine aléatoire : 42
- Portefeuille : 678 013 contrats, 358 360 années d'exposition, 36 056 sinistres (après plafonnement)
- Fréquence observée : 0.1006 sinistre par année d'exposition

## Comparaison de modèles

Cible : au moins un sinistre. Échantillon de 100 000 contrats, 80 000 en apprentissage et 20 000 en test ; 5.12% de contrats sinistrés en test.

| Modèle | Statut | ACCURACY | F1_WEIGHTED | PRECISION_WEIGHTED | RECALL_WEIGHTED | ROC_AUC | GINI | PR_AUC |
|---|---|---|---|---|---|---|---|---|
| Gradient Boosting | Succès | 0.9487 | 0.9239 | 0.9003 | 0.9487 | 0.6741 | 0.3481 | 0.1188 |
| Random Forest | Succès | 0.9488 | 0.9239 | 0.9003 | 0.9488 | 0.6718 | 0.3436 | 0.1094 |
| AdaBoost | Succès | 0.9488 | 0.9239 | 0.9003 | 0.9488 | 0.6502 | 0.3003 | 0.0871 |
| Decision Tree | Succès | 0.9452 | 0.9240 | 0.9104 | 0.9452 | 0.6450 | 0.2900 | 0.0915 |
| Extra Trees | Succès | 0.9488 | 0.9239 | 0.9003 | 0.9488 | 0.6450 | 0.2900 | 0.0887 |
| Logistic Regression | Succès | 0.9488 | 0.9239 | 0.9003 | 0.9488 | 0.6370 | 0.2740 | 0.0890 |
| Naive Bayes | Succès | 0.8895 | 0.8972 | 0.9051 | 0.8895 | 0.5744 | 0.1488 | 0.0629 |

Meilleur modèle (AUC ROC) : Gradient Boosting.

## Déciles de probabilité du meilleur modèle

| decile | Nb_observations | Nb_positifs | Taux_positif_reel | Probabilite_moyenne | Prob_min | Prob_max |
|---|---|---|---|---|---|---|
| 0 | 2003 | 26 | 0.0130 | 0.0167 | 0.0109 | 0.0210 |
| 1 | 1997 | 39 | 0.0195 | 0.0246 | 0.0210 | 0.0281 |
| 2 | 2000 | 52 | 0.0260 | 0.0305 | 0.0281 | 0.0326 |
| 3 | 2000 | 88 | 0.0440 | 0.0349 | 0.0326 | 0.0376 |
| 4 | 2000 | 81 | 0.0405 | 0.0403 | 0.0376 | 0.0431 |
| 5 | 2000 | 99 | 0.0495 | 0.0472 | 0.0431 | 0.0513 |
| 6 | 2002 | 119 | 0.0594 | 0.0544 | 0.0513 | 0.0571 |
| 7 | 2168 | 125 | 0.0577 | 0.0597 | 0.0571 | 0.0619 |
| 8 | 1830 | 129 | 0.0705 | 0.0706 | 0.0619 | 0.0825 |
| 9 | 2000 | 265 | 0.1325 | 0.1189 | 0.0825 | 0.5402 |
