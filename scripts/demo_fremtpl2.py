"""
Démonstration reproductible de data-tool sur un portefeuille automobile public.

Données : freMTPL2freq (CASdatasets, Dutang et Charpentier), responsabilité civile
automobile d'un assureur français : 678 013 contrats, nombre de sinistres et
exposition en années. Téléchargées depuis OpenML (identifiant 41214).

Le script enchaîne deux étapes et écrit ses résultats dans docs/resultats_demo/ :
1. Fréquence de sinistres observée, globale et par segment
   (somme des sinistres / somme des expositions).
2. Comparaison des modèles de l'application (classe ModelComparator, mode rapide)
   sur la cible « au moins un sinistre dans l'année d'observation », puis tableau par
   décile de probabilité pour le meilleur modèle.

Lancement depuis la racine du dépôt :
    pip install -r requirements-dev.txt
    python scripts/demo_fremtpl2.py
Option : --csv chemin/vers/freMTPL2freq.csv pour utiliser une copie locale.
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from datatool.advanced_evaluation import classification_decile_table  # noqa: E402
from datatool.model_comparison import ModelComparator  # noqa: E402

GRAINE = 42
TAILLE_ECHANTILLON = 100_000   # contrats tirés au hasard pour la comparaison de modèles
PART_TEST = 0.2                # valeur par défaut de l'application
OPENML_ID = 41214
SORTIE = RACINE / "docs" / "resultats_demo"

# Modèles du mode rapide de l'application. SVM et K plus proches voisins sont écartés :
# leur temps de calcul sur 80 000 lignes n'est pas compatible avec une démonstration.
MODELES = ["Logistic Regression", "Random Forest", "Gradient Boosting",
           "Extra Trees", "Decision Tree", "AdaBoost", "Naive Bayes"]
VARIABLES = ["Exposure", "Area", "VehPower", "VehAge", "DrivAge", "BonusMalus",
             "VehBrand", "VehGas", "Density", "Region"]


def charger(csv: str | None) -> pd.DataFrame:
    """Charge freMTPL2freq et applique les plafonnements usuels de la littérature."""
    if csv:
        df = pd.read_csv(csv)
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto").frame
    for col in ["Area", "VehBrand", "VehGas", "Region"]:
        df[col] = df[col].astype(str).str.strip("'")
    df["ClaimNb"] = df["ClaimNb"].astype(float)
    df["Exposure"] = df["Exposure"].astype(float)
    # Noll, Salzmann et Wüthrich (2018) : nombre de sinistres plafonné à 4,
    # exposition plafonnée à 1 an (quelques valeurs aberrantes au-delà).
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1)
    return df


def frequence(df: pd.DataFrame, par: str | None = None) -> pd.DataFrame:
    """Fréquence observée = somme des sinistres / somme des expositions (années)."""
    groupes = df.groupby(par, observed=True) if par else df.assign(_total="Portefeuille").groupby("_total")
    table = groupes.agg(Contrats=("ClaimNb", "size"), Exposition=("Exposure", "sum"),
                        Sinistres=("ClaimNb", "sum"))
    table["Frequence"] = table["Sinistres"] / table["Exposition"]
    return table.round({"Exposition": 1, "Frequence": 4})


def frequences_par_segment(df: pd.DataFrame) -> pd.DataFrame:
    segments = df.assign(
        Age_conducteur=pd.cut(df["DrivAge"], [17, 25, 35, 50, 65, 120], right=True,
                              labels=["18-25", "26-35", "36-50", "51-65", "66+"]),
        Bonus_malus=pd.cut(df["BonusMalus"], [0, 50, 75, 100, 1000], right=True,
                           labels=["50", "51-75", "76-100", "101+"]),
        Carburant=df["VehGas"],
        Zone=df["Area"],
    )
    morceaux = [frequence(segments).rename_axis("Modalite").reset_index().assign(Variable="Total")]
    for var in ["Age_conducteur", "Bonus_malus", "Carburant", "Zone"]:
        t = frequence(segments, var).rename_axis("Modalite").reset_index().assign(Variable=var)
        morceaux.append(t)
    resultat = pd.concat(morceaux, ignore_index=True)
    return resultat[["Variable", "Modalite", "Contrats", "Exposition", "Sinistres", "Frequence"]]


def comparer_modeles(df: pd.DataFrame):
    echantillon = df.sample(n=min(TAILLE_ECHANTILLON, len(df)), random_state=GRAINE)
    X = echantillon[VARIABLES]
    y = (echantillon["ClaimNb"] > 0).map({True: "sinistre", False: "aucun"})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=PART_TEST, random_state=GRAINE)

    comparateur = ModelComparator("classification")
    resultats = comparateur.compare_models(MODELES, X_train, X_test, y_train, y_test, fast_mode=True)
    resultats = resultats.drop(columns=["Temps (s)"])   # dépend de la machine

    meilleur = comparateur.models[comparateur.best_model]
    proba = meilleur.predict_proba(X_test)[:, 1]
    deciles = classification_decile_table(y_test, proba, positive_class=meilleur.classes_[1])
    infos = {
        "taux_sinistre_test": float((y_test == "sinistre").mean()),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "meilleur": comparateur.best_model,
    }
    return resultats, deciles, infos


def tableau_markdown(df: pd.DataFrame) -> str:
    """Tableau Markdown simple (évite une dépendance supplémentaire)."""
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
    lignes = ["| " + " | ".join(map(str, df.columns)) + " |",
              "|" + "---|" * len(df.columns)]
    lignes += ["| " + " | ".join(fmt(v) for v in ligne) + " |" for ligne in df.itertuples(index=False)]
    return "\n".join(lignes)


def milliers(n: float) -> str:
    """Nombre entier avec espace comme séparateur de milliers."""
    return f"{n:,.0f}".replace(",", " ")


def ecrire_resume(df, freq, resultats, deciles, infos, source):
    total = freq.iloc[0]
    lignes = [
        "# Résultats de la démonstration freMTPL2freq",
        "",
        "Fichier généré par `scripts/demo_fremtpl2.py` : ne pas modifier à la main.",
        "",
        f"- Source : {source}",
        f"- Environnement : Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
        f"pandas {pd.__version__}, numpy {np.__version__}",
        f"- Graine aléatoire : {GRAINE}",
        f"- Portefeuille : {milliers(len(df))} contrats, {milliers(total['Exposition'])} années d'exposition, "
        f"{milliers(total['Sinistres'])} sinistres (après plafonnement)",
        f"- Fréquence observée : {total['Frequence']:.4f} sinistre par année d'exposition",
        "",
        "## Comparaison de modèles",
        "",
        f"Cible : au moins un sinistre. Échantillon de {milliers(TAILLE_ECHANTILLON)} contrats, "
        f"{milliers(infos['n_train'])} en apprentissage et {milliers(infos['n_test'])} en test ; "
        f"{infos['taux_sinistre_test']:.2%} de contrats sinistrés en test.",
        "",
        tableau_markdown(resultats),
        "",
        f"Meilleur modèle (AUC ROC) : {infos['meilleur']}.",
        "",
        "## Déciles de probabilité du meilleur modèle",
        "",
        tableau_markdown(deciles.reset_index()),
        "",
    ]
    (SORTIE / "resume.md").write_text("\n".join(lignes), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", help="copie locale de freMTPL2freq (sinon téléchargement OpenML)")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    # Les modules de l'application appellent Streamlit : hors de « streamlit run », ces
    # appels n'affichent rien ; on masque les avertissements correspondants.
    for nom in list(logging.root.manager.loggerDict):
        if nom.startswith("streamlit"):
            logging.getLogger(nom).setLevel(logging.ERROR)
    SORTIE.mkdir(parents=True, exist_ok=True)

    df = charger(args.csv)
    source = args.csv or f"OpenML, identifiant {OPENML_ID} (freMTPL2freq, CASdatasets)"

    freq = frequences_par_segment(df)
    freq.to_csv(SORTIE / "frequence_par_segment.csv", index=False)

    resultats, deciles, infos = comparer_modeles(df)
    resultats.to_csv(SORTIE / "comparaison_modeles.csv", index=False)
    deciles.to_csv(SORTIE / "deciles_meilleur_modele.csv")

    ecrire_resume(df, freq, resultats, deciles, infos, source)
    print((SORTIE / "resume.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
