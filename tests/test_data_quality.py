"""Contrôle des données par dictionnaire (datatool/data_quality.py)."""

import numpy as np
import pandas as pd
import pytest

from datatool.data_quality import DataQualityChecker, normalize_dictionnaire, validate_dictionnaire

COLONNES = ["Colonne", "Type", "Obligatoire", "Valeurs_Autorisées", "Min", "Max", "Format", "Action_Si_Anomalie"]


def dictionnaire(*regles):
    return pd.DataFrame(regles, columns=COLONNES)


@pytest.fixture
def donnees():
    return pd.DataFrame({
        "age": [25, 17, 40, np.nan, 130],
        "sexe": ["M", "F", "X", "M", "F"],
        "email": ["a@b.fr", "pas-un-email", "c@d.com", None, "e@f.org"],
        "date": ["2024-01-15", "2024-13-01", "2023-06-30", "2024-02-01", "2025-01-01"],
    })


def test_bornes_obligatoire_modalites_email_date(donnees):
    regles = dictionnaire(
        ["age", "numerique", "oui", np.nan, 18, 99, np.nan, "imputer_mediane"],
        ["sexe", "categorique", "oui", "M,F", np.nan, np.nan, np.nan, "mettre_vide"],
        ["email", "texte", "non", np.nan, np.nan, np.nan, "email", "ignorer"],
        ["date", "date", "oui", np.nan, "2023-01-01", "2024-12-31", "%Y-%m-%d", "supprimer_ligne"],
    )
    anomalies = DataQualityChecker(regles).detect_anomalies(donnees)
    trouvees = set(zip(anomalies["Colonne"], anomalies["Ligne"], anomalies["Anomalie"]))
    assert trouvees == {
        ("age", 4, "Valeur manquante"),
        ("age", 2, "Valeur < minimum"),
        ("age", 5, "Valeur > maximum"),
        ("sexe", 3, "Valeur non autorisée"),
        ("email", 2, "Format invalide"),
        ("date", 2, "Format date invalide"),
        ("date", 5, "Date > maximum"),
    }


def test_colonne_absente_signalee(donnees):
    regles = dictionnaire(["revenu", "numerique", "oui", np.nan, np.nan, np.nan, np.nan, "ignorer"])
    anomalies = DataQualityChecker(regles).detect_anomalies(donnees)
    assert anomalies.loc[0, "Anomalie"] == "Colonne manquante"


def test_codes_numeriques_compares_au_texte_du_dictionnaire():
    df = pd.DataFrame({"zone": [1.0, 2.0, 3.0]})
    regles = dictionnaire(["zone", "categorique", "non", "1,2", np.nan, np.nan, np.nan, "ignorer"])
    anomalies = DataQualityChecker(regles).detect_anomalies(df)
    assert anomalies["Ligne"].tolist() == [3]


def test_corrections_imputation_et_mise_a_vide(donnees):
    regles = dictionnaire(
        ["age", "numerique", "non", np.nan, 18, 99, np.nan, "imputer_mediane"],
        ["sexe", "categorique", "non", "M,F", np.nan, np.nan, np.nan, "mettre_vide"],
    )
    checker = DataQualityChecker(regles)
    corrige, journal = checker.apply_corrections(donnees, checker.detect_anomalies(donnees))
    mediane = donnees["age"].median()   # médiane calculée avant correction : 32,5
    assert corrige.loc[1, "age"] == pytest.approx(mediane)
    assert corrige.loc[4, "age"] == pytest.approx(mediane)
    assert pd.isna(corrige.loc[2, "sexe"])
    assert len(journal) == 3
    assert donnees.loc[1, "age"] == 17   # les données d'origine ne sont pas modifiées


def test_normalisation_du_dictionnaire():
    regles = dictionnaire([" age ", " Numerique ", "Yes", " M , F ", "1,5", "10", np.nan, " Imputer_Moyenne "])
    norm = normalize_dictionnaire(regles).iloc[0]
    assert norm["Type"] == "numerique"
    assert norm["Obligatoire"] == "oui"
    assert norm["Valeurs_Autorisées"] == "M,F"
    assert norm["Min"] == "1.5"
    assert norm["Action_Si_Anomalie"] == "imputer_moyenne"


def test_dictionnaire_exemple_valide():
    exemple = normalize_dictionnaire(pd.read_csv("docs/dictionnaire_exemple.csv"))
    assert validate_dictionnaire(exemple) == []
