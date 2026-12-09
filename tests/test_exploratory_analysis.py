"""Indicateurs de distribution (datatool/exploratory_analysis.py)."""

import numpy as np
import pandas as pd
import pytest

from datatool.exploratory_analysis import calculate_distribution_indicators


def test_indicateurs_valeurs_connues():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0, np.nan]})
    res = calculate_distribution_indicators(df, ["x"]).iloc[0]
    data = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    assert res["Moyenne"] == pytest.approx(22.0)
    assert res["Médiane"] == pytest.approx(3.0)
    assert res["Écart-type"] == pytest.approx(data.std())
    assert res["CV"] == pytest.approx(data.std() / 22.0)
    # Bornes de Tukey : Q1 = 2, Q3 = 4, IQR = 2, donc 100 > 4 + 3 est hors bornes.
    assert res["Outliers_IQR"] == 1
    assert res["%_Outliers"] == pytest.approx(20.0)
    assert res["Skewness"] > 0


def test_test_de_normalite_a_partir_de_8_valeurs():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"court": [1.0, 2.0, 3.0] + [np.nan] * 5, "normal": rng.normal(size=8)})
    res = calculate_distribution_indicators(df, ["court", "normal"]).set_index("Variable")
    assert pd.isna(res.loc["court", "Normalité"])
    assert res.loc["normal", "Normalité"] in {"Oui", "Non"}


def test_moyenne_nulle_cv_infini_et_colonne_vide_ignoree():
    df = pd.DataFrame({"centree": [-1.0, 1.0], "vide": [np.nan, np.nan]})
    res = calculate_distribution_indicators(df, ["centree", "vide"])
    assert list(res["Variable"]) == ["centree"]
    assert np.isinf(res.loc[0, "CV"])
