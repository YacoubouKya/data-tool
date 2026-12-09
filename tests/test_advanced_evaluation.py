"""Tableaux par décile (datatool/advanced_evaluation.py)."""

import numpy as np
import pandas as pd
import pytest

from datatool.advanced_evaluation import classification_decile_table, regression_decile_table


def test_deciles_classification_classe_positive_explicite():
    # La première modalité rencontrée est la classe positive : l'ancien code l'aurait
    # codée 0 et aurait inversé le taux observé.
    proba = np.linspace(0.01, 0.99, 100)
    y = np.where(proba > 0.5, "sinistre", "aucun")
    y = np.concatenate([y[::-1]])
    proba = proba[::-1]
    table = classification_decile_table(y, proba, positive_class="sinistre")
    assert len(table) == 10
    assert table["Nb_observations"].sum() == 100
    assert table["Nb_positifs"].sum() == (y == "sinistre").sum()
    assert table.loc[0, "Taux_positif_reel"] == 0.0     # décile des probabilités les plus faibles
    assert table.loc[9, "Taux_positif_reel"] == 1.0     # décile des probabilités les plus fortes
    assert table["Probabilite_moyenne"].is_monotonic_increasing


def test_deciles_regression():
    y_pred = np.arange(100, dtype=float)
    y_true = y_pred + 2.0
    table = regression_decile_table(y_true, y_pred)
    assert len(table) == 10
    assert table["Erreur_moyenne"].tolist() == pytest.approx([2.0] * 10)
    assert table.loc[0, "Pred_moyenne"] == pytest.approx(4.5)
