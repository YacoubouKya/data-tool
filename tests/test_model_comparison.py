"""Comparaison de modèles (datatool/model_comparison.py, datatool/model_utils.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from datatool.model_comparison import ModelComparator
from datatool.model_utils import detect_task_type


def test_detection_du_type_de_tache():
    assert detect_task_type(pd.Series(["a", "b"] * 50)) == "classification"
    assert detect_task_type(pd.Series([0, 1] * 50)) == "classification"
    assert detect_task_type(pd.Series(np.linspace(0, 1, 100))) == "regression"
    assert detect_task_type(pd.Series([0, 1] * 50), task="regression") == "regression"


@pytest.mark.parametrize("fast_mode", [False, True])
def test_tous_les_modeles_de_classification_s_entrainent(fast_mode):
    X, y = make_classification(400, n_features=6, weights=[0.85], random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)]).assign(zone=np.random.default_rng(0).choice(["A", "B", "C"], 400))
    y = pd.Series(np.where(y == 1, "sinistre", "aucun"))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

    comparator = ModelComparator("classification")
    modeles = list(comparator.get_available_models(fast_mode))
    resultats = comparator.compare_models(modeles, X_train, X_test, y_train, y_test, fast_mode=fast_mode)

    assert (resultats["Statut"] == "Succès").all(), resultats["Statut"].tolist()
    assert resultats["ROC_AUC"].is_monotonic_decreasing          # tri sur la métrique principale
    assert comparator.best_model == resultats.loc[0, "Modèle"]
    assert comparator.best_score == pytest.approx(resultats.loc[0, "ROC_AUC"], abs=1e-4)
    assert np.allclose(resultats["GINI"], 2 * resultats["ROC_AUC"] - 1, atol=1e-3)


@pytest.mark.parametrize("fast_mode", [False, True])
def test_tous_les_modeles_de_regression_s_entrainent(fast_mode):
    X, y = make_regression(300, n_features=5, noise=5, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    X_train, X_test, y_train, y_test = train_test_split(X, pd.Series(y), random_state=0)

    comparator = ModelComparator("regression")
    modeles = list(comparator.get_available_models(fast_mode))
    resultats = comparator.compare_models(modeles, X_train, X_test, y_train, y_test, fast_mode=fast_mode)

    assert (resultats["Statut"] == "Succès").all(), resultats["Statut"].tolist()
    assert resultats["R2"].is_monotonic_decreasing
    assert comparator.best_model == resultats.loc[0, "Modèle"]
