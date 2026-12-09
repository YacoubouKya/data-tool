"""Métriques de classification et de régression (datatool/metrics.py)."""

import numpy as np
import pytest

from datatool import metrics


def test_auc_et_gini_classement_parfait():
    y = np.array(["aucun", "aucun", "sinistre", "sinistre"])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]])
    res = metrics.ranking_metrics(y, proba, classes=["aucun", "sinistre"])
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["gini"] == pytest.approx(1.0)
    assert res["pr_auc"] == pytest.approx(1.0)


def test_classement_inverse_donne_gini_negatif():
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.1, 0.9], [0.2, 0.8], [0.7, 0.3], [0.9, 0.1]])
    res = metrics.ranking_metrics(y, proba, classes=[0, 1])
    assert res["roc_auc"] == pytest.approx(0.0)
    assert res["gini"] == pytest.approx(-1.0)


def test_auc_valeur_connue():
    # Paires (positif, négatif) bien ordonnées : 3 sur 4, donc AUC = 0,75.
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.6, 0.4, 0.8])
    res = metrics.ranking_metrics(y, score, classes=[0, 1])
    assert res["roc_auc"] == pytest.approx(0.75)
    assert res["gini"] == pytest.approx(0.5)


def test_la_classe_positive_est_la_seconde_de_classes():
    # Mêmes données, classes données dans l'autre ordre : l'AUC devient 1 - AUC.
    y = np.array(["a", "a", "b", "b"])
    score_b = np.array([0.1, 0.6, 0.4, 0.8])
    proba = np.column_stack([1 - score_b, score_b])
    auc_b = metrics.ranking_metrics(y, proba, classes=["a", "b"])["roc_auc"]
    auc_a = metrics.ranking_metrics(y, proba[:, ::-1], classes=["b", "a"])["roc_auc"]
    assert auc_b == pytest.approx(0.75)
    assert auc_a == pytest.approx(0.75)


def test_une_seule_classe_observee_pas_d_auc():
    res = metrics.ranking_metrics(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]), classes=[0, 1])
    assert res == {}


def test_auc_multiclasse():
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y] * 0.8 + 0.2 / 3
    res = metrics.ranking_metrics(y, proba, classes=[0, 1, 2])
    assert res == {"roc_auc": pytest.approx(1.0)}


def test_classification_metrics_avec_et_sans_probabilites():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    sans = metrics.classification_metrics(y, pred)
    assert sans["accuracy"] == pytest.approx(0.75)
    assert "roc_auc" not in sans
    avec = metrics.classification_metrics(y, pred, y_proba=np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]]), classes=[0, 1])
    assert avec["roc_auc"] == pytest.approx(1.0)


def test_metrique_principale():
    assert metrics.primary_metric_name("classification", {"accuracy": 1, "roc_auc": 1}) == "roc_auc"
    assert metrics.primary_metric_name("classification", {"accuracy": 1}) == "accuracy"
    assert metrics.primary_metric_name("regression", {"r2": 1}) == "r2"


def test_regression_metrics_valeurs_connues():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.0, 2.0, 3.0, 6.0])
    res = metrics.regression_metrics(y, pred)
    assert res["mse"] == pytest.approx(1.0)       # (0 + 0 + 0 + 4) / 4
    assert res["rmse"] == pytest.approx(1.0)
    assert res["r2"] == pytest.approx(1 - 4 / 5)  # SCR = 4, SCT = 5
