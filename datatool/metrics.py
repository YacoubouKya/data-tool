"""Métriques de classification et de régression."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_proba=None, classes=None):
    """
    Calcule des métriques de classification.

    y_proba : matrice des probabilités (n_observations x n_classes), dans l'ordre de
    `classes` (attribut `classes_` du modèle). Si elle est fournie, les métriques de
    classement (AUC ROC, Gini, AUC PR) sont ajoutées : ce sont elles qui comptent pour
    des événements rares, où l'accuracy reste élevée même pour un modèle inutile.
    """
    # Si les prédictions sont continues (floats), on les arrondit ou prend argmax
    if np.issubdtype(np.array(y_pred).dtype, np.floating):
        # Cas binaire : on arrondit
        if len(np.unique(y_true)) == 2:
            y_pred = (np.array(y_pred) >= 0.5).astype(int)
        else:
            # Cas multi-classes : prendre la classe max
            y_pred = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else np.round(y_pred).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if y_proba is not None:
        metrics.update(ranking_metrics(y_true, y_proba, classes))

    return metrics


def ranking_metrics(y_true, y_proba, classes=None):
    """
    Métriques de classement à partir des probabilités prédites.

    Cas binaire : la classe positive est la seconde de `classes` (convention de
    scikit-learn, `predict_proba(X)[:, 1]`). Renvoie l'AUC ROC, le Gini (2 x AUC - 1)
    et l'AUC PR (précision moyenne).
    Cas multi-classes : AUC ROC un-contre-tous, pondérée par l'effectif des classes.
    Renvoie un dictionnaire vide si le jeu de test ne contient qu'une seule classe.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    if classes is None:
        classes = np.unique(y_true)
    classes = np.asarray(classes)

    if len(np.unique(y_true)) < 2:
        return {}

    if len(classes) == 2:
        score = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
        is_positive = y_true == classes[1]
        roc_auc = float(roc_auc_score(is_positive, score))
        return {
            "roc_auc": roc_auc,
            "gini": 2 * roc_auc - 1,
            "pr_auc": float(average_precision_score(is_positive, score)),
        }

    roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted", labels=classes)
    return {"roc_auc": float(roc_auc)}


def primary_metric_name(task: str, available: dict) -> str:
    """
    Métrique qui sert à classer les modèles : AUC ROC en classification quand elle est
    disponible (sinon accuracy), R2 en régression.
    """
    if task == "classification":
        return "roc_auc" if "roc_auc" in available else "accuracy"
    return "r2"


def regression_metrics(y_true, y_pred):
    """
    Calcule des métriques de régression.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2),
    }
