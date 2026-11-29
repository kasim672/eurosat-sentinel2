"""Classification metrics computed from predictions and labels.

Implemented directly (numpy) so they can be unit-tested against sklearn.
"""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Rows = true class, cols = predicted class."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class precision, recall, F1 from a confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """Overall accuracy + macro precision/recall/F1 + per-class F1."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    prf = per_class_prf(cm)
    total = cm.sum()
    accuracy = float(np.diag(cm).sum() / total) if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "macro_precision": float(prf["precision"].mean()),
        "macro_recall": float(prf["recall"].mean()),
        "macro_f1": float(prf["f1"].mean()),
        "per_class_f1": prf["f1"].tolist(),
        "confusion_matrix": cm.tolist(),
    }
