"""Metrics helpers for model evaluation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(y_true: list[int], y_pred: list[int]) -> Dict[str, Any]:
    """Compute evaluation metrics for classification outputs."""
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    matrix = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "confusion_matrix": matrix,
    }


def compute_metrics_from_logits(logits: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Compute metrics using raw logits from a model."""
    preds = np.argmax(logits, axis=1)
    return compute_metrics(labels.tolist(), preds.tolist())