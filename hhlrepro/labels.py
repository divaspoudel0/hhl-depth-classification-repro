from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def label_from_depth(depth: np.ndarray, cutoff: float) -> np.ndarray:
    return (depth < cutoff).astype(int)


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": float(accuracy),
        "f1": float(f1),
        "recall": float(recall),
        "specificity": float(specificity),
        "precision": float(precision),
    }


def balanced_threshold(probabilities: np.ndarray, y_true: np.ndarray) -> float:
    candidates = np.unique(np.round(probabilities, 3))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        balanced = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        if balanced > best_score:
            best_score = balanced
            best_threshold = float(threshold)
    return best_threshold
