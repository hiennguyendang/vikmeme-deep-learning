from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(
    y_true: Sequence[int],
    harmful_scores: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(harmful_scores, dtype=np.float64)
    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores):
        raise ValueError("y_true and harmful_scores must be equal-length 1D arrays")
    if not len(y_true):
        raise ValueError("Cannot evaluate an empty split")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must be encoded as 0=harmless and 1=harmful")
    pred = (scores >= threshold).astype(np.int64)
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1], zero_division=0
    )
    result: Dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "harmless_precision": float(per_p[0]),
        "harmless_recall": float(per_r[0]),
        "harmless_f1": float(per_f1[0]),
        "harmful_precision": float(per_p[1]),
        "harmful_recall": float(per_r[1]),
        "harmful_f1": float(per_f1[1]),
        "macro_precision": float(precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)[1]),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_recall_fscore_support(y_true, pred, average="weighted", zero_division=0)[0]),
        "weighted_recall": float(precision_recall_fscore_support(y_true, pred, average="weighted", zero_division=0)[1]),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "class_support": {"harmless": int(support[0]), "harmful": int(support[1])},
        "per_class": {
            "harmless": {
                "precision": float(per_p[0]),
                "recall": float(per_r[0]),
                "f1": float(per_f1[0]),
                "support": int(support[0]),
            },
            "harmful": {
                "precision": float(per_p[1]),
                "recall": float(per_r[1]),
                "f1": float(per_f1[1]),
                "support": int(support[1]),
            },
        },
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    if np.unique(y_true).size == 2:
        result["harmful_roc_auc"] = float(roc_auc_score(y_true, scores))
        result["harmful_pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        result["harmful_roc_auc"] = None
        result["harmful_pr_auc"] = None
    return result
