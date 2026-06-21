from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class ClassificationMetrics:
    macro_f1: float
    accuracy: float
    per_class_precision: list[float]
    per_class_recall: list[float]
    per_class_f1: list[float]
    support: list[int]
    confusion_matrix: list[list[int]]

    def to_dict(self, class_names: Sequence[str] | None = None) -> dict:
        result = {
            "macro_f1": self.macro_f1,
            "accuracy": self.accuracy,
            "confusion_matrix": self.confusion_matrix,
        }
        names = list(class_names) if class_names is not None else [str(i) for i in range(len(self.support))]
        result["per_class"] = {
            names[i]: {
                "precision": self.per_class_precision[i],
                "recall": self.per_class_recall[i],
                "f1": self.per_class_f1[i],
                "support": self.support[i],
            }
            for i in range(len(names))
        }
        return result


def classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> ClassificationMetrics:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, pred in zip(y_true, y_pred):
        if 0 <= target < num_classes and 0 <= pred < num_classes:
            cm[target, pred] += 1

    precision, recall, f1, support = [], [], [], []
    eps = 1e-12
    for i in range(num_classes):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - cm[i, i])
        fn = float(cm[i, :].sum() - cm[i, i])
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        score = 2.0 * p * r / (p + r + eps)
        precision.append(p)
        recall.append(r)
        f1.append(score)
        support.append(int(cm[i, :].sum()))

    accuracy = float(np.trace(cm) / max(1, cm.sum()))
    return ClassificationMetrics(
        macro_f1=float(np.mean(f1)),
        accuracy=accuracy,
        per_class_precision=precision,
        per_class_recall=recall,
        per_class_f1=f1,
        support=support,
        confusion_matrix=cm.tolist(),
    )
