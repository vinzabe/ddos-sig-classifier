"""Metrics appropriate to extreme imbalance.

`accuracy` exists here only so the tests can demonstrate why it is useless: it is
computed, labelled as misleading, and never used in a verdict.
"""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def misleading_accuracy(self) -> float:
        """Named to discourage use. With 0.1% positives this is ~0.999 for a model
        that never predicts an attack."""
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else 0.0

    @property
    def false_positive_rate(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else 0.0


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return ClassificationMetrics(tp, fp, tn, fn)


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision — the right summary metric under heavy imbalance."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / y_true.sum()
    ap = 0.0
    prev_recall = 0.0
    for p, r in zip(precision, recall, strict=True):
        ap += p * (r - prev_recall)
        prev_recall = r
    return float(ap)


def baseline_precision(y_true: np.ndarray) -> float:
    """A random classifier's precision = the positive rate. PR-AUC must beat this
    to mean anything."""
    y = np.asarray(y_true).astype(int)
    return float(y.mean()) if len(y) else 0.0


def never_predict_attack_accuracy(y_true: np.ndarray) -> float:
    """Accuracy of a model that ALWAYS predicts "not an attack".

    Reported so the accuracy trap is a number the reader can see, not a claim they
    have to take on trust: on realistically imbalanced traffic this is ~99%, and it
    corresponds to a classifier that would never stop a single attack."""
    y = np.asarray(y_true).astype(int)
    return float((y == 0).mean()) if len(y) else 0.0
