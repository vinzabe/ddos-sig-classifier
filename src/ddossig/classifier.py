"""Logistic classifier with class weighting for imbalance, plus drift detection.

Class weighting matters: without it, the loss is dominated by the 99.9% negative
class and the model learns to predict "no attack" always. The weight is derived
from the observed positive rate rather than hard-coded.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .features import Window, normalise


@dataclasses.dataclass(slots=True)
class Classifier:
    lr: float = 0.2
    epochs: int = 600
    l2: float = 0.01
    balance_classes: bool = True
    _w: np.ndarray | None = None
    _b: float = 0.0
    _mu: np.ndarray | None = None
    _sigma: np.ndarray | None = None
    _train_mean: np.ndarray | None = None
    _train_std: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._w is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> Classifier:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xs, mu, sigma = normalise(X)
        self._mu, self._sigma = mu, sigma
        # Drift stats are computed on the BENIGN subset only. Using the whole
        # training set makes drift invisible: attack windows have enormous
        # variance (30k pps vs 500), so dividing by that std shrank a 4x shift in
        # normal traffic to ~0.15 "sigma". The question drift answers is
        # "has NORMAL traffic changed", so normal traffic is the baseline.
        benign = X[np.asarray(y) == 0]
        ref = benign if len(benign) >= 2 else X
        self._train_mean, self._train_std = ref.mean(axis=0), ref.std(axis=0)

        pos_rate = float(y.mean()) if len(y) else 0.0
        # Weight positives up by the inverse class ratio, so a 1% positive class
        # is not drowned by the loss from the other 99%.
        w_pos = ((1 - pos_rate) / pos_rate
                 if self.balance_classes and 0.0 < pos_rate < 1.0 else 1.0)
        weights = np.where(y == 1, w_pos, 1.0)

        w = np.zeros(Xs.shape[1])
        b = 0.0
        n = len(Xs)
        for _ in range(self.epochs):
            z = np.clip(Xs @ w + b, -60, 60)
            p = 1.0 / (1.0 + np.exp(-z))
            err = (p - y) * weights
            w -= self.lr * (Xs.T @ err / n + self.l2 * w / n)
            b -= self.lr * float(err.mean())
        self._w, self._b = w, b
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self._w is None or self._mu is None or self._sigma is None:
            raise RuntimeError("classifier is not fitted")
        Xs = (np.asarray(X, dtype=float) - self._mu) / self._sigma
        z = np.clip(Xs @ self._w + self._b, -60, 60)
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.score(X) >= threshold).astype(int)

    def classify_window(self, window: Window,
                        threshold: float = 0.5) -> tuple[bool, float]:
        s = float(self.score(window.vector().reshape(1, -1))[0])
        return (s >= threshold, s)

    # --- drift ------------------------------------------------------------
    def drift_score(self, X: np.ndarray) -> float:
        """Mean absolute standardised shift of feature means vs the BENIGN
        training distribution.

        'Normal' traffic in month six is not the normal the model was fitted on;
        a high drift score means retrain before trusting the output."""
        if self._train_mean is None or self._train_std is None:
            raise RuntimeError("classifier is not fitted")
        X = np.asarray(X, dtype=float)
        std = np.where(self._train_std == 0, 1.0, self._train_std)
        shift = np.abs(X.mean(axis=0) - self._train_mean) / std
        # MAX, not mean: drift in any single feature is drift. Averaging over 8
        # features divides a large shift in one of them by 8 and hides it.
        return float(shift.max())

    def drifted(self, X: np.ndarray, threshold: float = 1.0) -> bool:
        return self.drift_score(X) >= threshold
