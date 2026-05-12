"""ML classifier and hybrid (signatures + ML) decision layer.

The :class:`MLClassifier` is a multinomial logistic regression
implemented in pure Python (NumPy-free) so the whole repo has zero
heavyweight dependencies. It supports ``fit`` / ``predict_proba`` /
``predict``.

The :class:`HybridClassifier` evaluates every signature first; if at
least one fires it picks the highest-confidence hit, blending that
confidence with the ML probability for the same label. If no signature
fires it falls back to the ML classifier alone (or returns ``benign``
if the ML model is unfitted).
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from enum import Enum

from .features import FlowFeatureExtractor, FlowFeatures
from .flows import FlowWindow
from .signatures import SignatureHit, SignatureRule, default_signatures


class Verdict(str, Enum):
    BENIGN = "benign"
    SUSPICIOUS = "suspicious"
    ATTACK = "attack"


@dataclass
class AttackVerdict:
    """Final classification of a window."""

    verdict: Verdict
    label: str
    confidence: float
    ml_label: str = ""
    ml_confidence: float = 0.0
    signature_hits: list[SignatureHit] = field(default_factory=list)
    feature_summary: dict = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        d["signature_hits"] = [h.to_dict()
                               for h in self.signature_hits]
        return d


# -------------------------------------------------- ML classifier
class MLClassifier:
    """Multinomial logistic regression over :class:`FlowFeatures`.

    Parameters
    ----------
    lr:
        Learning rate.
    epochs:
        Number of full passes over the training set.
    l2:
        L2 regularisation strength.
    standardise:
        If True, fit per-feature mean/std and apply at predict time.
    seed:
        RNG seed for weight init and shuffling.
    """

    def __init__(self, *, lr: float = 0.1, epochs: int = 80,
                 l2: float = 1e-3, standardise: bool = True,
                 seed: int = 0) -> None:
        if lr <= 0:
            raise ValueError("lr must be > 0")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if l2 < 0:
            raise ValueError("l2 must be >= 0")
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.standardise = bool(standardise)
        self._rng = random.Random(seed)
        self._labels: list[str] = []
        self._weights: list[list[float]] = []  # [n_classes][n_feat+1]
        self._mean: list[float] = []
        self._std: list[float] = []
        self._feature_names: tuple[str, ...] = ()
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    # ------------------------------------------------------- helpers
    def _scale(self, x: list[float]) -> list[float]:
        if not self.standardise or not self._mean:
            return list(x)
        return [(xi - m) / s if s > 0 else 0.0
                for xi, m, s in zip(x, self._mean, self._std)]

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        m = max(logits)
        es = [math.exp(z - m) for z in logits]
        s = sum(es)
        return [e / s for e in es]

    def _logits(self, x: list[float]) -> list[float]:
        # x already scaled and includes a 1.0 bias term.
        out = []
        for w in self._weights:
            z = 0.0
            for wi, xi in zip(w, x):
                z += wi * xi
            out.append(z)
        return out

    # ---------------------------------------------------------- fit
    def fit(self, features: list[FlowFeatures], labels: list[str]):
        if not features or not labels:
            raise ValueError("features and labels must be non-empty")
        if len(features) != len(labels):
            raise ValueError("features and labels length mismatch")
        names = features[0].names
        n_feat = len(names)
        for f in features:
            if f.names != names:
                raise ValueError(
                    "all feature vectors must share names")
            if len(f.values) != n_feat:
                raise ValueError("feature vector length mismatch")
        self._feature_names = names
        self._labels = sorted(set(labels))
        # Standardise.
        if self.standardise:
            n = len(features)
            means = [0.0] * n_feat
            for f in features:
                for i, v in enumerate(f.values):
                    means[i] += v
            means = [m / n for m in means]
            stds = [0.0] * n_feat
            for f in features:
                for i, v in enumerate(f.values):
                    stds[i] += (v - means[i]) ** 2
            stds = [max(1e-6, math.sqrt(s / n)) for s in stds]
            self._mean = means
            self._std = stds
        # Weight init small uniform.
        self._weights = [
            [self._rng.uniform(-0.01, 0.01) for _ in range(n_feat + 1)]
            for _ in self._labels]
        # Build training set.
        X = [[1.0] + self._scale(list(f.values)) for f in features]
        y_idx = [self._labels.index(lbl) for lbl in labels]
        n = len(X)
        for _ in range(self.epochs):
            order = list(range(n))
            self._rng.shuffle(order)
            for i in order:
                xi = X[i]
                yi = y_idx[i]
                probs = self._softmax(self._logits(xi))
                for k, w in enumerate(self._weights):
                    err = probs[k] - (1.0 if k == yi else 0.0)
                    for j, xj in enumerate(xi):
                        # weight update with L2 (no penalty on bias).
                        reg = (self.l2 * w[j]) if j > 0 else 0.0
                        w[j] -= self.lr * (err * xj + reg)
        self._fitted = True
        return self

    # -------------------------------------------------------- predict
    def predict_proba(self,
                      features: FlowFeatures) -> dict[str, float]:
        if not self._fitted:
            raise RuntimeError("classifier not fitted")
        if features.names != self._feature_names:
            raise ValueError("feature names mismatch")
        x = [1.0] + self._scale(list(features.values))
        probs = self._softmax(self._logits(x))
        return dict(zip(self._labels, probs))

    def predict(self, features: FlowFeatures) -> tuple[str, float]:
        probs = self.predict_proba(features)
        label = max(probs, key=probs.get)
        return label, probs[label]


# ----------------------------------------------- hybrid classifier
class HybridClassifier:
    """Combine signature hits and ML predictions into a Verdict."""

    def __init__(self, *,
                 ml: MLClassifier | None = None,
                 signatures: list[SignatureRule] | None = None,
                 extractor: FlowFeatureExtractor | None = None,
                 attack_at: float = 0.7,
                 suspicious_at: float = 0.4,
                 sig_weight: float = 0.7) -> None:
        if not 0 < suspicious_at < attack_at <= 1:
            raise ValueError(
                "0 < suspicious_at < attack_at <= 1 must hold")
        if not 0 <= sig_weight <= 1:
            raise ValueError("sig_weight must be in [0, 1]")
        self.ml = ml
        self.signatures = (signatures if signatures is not None
                           else default_signatures())
        self.extractor = extractor or FlowFeatureExtractor()
        self.attack_at = float(attack_at)
        self.suspicious_at = float(suspicious_at)
        self.sig_weight = float(sig_weight)

    def evaluate(self, window: FlowWindow) -> AttackVerdict:
        if not isinstance(window, FlowWindow):
            raise ValueError("window must be a FlowWindow")
        features = self.extractor.transform(window)
        hits: list[SignatureHit] = []
        for sig in self.signatures:
            h = sig.check(window, features)
            if h is not None:
                hits.append(h)
        # ML prediction.
        ml_label, ml_conf = "", 0.0
        if self.ml is not None and self.ml.is_fitted:
            try:
                ml_label, ml_conf = self.ml.predict(features)
            except (RuntimeError, ValueError):
                ml_label, ml_conf = "", 0.0
        # Pick winning label.
        chosen_label = "benign"
        confidence = 0.0
        reason = "no signal"
        if hits:
            best = max(hits, key=lambda h: h.confidence)
            chosen_label = best.label
            ml_match = (
                ml_conf if ml_label == chosen_label else 0.0)
            confidence = (self.sig_weight * best.confidence
                          + (1 - self.sig_weight) * ml_match)
            reason = (
                f"signature {best.rule_id} ({best.label}, "
                f"conf={best.confidence:.2f})")
            if ml_label == chosen_label:
                reason += f" + ML agreement (conf={ml_conf:.2f})"
        elif ml_label and ml_label != "benign":
            chosen_label = ml_label
            confidence = ml_conf
            reason = f"ML alone predicted {ml_label}"
        else:
            chosen_label = ml_label or "benign"
            confidence = max(0.05, 1.0 - ml_conf) if ml_label else 0.0
        # Verdict bucketing.
        if confidence >= self.attack_at and chosen_label != "benign":
            verdict = Verdict.ATTACK
        elif confidence >= self.suspicious_at \
                and chosen_label != "benign":
            verdict = Verdict.SUSPICIOUS
        else:
            verdict = Verdict.BENIGN
        feature_summary = {
            k: round(v, 4)
            for k, v in features.as_dict().items()}
        return AttackVerdict(
            verdict=verdict, label=chosen_label,
            confidence=round(confidence, 4),
            ml_label=ml_label,
            ml_confidence=round(ml_conf, 4),
            signature_hits=hits,
            feature_summary=feature_summary,
            reason=reason)
