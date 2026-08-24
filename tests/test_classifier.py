"""Class weighting, flash-crowd discrimination, and drift."""
import numpy as np
import pytest

from ddossig.classifier import Classifier
from ddossig.metrics import confusion, pr_auc
from ddossig.simulate import drifted_dataset, make_dataset


def _split(n=4000, seed=0):
    X, y, kinds = make_dataset(n, seed=seed)
    cut = int(0.7 * len(X))
    return X[:cut], y[:cut], X[cut:], y[cut:], kinds[cut:]


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        Classifier().score(np.zeros((1, 8)))


def test_detects_attacks_with_useful_recall():
    Xtr, ytr, Xte, yte, _ = _split()
    clf = Classifier().fit(Xtr, ytr)
    m = confusion(yte, clf.predict(Xte))
    assert m.recall >= 0.8, m
    assert m.precision >= 0.5, m


def test_pr_auc_beats_random_baseline_substantially():
    Xtr, ytr, Xte, yte, _ = _split()
    clf = Classifier().fit(Xtr, ytr)
    ap = pr_auc(yte, clf.score(Xte))
    assert ap > yte.mean() * 5, (ap, yte.mean())


def test_class_balancing_helps_recall():
    """Without weighting, the 98% negative class dominates the loss."""
    Xtr, ytr, Xte, yte, _ = _split(6000, seed=3)
    balanced = Classifier(balance_classes=True).fit(Xtr, ytr)
    plain = Classifier(balance_classes=False).fit(Xtr, ytr)
    r_bal = confusion(yte, balanced.predict(Xte)).recall
    r_plain = confusion(yte, plain.predict(Xte)).recall
    assert r_bal >= r_plain


def test_flash_crowd_not_flagged_as_attack():
    """The false positive that matters: a product launch is not a DDoS."""
    Xtr, ytr, Xte, yte, kinds = _split(6000, seed=1)
    clf = Classifier().fit(Xtr, ytr)
    flash = [i for i, k in enumerate(kinds) if k == "flash"]
    assert flash, "simulation produced no flash-crowd windows"
    preds = clf.predict(Xte[flash])
    assert preds.mean() <= 0.15, f"{preds.sum()}/{len(flash)} flash windows flagged"


def test_scores_are_probabilities():
    Xtr, ytr, Xte, _, _ = _split()
    s = Classifier().fit(Xtr, ytr).score(Xte)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_deterministic():
    Xtr, ytr, Xte, _, _ = _split()
    a = Classifier().fit(Xtr, ytr).score(Xte)
    b = Classifier().fit(Xtr, ytr).score(Xte)
    assert np.allclose(a, b)


def test_no_drift_on_same_distribution():
    X, y, _ = make_dataset(3000, seed=0)
    clf = Classifier().fit(X, y)
    assert clf.drift_score(X) < 0.3


def test_drift_detected_after_legitimate_growth():
    """4x traffic growth is not an attack, but the model must be retrained."""
    X, y, _ = make_dataset(3000, seed=0)
    clf = Classifier().fit(X, y)
    grown = drifted_dataset(1000, seed=9)
    assert clf.drift_score(grown) > clf.drift_score(X)
    assert clf.drifted(grown, threshold=0.5)


def test_drift_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        Classifier().drift_score(np.zeros((2, 8)))


def test_classify_single_window():
    from ddossig.features import Window
    Xtr, ytr, _, _, _ = _split()
    clf = Classifier().fit(Xtr, ytr)
    benign = Window(500, 0.55, 0.05, 780, 0.82, 0.35, 0.93, 0.75)
    is_attack, score = clf.classify_window(benign)
    assert 0.0 <= score <= 1.0
    assert not is_attack
