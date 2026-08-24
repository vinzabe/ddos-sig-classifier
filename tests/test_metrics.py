"""The metrics are the argument, so they get checked against known values."""
import numpy as np

from ddossig.metrics import baseline_precision, confusion, never_predict_attack_accuracy, pr_auc


def test_confusion_counts():
    m = confusion(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert (m.tp, m.fn, m.fp, m.tn) == (1, 1, 1, 1)
    assert m.precision == 0.5 and m.recall == 0.5


def test_never_predict_accuracy_exposes_the_trap():
    """A model that never flags an attack scores ~99% on imbalanced data."""
    y = np.zeros(1000, dtype=int)
    y[:10] = 1                       # 1% positives
    assert never_predict_attack_accuracy(y) == 0.99


def test_misleading_accuracy_is_high_for_a_useless_model():
    y = np.zeros(1000, dtype=int)
    y[:10] = 1
    preds = np.zeros(1000, dtype=int)   # never flags anything
    m = confusion(y, preds)
    assert m.misleading_accuracy == 0.99
    assert m.recall == 0.0              # ...and catches nothing


def test_pr_auc_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.95])
    assert pr_auc(y, scores) > 0.99


def test_pr_auc_random_is_near_positive_rate():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.02).astype(int)
    scores = rng.random(2000)
    assert abs(pr_auc(y, scores) - y.mean()) < 0.05


def test_pr_auc_no_positives():
    assert pr_auc(np.zeros(10, dtype=int), np.random.rand(10)) == 0.0


def test_baseline_precision_is_positive_rate():
    y = np.array([1, 0, 0, 0])
    assert baseline_precision(y) == 0.25


def test_false_positive_rate():
    m = confusion(np.array([0, 0, 0, 1]), np.array([1, 0, 0, 1]))
    assert m.false_positive_rate == 1 / 3
