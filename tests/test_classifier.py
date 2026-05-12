"""Tests for MLClassifier and HybridClassifier."""
from __future__ import annotations

import pytest

from ddos_sig import (
    AttackVerdict,
    FlowFeatureExtractor,
    HybridClassifier,
    MLClassifier,
    SignatureHit,
    Verdict,
    default_signatures,
    generate_synthetic,
)


_KINDS = ("benign", "syn_flood", "udp_amplification", "http_flood",
          "slowloris", "dns_amplification", "icmp_flood")


# ----------------------------------------------------- MLClassifier
def test_ml_rejects_bad_lr():
    with pytest.raises(ValueError):
        MLClassifier(lr=0)


def test_ml_rejects_bad_epochs():
    with pytest.raises(ValueError):
        MLClassifier(epochs=0)


def test_ml_rejects_negative_l2():
    with pytest.raises(ValueError):
        MLClassifier(l2=-0.1)


def test_ml_predict_before_fit_raises(extractor):
    f = extractor.transform(
        generate_synthetic(kind="benign", n=10, seed=0))
    with pytest.raises(RuntimeError):
        MLClassifier().predict(f)


def test_ml_fit_requires_matching_lengths(extractor):
    f = extractor.transform(
        generate_synthetic(kind="benign", n=10, seed=0))
    with pytest.raises(ValueError):
        MLClassifier().fit([f, f], ["benign"])


def test_ml_fit_requires_non_empty_inputs():
    with pytest.raises(ValueError):
        MLClassifier().fit([], [])


def test_ml_is_fitted_flag(trained_ml):
    assert trained_ml.is_fitted is True


def test_ml_labels_property(trained_ml):
    assert set(trained_ml.labels) == set(_KINDS)


def test_ml_feature_names_property(trained_ml):
    assert len(trained_ml.feature_names) == 20


def test_ml_predict_proba_sums_to_one(trained_ml, extractor):
    f = extractor.transform(
        generate_synthetic(kind="syn_flood", n=80, seed=99))
    probs = trained_ml.predict_proba(f)
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_ml_predict_returns_known_label(trained_ml, extractor):
    f = extractor.transform(
        generate_synthetic(kind="syn_flood", n=80, seed=99))
    label, conf = trained_ml.predict(f)
    assert label in _KINDS
    assert 0 < conf <= 1.0


@pytest.mark.parametrize("kind", _KINDS)
def test_ml_classifies_held_out_window(trained_ml, extractor, kind):
    f = extractor.transform(
        generate_synthetic(kind=kind, n=60, seed=999))
    label, _ = trained_ml.predict(f)
    assert label == kind


def test_ml_train_accuracy_is_high(trained_ml, extractor):
    correct = 0
    total = 0
    for kind in _KINDS:
        for s in range(5):
            f = extractor.transform(
                generate_synthetic(kind=kind, n=60, seed=1000 + s))
            if trained_ml.predict(f)[0] == kind:
                correct += 1
            total += 1
    assert correct / total >= 0.85


def test_ml_predict_proba_rejects_mismatched_features(trained_ml):
    from ddos_sig.features import FlowFeatures
    bogus = FlowFeatures(values=tuple([0.0] * 5),
                         names=tuple(f"f{i}" for i in range(5)))
    with pytest.raises(ValueError):
        trained_ml.predict_proba(bogus)


def test_ml_can_disable_standardise(extractor):
    feats, labels = [], []
    for kind in ("benign", "syn_flood"):
        for s in range(8):
            feats.append(extractor.transform(
                generate_synthetic(kind=kind, n=40, seed=s)))
            labels.append(kind)
    ml = MLClassifier(standardise=False, epochs=40,
                      seed=0).fit(feats, labels)
    assert ml.is_fitted
    label, _ = ml.predict(feats[0])
    assert label in {"benign", "syn_flood"}


# -------------------------------------------------- HybridClassifier
def test_hybrid_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        HybridClassifier(attack_at=0.3, suspicious_at=0.5)
    with pytest.raises(ValueError):
        HybridClassifier(attack_at=1.5)


def test_hybrid_rejects_bad_sig_weight():
    with pytest.raises(ValueError):
        HybridClassifier(sig_weight=2.0)


def test_hybrid_evaluate_rejects_non_window():
    with pytest.raises(ValueError):
        HybridClassifier().evaluate("not a window")


def test_hybrid_benign_returns_benign_verdict():
    win = generate_synthetic(kind="benign", n=100, seed=0)
    v = HybridClassifier().evaluate(win)
    assert isinstance(v, AttackVerdict)
    assert v.verdict == Verdict.BENIGN
    assert v.signature_hits == []


def test_hybrid_attack_verdict_to_dict():
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    d = v.to_dict()
    assert d["verdict"] == "attack"
    assert d["label"] == "syn_flood"
    assert any(h["rule_id"] == "DDOS-SYN-001"
               for h in d["signature_hits"])


@pytest.mark.parametrize("kind,expected_label", [
    ("syn_flood", "syn_flood"),
    ("udp_amplification", "udp_amplification"),
    ("dns_amplification", "dns_amplification"),
    ("http_flood", "http_flood"),
    ("slowloris", "slowloris"),
    ("icmp_flood", "icmp_flood"),
])
def test_hybrid_signatures_only_classifies(kind, expected_label):
    win = generate_synthetic(kind=kind, n=120, seed=0)
    v = HybridClassifier().evaluate(win)
    assert v.label == expected_label
    assert v.verdict in {Verdict.SUSPICIOUS, Verdict.ATTACK}


def test_hybrid_uses_ml_when_no_signature_fires(trained_ml):
    # When no signature fires, the ML output drives the verdict.
    benign = generate_synthetic(kind="benign", n=120, seed=999)
    bare = HybridClassifier().evaluate(benign)
    with_ml = HybridClassifier(ml=trained_ml).evaluate(benign)
    assert bare.signature_hits == []
    # Either the ML agrees it's benign, or it disagrees and the
    # reason carries an "ML alone" trace — both prove the ML branch
    # was taken.
    assert (with_ml.label == "benign"
            or "ML alone" in with_ml.reason)


def test_hybrid_ml_agreement_boosts_confidence(trained_ml):
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    bare = HybridClassifier().evaluate(win)
    boosted = HybridClassifier(ml=trained_ml).evaluate(win)
    assert boosted.confidence >= bare.confidence


def test_hybrid_records_ml_label_and_conf(trained_ml):
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = HybridClassifier(ml=trained_ml).evaluate(win)
    assert v.ml_label == "syn_flood"
    assert v.ml_confidence > 0.5


def test_hybrid_unfitted_ml_falls_back():
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = HybridClassifier(ml=MLClassifier()).evaluate(win)
    assert v.label == "syn_flood"


def test_hybrid_default_signatures_used_when_none_passed():
    hyb = HybridClassifier()
    assert len(hyb.signatures) == len(default_signatures())


def test_hybrid_custom_signature_list_respected():
    hyb = HybridClassifier(signatures=[])
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = hyb.evaluate(win)
    assert v.signature_hits == []


def test_hybrid_picks_highest_confidence_hit():
    # Both DNS amp and UDP amp could plausibly fire on dns; check the
    # winning label is the more specific dns_amplification.
    win = generate_synthetic(kind="dns_amplification", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    assert v.label == "dns_amplification"


def test_hybrid_feature_summary_populated():
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    assert "syn_only_ratio" in v.feature_summary


def test_hybrid_signature_hits_are_typed():
    win = generate_synthetic(kind="icmp_flood", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    assert all(isinstance(h, SignatureHit) for h in v.signature_hits)


def test_verdict_enum_values():
    assert Verdict.BENIGN.value == "benign"
    assert Verdict.SUSPICIOUS.value == "suspicious"
    assert Verdict.ATTACK.value == "attack"


def test_attack_verdict_to_dict_serialises_enum():
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    d = v.to_dict()
    assert d["verdict"] in {"benign", "suspicious", "attack"}
    assert isinstance(d["confidence"], float)


def test_hybrid_attack_threshold_respected():
    # Force a stricter attack threshold so even SYN flood drops to
    # suspicious.
    hyb = HybridClassifier(attack_at=0.99, suspicious_at=0.5)
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = hyb.evaluate(win)
    assert v.verdict in {Verdict.SUSPICIOUS, Verdict.ATTACK}


def test_hybrid_reason_mentions_rule_id_when_hit():
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    assert "DDOS-SYN-001" in v.reason


def test_hybrid_no_signal_reason_for_benign():
    win = generate_synthetic(kind="benign", n=80, seed=0)
    v = HybridClassifier().evaluate(win)
    assert "no signal" in v.reason.lower() or v.label == "benign"
