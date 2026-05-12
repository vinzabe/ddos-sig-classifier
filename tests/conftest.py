"""Shared fixtures."""
from __future__ import annotations

import pytest

from ddos_sig import (
    FlowFeatureExtractor,
    MLClassifier,
    generate_synthetic,
)


_KINDS = (
    "benign", "syn_flood", "udp_amplification", "http_flood",
    "slowloris", "dns_amplification", "icmp_flood",
)


@pytest.fixture
def extractor():
    return FlowFeatureExtractor()


@pytest.fixture
def benign_window():
    return generate_synthetic(kind="benign", n=120, seed=0)


@pytest.fixture
def syn_window():
    return generate_synthetic(kind="syn_flood", n=120, seed=0)


@pytest.fixture
def udp_amp_window():
    return generate_synthetic(kind="udp_amplification", n=120, seed=0)


@pytest.fixture
def dns_amp_window():
    return generate_synthetic(kind="dns_amplification", n=120, seed=0)


@pytest.fixture
def http_flood_window():
    return generate_synthetic(kind="http_flood", n=120, seed=0)


@pytest.fixture
def slowloris_window():
    return generate_synthetic(kind="slowloris", n=120, seed=0)


@pytest.fixture
def icmp_window():
    return generate_synthetic(kind="icmp_flood", n=120, seed=0)


@pytest.fixture(scope="session")
def trained_ml():
    ext = FlowFeatureExtractor()
    feats, labels = [], []
    for kind in _KINDS:
        # Train across a couple of window sizes so the ML doesn't
        # over-fit to a single n for absolute counts (n_flows etc.).
        for n in (60, 80, 120):
            for s in range(6):
                w = generate_synthetic(kind=kind, n=n, seed=s)
                feats.append(ext.transform(w))
                labels.append(kind)
    return MLClassifier(epochs=80, seed=0).fit(feats, labels)
