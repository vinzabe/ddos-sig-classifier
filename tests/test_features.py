"""Tests for FlowFeatureExtractor."""
from __future__ import annotations

import pytest

from ddos_sig import (
    FEATURE_NAMES,
    FlowFeatureExtractor,
    FlowFeatures,
    FlowRecord,
    FlowWindow,
    generate_synthetic,
)


def test_feature_names_count_is_20():
    assert len(FEATURE_NAMES) == 20


def test_feature_names_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_extractor_returns_flow_features(extractor, benign_window):
    f = extractor.transform(benign_window)
    assert isinstance(f, FlowFeatures)
    assert f.names == FEATURE_NAMES
    assert len(f.values) == 20


def test_extractor_rejects_non_window(extractor):
    with pytest.raises(ValueError):
        extractor.transform("not a window")


def test_features_dict_keys_match_names(extractor, benign_window):
    f = extractor.transform(benign_window)
    assert set(f.as_dict().keys()) == set(FEATURE_NAMES)


def test_empty_window_returns_zero_vector(extractor):
    w = FlowWindow(flows=[])
    f = extractor.transform(w)
    assert all(v == 0.0 for v in f.values)


def test_flowfeatures_rejects_length_mismatch():
    with pytest.raises(ValueError):
        FlowFeatures(values=(1.0, 2.0))


def test_transform_many(extractor):
    ws = [generate_synthetic(kind="benign", n=5, seed=i)
          for i in range(3)]
    out = extractor.transform_many(ws)
    assert len(out) == 3
    assert all(isinstance(f, FlowFeatures) for f in out)


def test_syn_flood_high_syn_only_ratio(extractor):
    f = extractor.transform(
        generate_synthetic(kind="syn_flood", n=80, seed=0))
    assert f.as_dict()["syn_only_ratio"] >= 0.99


def test_syn_flood_high_flows_per_sec(extractor):
    f = extractor.transform(
        generate_synthetic(kind="syn_flood", n=80, seed=0))
    assert f.as_dict()["flows_per_sec"] > 50


def test_syn_flood_small_packet_ratio_high(extractor):
    f = extractor.transform(
        generate_synthetic(kind="syn_flood", n=80, seed=0))
    assert f.as_dict()["small_packet_ratio"] >= 0.9


def test_udp_amp_high_udp_ratio(extractor):
    f = extractor.transform(
        generate_synthetic(kind="udp_amplification", n=50, seed=0))
    d = f.as_dict()
    assert d["udp_ratio"] >= 0.99
    assert d["amp_ratio"] >= 5.0


def test_dns_amp_high_dns_share(extractor):
    f = extractor.transform(
        generate_synthetic(kind="dns_amplification", n=50, seed=0))
    d = f.as_dict()
    assert d["dns_share"] >= 0.99
    assert d["amp_ratio"] >= 8.0


def test_icmp_flood_high_icmp_ratio(extractor):
    f = extractor.transform(
        generate_synthetic(kind="icmp_flood", n=50, seed=0))
    assert f.as_dict()["icmp_ratio"] >= 0.99


def test_http_flood_high_http_share(extractor):
    f = extractor.transform(
        generate_synthetic(kind="http_flood", n=80, seed=0))
    assert f.as_dict()["http_share"] >= 0.99


def test_slowloris_long_mean_duration(extractor):
    f = extractor.transform(
        generate_synthetic(kind="slowloris", n=10, seed=0))
    assert f.as_dict()["mean_duration"] >= 200.0


def test_benign_low_syn_only_ratio(extractor, benign_window):
    f = extractor.transform(benign_window)
    assert f.as_dict()["syn_only_ratio"] <= 0.2


def test_unique_src_ip_count_matches(extractor):
    flows = [
        FlowRecord(src_ip=f"10.0.0.{i}", dst_ip="10.0.0.99",
                   src_port=1024 + i, dst_port=80, protocol="tcp",
                   bytes_fwd=100, packets_fwd=1,
                   start_ts=0.0, end_ts=0.5)
        for i in range(5)]
    w = FlowWindow(flows=flows)
    f = extractor.transform(w)
    assert f.as_dict()["unique_src_ips"] == 5


def test_protocol_ratios_sum_to_one(extractor, benign_window):
    f = extractor.transform(benign_window)
    d = f.as_dict()
    s = d["tcp_ratio"] + d["udp_ratio"] + d["icmp_ratio"]
    assert abs(s - 1.0) < 1e-6


def test_extractor_feature_names_property(extractor):
    assert extractor.feature_names == FEATURE_NAMES


def test_amp_ratio_is_capped(extractor):
    flows = [FlowRecord(
        src_ip="10.0.0.1", dst_ip="10.0.0.2",
        src_port=1024, dst_port=53, protocol="udp",
        bytes_fwd=1_000_000, bytes_bwd=1, packets_fwd=10,
        packets_bwd=1, start_ts=0.0, end_ts=0.1,
        dst_service="dns")]
    w = FlowWindow(flows=flows)
    f = extractor.transform(w)
    assert f.as_dict()["amp_ratio"] <= 100.0
