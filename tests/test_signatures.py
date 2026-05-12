"""Tests for individual signatures."""
from __future__ import annotations

import pytest

from ddos_sig import (
    DnsAmplificationSignature,
    FlowFeatureExtractor,
    HttpFloodSignature,
    IcmpFloodSignature,
    SignatureHit,
    SlowlorisSignature,
    SynFloodSignature,
    UdpAmplificationSignature,
    default_signatures,
    generate_synthetic,
)
from ddos_sig.signatures import SignatureRule


# ----------------------------------------------------- defaults
def test_default_signatures_returns_six_rules():
    sigs = default_signatures()
    assert len(sigs) == 6
    assert all(isinstance(s, SignatureRule) for s in sigs)


def test_default_signatures_unique_rule_ids():
    sigs = default_signatures()
    ids = [s.rule_id for s in sigs]
    assert len(set(ids)) == len(ids)


def test_default_signatures_dns_before_udp():
    # Hybrid prefers list order on ties, and DNS amp must win over
    # the more generic UDP amp.
    ids = [s.rule_id for s in default_signatures()]
    assert ids.index("DDOS-DNSAMP-001") < ids.index("DDOS-UDPAMP-001")


# ----------------------------------------------------- shared
def test_signature_check_rejects_non_window():
    with pytest.raises(ValueError):
        SynFloodSignature().check("not a window")


def test_signature_lazily_extracts_features_when_omitted():
    sig = SynFloodSignature()
    win = generate_synthetic(kind="syn_flood", n=80, seed=0)
    hit = sig.check(win)  # no features arg
    assert isinstance(hit, SignatureHit)


# ----------------------------------------------------- per-rule
def _hit(sig, kind, n=80):
    win = generate_synthetic(kind=kind, n=n, seed=0)
    feats = FlowFeatureExtractor().transform(win)
    return sig.check(win, feats)


def test_syn_flood_fires_on_syn_flood():
    h = _hit(SynFloodSignature(), "syn_flood")
    assert h is not None
    assert h.label == "syn_flood"
    assert h.rule_id == "DDOS-SYN-001"
    assert 0 < h.confidence <= 1.0
    assert "syn_only_ratio" in h.evidence


def test_syn_flood_silent_on_benign():
    assert _hit(SynFloodSignature(), "benign") is None


def test_syn_flood_silent_on_http_flood():
    assert _hit(SynFloodSignature(), "http_flood") is None


def test_udp_amp_fires_on_udp_amplification():
    h = _hit(UdpAmplificationSignature(), "udp_amplification")
    assert h is not None
    assert h.rule_id == "DDOS-UDPAMP-001"
    assert h.label == "udp_amplification"


def test_udp_amp_silent_on_benign():
    assert _hit(UdpAmplificationSignature(), "benign") is None


def test_dns_amp_fires_on_dns_amp():
    h = _hit(DnsAmplificationSignature(), "dns_amplification")
    assert h is not None
    assert h.rule_id == "DDOS-DNSAMP-001"


def test_dns_amp_silent_on_generic_udp_amp():
    # Generic UDP amp uses NTP, not DNS — DNS rule should not fire.
    assert _hit(DnsAmplificationSignature(),
                "udp_amplification") is None


def test_http_flood_fires_on_http_flood():
    h = _hit(HttpFloodSignature(), "http_flood")
    assert h is not None
    assert h.rule_id == "DDOS-HTTP-001"


def test_http_flood_silent_on_syn_flood():
    # SYN flood matches port 80 too but should be vetoed by
    # syn_only_ratio_max.
    assert _hit(HttpFloodSignature(), "syn_flood") is None


def test_slowloris_fires_on_slowloris():
    h = _hit(SlowlorisSignature(), "slowloris")
    assert h is not None
    assert h.rule_id == "DDOS-SLOWLORIS-001"
    assert h.evidence["mean_duration"] >= 60.0


def test_slowloris_silent_on_http_flood():
    assert _hit(SlowlorisSignature(), "http_flood") is None


def test_icmp_flood_fires_on_icmp_flood():
    h = _hit(IcmpFloodSignature(), "icmp_flood")
    assert h is not None
    assert h.rule_id == "DDOS-ICMP-001"


def test_icmp_flood_silent_on_benign():
    assert _hit(IcmpFloodSignature(), "benign") is None


# ----------------------------------------------------- thresholds
def test_syn_flood_threshold_tuning_can_disable():
    sig = SynFloodSignature(syn_only_ratio_min=0.999,
                            flows_per_sec_min=10000.0,
                            small_packet_ratio_min=0.99)
    assert _hit(sig, "syn_flood", n=80) is None


def test_udp_amp_threshold_tuning_lets_lower_amp_pass():
    sig = UdpAmplificationSignature(udp_ratio_min=0.5,
                                    amp_ratio_min=2.0)
    assert _hit(sig, "udp_amplification") is not None


def test_http_flood_threshold_blocks_low_http_share():
    sig = HttpFloodSignature(http_share_min=0.99,
                             flows_per_sec_min=1.0,
                             src_ip_diversity_max=10.0,
                             syn_only_ratio_max=1.0)
    # Should still fire because http_share for http_flood is 1.0.
    assert _hit(sig, "http_flood") is not None


def test_slowloris_threshold_can_disable():
    sig = SlowlorisSignature(mean_duration_min=10000.0,
                             http_share_min=0.0,
                             mean_bytes_per_flow_max=10000.0)
    assert _hit(sig, "slowloris") is None


def test_icmp_flood_threshold_can_disable():
    sig = IcmpFloodSignature(icmp_ratio_min=0.99,
                             flows_per_sec_min=1e9)
    assert _hit(sig, "icmp_flood") is None


# -------------------------------------------------- SignatureHit
def test_signature_hit_to_dict_round_trip():
    h = SignatureHit(rule_id="X-1", label="x",
                     confidence=0.5, evidence={"a": 1})
    d = h.to_dict()
    assert d["rule_id"] == "X-1"
    assert d["evidence"] == {"a": 1}


def test_signature_hit_confidence_in_unit_interval():
    h = _hit(SynFloodSignature(), "syn_flood")
    assert 0 <= h.confidence <= 1.0


# -------------------------------------------------- comprehensive
@pytest.mark.parametrize("kind,rule,sig_cls", [
    ("syn_flood", "DDOS-SYN-001", SynFloodSignature),
    ("udp_amplification", "DDOS-UDPAMP-001",
     UdpAmplificationSignature),
    ("dns_amplification", "DDOS-DNSAMP-001",
     DnsAmplificationSignature),
    ("http_flood", "DDOS-HTTP-001", HttpFloodSignature),
    ("slowloris", "DDOS-SLOWLORIS-001", SlowlorisSignature),
    ("icmp_flood", "DDOS-ICMP-001", IcmpFloodSignature),
])
def test_each_signature_fires_on_its_kind(kind, rule, sig_cls):
    h = _hit(sig_cls(), kind)
    assert h is not None
    assert h.rule_id == rule


def test_no_signature_fires_on_benign():
    win = generate_synthetic(kind="benign", n=80, seed=0)
    feats = FlowFeatureExtractor().transform(win)
    for sig in default_signatures():
        assert sig.check(win, feats) is None, sig.rule_id
