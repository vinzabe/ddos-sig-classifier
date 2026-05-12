"""Tests for FlowRecord, FlowWindow and synthetic generators."""
from __future__ import annotations

import pytest

from ddos_sig import FlowRecord, FlowWindow, generate_synthetic
from ddos_sig.flows import PROTO_ICMP, PROTO_TCP, PROTO_UDP


# ----------------------------------------------------- FlowRecord
def _make(**kw):
    base = dict(src_ip="10.0.0.1", dst_ip="10.0.0.2",
                src_port=12345, dst_port=80, protocol="tcp",
                bytes_fwd=100, bytes_bwd=200,
                packets_fwd=1, packets_bwd=2,
                start_ts=0.0, end_ts=1.0,
                flags=frozenset({"SYN", "ACK"}))
    base.update(kw)
    return FlowRecord(**base)


def test_flowrecord_basic_props():
    f = _make()
    assert f.duration == 1.0
    assert f.total_bytes == 300
    assert f.total_packets == 3
    assert "SYN" in f.flags


def test_flowrecord_to_dict_sorts_flags():
    f = _make(flags=frozenset({"FIN", "SYN", "ACK"}))
    d = f.to_dict()
    assert d["flags"] == ["ACK", "FIN", "SYN"]


def test_flowrecord_rejects_empty_ip():
    with pytest.raises(ValueError):
        _make(src_ip="")
    with pytest.raises(ValueError):
        _make(dst_ip="")


def test_flowrecord_rejects_bad_port():
    with pytest.raises(ValueError):
        _make(src_port=-1)
    with pytest.raises(ValueError):
        _make(dst_port=99999)


def test_flowrecord_rejects_bad_protocol():
    with pytest.raises(ValueError):
        _make(protocol="sctp")


def test_flowrecord_rejects_negative_counters():
    with pytest.raises(ValueError):
        _make(bytes_fwd=-1)
    with pytest.raises(ValueError):
        _make(packets_bwd=-5)


def test_flowrecord_rejects_negative_duration():
    with pytest.raises(ValueError):
        _make(start_ts=10.0, end_ts=5.0)


def test_flowrecord_rejects_unknown_flag():
    with pytest.raises(ValueError):
        _make(flags=frozenset({"FOO"}))


def test_flowrecord_rejects_non_frozenset_flags():
    with pytest.raises(ValueError):
        _make(flags={"SYN"})


def test_flowrecord_is_frozen():
    f = _make()
    with pytest.raises(Exception):
        f.src_ip = "1.2.3.4"


# ----------------------------------------------------- FlowWindow
def test_flowwindow_auto_bounds():
    flows = [_make(start_ts=1.0, end_ts=2.0),
             _make(start_ts=3.0, end_ts=5.0)]
    w = FlowWindow(flows=flows)
    assert w.window_start == 1.0
    assert w.window_end == 5.0
    assert w.duration == 4.0
    assert len(w) == 2


def test_flowwindow_explicit_bounds_preserved():
    flows = [_make(start_ts=1.0, end_ts=2.0)]
    w = FlowWindow(flows=flows, window_start=0.0, window_end=10.0)
    assert w.window_end == 10.0


def test_flowwindow_empty_default_zero_bounds():
    w = FlowWindow(flows=[])
    assert w.window_start == 0.0
    assert w.window_end == 0.0
    assert len(w) == 0


def test_flowwindow_rejects_bad_bounds():
    with pytest.raises(ValueError):
        FlowWindow(flows=[], window_start=10.0, window_end=1.0)


def test_flowwindow_rejects_non_flow_entries():
    with pytest.raises(ValueError):
        FlowWindow(flows=[1, 2, 3])


def test_flowwindow_rejects_non_list_flows():
    with pytest.raises(ValueError):
        FlowWindow(flows=(_make(),))


# ---------------------------------------------------- generators
@pytest.mark.parametrize("kind", [
    "benign", "syn_flood", "udp_amplification",
    "http_flood", "slowloris", "dns_amplification", "icmp_flood",
])
def test_generate_synthetic_basic(kind):
    w = generate_synthetic(kind=kind, n=20, seed=0)
    assert isinstance(w, FlowWindow)
    assert len(w) == 20
    assert w.label == kind


def test_generate_synthetic_deterministic():
    a = generate_synthetic(kind="syn_flood", n=10, seed=7)
    b = generate_synthetic(kind="syn_flood", n=10, seed=7)
    assert [f.to_dict() for f in a.flows] == [
        f.to_dict() for f in b.flows]


def test_generate_synthetic_different_seeds_differ():
    a = generate_synthetic(kind="benign", n=10, seed=1)
    b = generate_synthetic(kind="benign", n=10, seed=2)
    assert [f.src_ip for f in a.flows] != [
        f.src_ip for f in b.flows]


def test_generate_synthetic_unknown_kind():
    with pytest.raises(ValueError):
        generate_synthetic(kind="not-a-thing", n=5)


def test_generate_synthetic_rejects_bad_n():
    with pytest.raises(ValueError):
        generate_synthetic(kind="benign", n=0)
    with pytest.raises(ValueError):
        generate_synthetic(kind="benign", n=-3)


def test_synthetic_syn_flood_has_only_syn_flag():
    w = generate_synthetic(kind="syn_flood", n=15, seed=0)
    for f in w.flows:
        assert f.flags == frozenset({"SYN"})
        assert f.protocol == PROTO_TCP


def test_synthetic_udp_amp_is_udp_with_amplification():
    w = generate_synthetic(kind="udp_amplification", n=10, seed=0)
    for f in w.flows:
        assert f.protocol == PROTO_UDP
        assert f.bytes_fwd > f.bytes_bwd * 2


def test_synthetic_dns_amp_targets_port_53():
    w = generate_synthetic(kind="dns_amplification", n=10, seed=0)
    for f in w.flows:
        assert f.dst_port == 53
        assert f.dst_service == "dns"


def test_synthetic_icmp_flood_protocol():
    w = generate_synthetic(kind="icmp_flood", n=10, seed=0)
    for f in w.flows:
        assert f.protocol == PROTO_ICMP


def test_synthetic_slowloris_long_duration():
    w = generate_synthetic(kind="slowloris", n=5, seed=0)
    for f in w.flows:
        assert f.duration >= 60.0


def test_synthetic_http_flood_targets_port_80():
    w = generate_synthetic(kind="http_flood", n=10, seed=0)
    for f in w.flows:
        assert f.dst_port == 80


def test_synthetic_window_has_nonzero_duration():
    w = generate_synthetic(kind="syn_flood", n=20, seed=0)
    assert w.duration > 0
