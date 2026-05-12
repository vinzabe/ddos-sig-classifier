"""FlowRecord and synthetic flow generators.

A :class:`FlowRecord` is a single 5-tuple bidirectional flow with
duration and counters. A :class:`FlowWindow` groups flows that share
a time window for feature extraction.

The :func:`generate_synthetic` helper produces deterministic
benign / SYN-flood / UDP-amp / HTTP-flood / Slowloris / DNS-amp /
ICMP-flood batches so the rest of the toolkit has labelled data
to fit and test against without any pcap dependencies.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Iterable


PROTO_TCP = "tcp"
PROTO_UDP = "udp"
PROTO_ICMP = "icmp"

# TCP flag short names accepted in :class:`FlowRecord.flags`.
TCP_FLAGS: set[str] = {"SYN", "ACK", "FIN", "RST", "PSH", "URG"}


@dataclass(frozen=True)
class FlowRecord:
    """A single bidirectional network flow.

    Attributes
    ----------
    src_ip / dst_ip:
        IPv4 / IPv6 string addresses.
    src_port / dst_port:
        TCP/UDP port numbers (0 for ICMP).
    protocol:
        ``"tcp"``, ``"udp"`` or ``"icmp"``.
    bytes_fwd / bytes_bwd:
        Forward / reverse byte counts.
    packets_fwd / packets_bwd:
        Forward / reverse packet counts.
    start_ts / end_ts:
        Unix timestamps (seconds, float).
    flags:
        Set of TCP flags observed (uppercase short names).
    dst_service:
        Optional protocol name (``"http"``, ``"https"``, ``"dns"``…).
    """

    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    bytes_fwd: int = 0
    bytes_bwd: int = 0
    packets_fwd: int = 0
    packets_bwd: int = 0
    start_ts: float = 0.0
    end_ts: float = 0.0
    flags: frozenset[str] = field(default_factory=frozenset)
    dst_service: str = ""

    def __post_init__(self) -> None:
        if not self.src_ip or not self.dst_ip:
            raise ValueError("src_ip and dst_ip must be non-empty")
        if not 0 <= int(self.src_port) <= 65535:
            raise ValueError("src_port must be in [0, 65535]")
        if not 0 <= int(self.dst_port) <= 65535:
            raise ValueError("dst_port must be in [0, 65535]")
        if self.protocol not in {PROTO_TCP, PROTO_UDP, PROTO_ICMP}:
            raise ValueError(
                f"protocol must be tcp/udp/icmp, got {self.protocol!r}")
        for c in (self.bytes_fwd, self.bytes_bwd,
                  self.packets_fwd, self.packets_bwd):
            if int(c) < 0:
                raise ValueError("byte/packet counts must be >= 0")
        if self.end_ts < self.start_ts:
            raise ValueError("end_ts must be >= start_ts")
        if not isinstance(self.flags, frozenset):
            raise ValueError("flags must be a frozenset")
        bad = {f for f in self.flags if f not in TCP_FLAGS}
        if bad:
            raise ValueError(f"unknown TCP flags: {sorted(bad)}")

    @property
    def duration(self) -> float:
        return float(self.end_ts - self.start_ts)

    @property
    def total_bytes(self) -> int:
        return int(self.bytes_fwd + self.bytes_bwd)

    @property
    def total_packets(self) -> int:
        return int(self.packets_fwd + self.packets_bwd)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = sorted(self.flags)
        return d


@dataclass
class FlowWindow:
    """A window of flows for feature extraction."""

    flows: list[FlowRecord] = field(default_factory=list)
    window_start: float = 0.0
    window_end: float = 0.0
    label: str = ""  # optional ground-truth label for training

    def __post_init__(self) -> None:
        if not isinstance(self.flows, list):
            raise ValueError("flows must be a list of FlowRecord")
        for f in self.flows:
            if not isinstance(f, FlowRecord):
                raise ValueError(
                    "every entry in flows must be a FlowRecord")
        if self.window_end < self.window_start:
            raise ValueError("window_end must be >= window_start")
        # Auto-derive window bounds when the caller did not set them.
        if self.flows and self.window_start == 0.0 \
                and self.window_end == 0.0:
            self.window_start = min(f.start_ts for f in self.flows)
            self.window_end = max(f.end_ts for f in self.flows)

    def __len__(self) -> int:
        return len(self.flows)

    @property
    def duration(self) -> float:
        return float(self.window_end - self.window_start)


# ----------------------------------------------------- synth helpers
def _rand_src_ip(rng: random.Random) -> str:
    return f"{rng.randint(1, 254)}.{rng.randint(0, 255)}." \
           f"{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def _make(
    rng: random.Random, *, src_ip: str | None = None,
    dst_ip: str = "10.0.0.10", src_port: int | None = None,
    dst_port: int = 80, protocol: str = PROTO_TCP,
    bytes_fwd: int = 0, bytes_bwd: int = 0,
    packets_fwd: int = 1, packets_bwd: int = 0,
    duration: float = 0.5, ts: float = 0.0,
    flags: Iterable[str] = (), dst_service: str = "",
) -> FlowRecord:
    return FlowRecord(
        src_ip=src_ip or _rand_src_ip(rng),
        dst_ip=dst_ip,
        src_port=(src_port if src_port is not None
                  else rng.randint(1024, 65535)),
        dst_port=dst_port, protocol=protocol,
        bytes_fwd=bytes_fwd, bytes_bwd=bytes_bwd,
        packets_fwd=packets_fwd, packets_bwd=packets_bwd,
        start_ts=ts, end_ts=ts + duration,
        flags=frozenset(flags), dst_service=dst_service)


def _benign_window(rng: random.Random, n: int) -> FlowWindow:
    flows: list[FlowRecord] = []
    for i in range(n):
        ts = i * 0.1
        flows.append(_make(
            rng, dst_port=rng.choice([80, 443, 8080]),
            bytes_fwd=rng.randint(200, 4000),
            bytes_bwd=rng.randint(200, 8000),
            packets_fwd=rng.randint(2, 12),
            packets_bwd=rng.randint(2, 14),
            duration=rng.uniform(0.2, 1.5), ts=ts,
            flags=("SYN", "ACK", "FIN"),
            dst_service="https"))
    return FlowWindow(flows=flows, label="benign")


def _syn_flood_window(rng: random.Random, n: int) -> FlowWindow:
    flows = []
    for i in range(n):
        flows.append(_make(
            rng, dst_port=80, bytes_fwd=64, bytes_bwd=0,
            packets_fwd=1, packets_bwd=0, duration=0.001,
            ts=i * 0.005, flags=("SYN",), dst_service="http"))
    return FlowWindow(flows=flows, label="syn_flood")


def _udp_amp_window(rng: random.Random, n: int) -> FlowWindow:
    # Generic UDP reflection (NTP monlist style) — not DNS.
    flows = []
    for i in range(n):
        flows.append(_make(
            rng, src_ip="10.0.0.10",  # spoofed victim as src
            dst_ip=_rand_src_ip(rng), dst_port=123,
            protocol=PROTO_UDP,
            bytes_fwd=4096, bytes_bwd=64,
            packets_fwd=4, packets_bwd=1,
            duration=0.01, ts=i * 0.01, dst_service="ntp"))
    return FlowWindow(flows=flows, label="udp_amplification")


def _http_flood_window(rng: random.Random, n: int) -> FlowWindow:
    flows = []
    for i in range(n):
        flows.append(_make(
            rng, src_ip=f"172.16.0.{i % 8}",
            dst_port=80, bytes_fwd=300, bytes_bwd=200,
            packets_fwd=4, packets_bwd=4, duration=0.05,
            ts=i * 0.01, flags=("SYN", "ACK", "PSH"),
            dst_service="http"))
    return FlowWindow(flows=flows, label="http_flood")


def _slowloris_window(rng: random.Random, n: int) -> FlowWindow:
    flows = []
    for i in range(n):
        flows.append(_make(
            rng, dst_port=80, bytes_fwd=200, bytes_bwd=0,
            packets_fwd=20, packets_bwd=0, duration=300.0,
            ts=i * 0.5, flags=("SYN", "ACK"),
            dst_service="http"))
    return FlowWindow(flows=flows, label="slowloris")


def _dns_amp_window(rng: random.Random, n: int) -> FlowWindow:
    flows = []
    for i in range(n):
        flows.append(_make(
            rng, src_ip="10.0.0.10",
            dst_ip=_rand_src_ip(rng), dst_port=53,
            protocol=PROTO_UDP, bytes_fwd=4500, bytes_bwd=64,
            packets_fwd=3, packets_bwd=1,
            duration=0.01, ts=i * 0.005, dst_service="dns"))
    return FlowWindow(flows=flows, label="dns_amplification")


def _icmp_flood_window(rng: random.Random, n: int) -> FlowWindow:
    flows = []
    for i in range(n):
        flows.append(_make(
            rng, dst_port=0, src_port=0,
            protocol=PROTO_ICMP, bytes_fwd=64, bytes_bwd=0,
            packets_fwd=1, packets_bwd=0, duration=0.001,
            ts=i * 0.001))
    return FlowWindow(flows=flows, label="icmp_flood")


_KIND_FNS = {
    "benign": _benign_window,
    "syn_flood": _syn_flood_window,
    "udp_amplification": _udp_amp_window,
    "http_flood": _http_flood_window,
    "slowloris": _slowloris_window,
    "dns_amplification": _dns_amp_window,
    "icmp_flood": _icmp_flood_window,
}


def generate_synthetic(kind: str = "benign", *, n: int = 100,
                       seed: int = 0) -> FlowWindow:
    """Build a deterministic synthetic flow window of the given kind.

    ``kind`` must be one of ``benign``, ``syn_flood``,
    ``udp_amplification``, ``http_flood``, ``slowloris``,
    ``dns_amplification``, ``icmp_flood``.
    """
    if kind not in _KIND_FNS:
        raise ValueError(
            f"unknown kind {kind!r}; valid: {sorted(_KIND_FNS)}")
    if n <= 0:
        raise ValueError("n must be > 0")
    return _KIND_FNS[kind](random.Random(seed), n)
