"""Feature extraction for flow windows."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .flows import FlowWindow, PROTO_ICMP, PROTO_TCP, PROTO_UDP


# Canonical feature ordering. Persisted alongside any fitted model.
FEATURE_NAMES: tuple[str, ...] = (
    "n_flows",
    "flows_per_sec",
    "unique_src_ips",
    "src_ip_entropy",
    "unique_dst_ports",
    "tcp_ratio",
    "udp_ratio",
    "icmp_ratio",
    "syn_only_ratio",
    "syn_to_ack_ratio",
    "mean_duration",
    "max_duration",
    "mean_bytes_per_flow",
    "mean_packets_per_flow",
    "fwd_to_bwd_byte_ratio",
    "bytes_per_packet_mean",
    "small_packet_ratio",
    "amp_ratio",  # bwd_bytes / fwd_bytes (large means amplification)
    "dns_share",
    "http_share",
)


@dataclass(frozen=True)
class FlowFeatures:
    values: tuple[float, ...]
    names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        if len(self.values) != len(self.names):
            raise ValueError(
                f"values length {len(self.values)} != "
                f"names length {len(self.names)}")

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.values))


def _entropy(values: list[str]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    n = len(values)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


class FlowFeatureExtractor:
    """Convert a :class:`FlowWindow` into a numeric vector."""

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    def transform(self, window: FlowWindow) -> FlowFeatures:
        if not isinstance(window, FlowWindow):
            raise ValueError("window must be a FlowWindow")
        flows = window.flows
        n = len(flows)
        if n == 0:
            return FlowFeatures(values=tuple(0.0 for _ in FEATURE_NAMES))
        duration = max(window.duration, 1e-3)
        flows_per_sec = n / duration
        srcs = [f.src_ip for f in flows]
        unique_src = len(set(srcs))
        unique_dst_ports = len({f.dst_port for f in flows})
        tcp = sum(1 for f in flows if f.protocol == PROTO_TCP)
        udp = sum(1 for f in flows if f.protocol == PROTO_UDP)
        icmp = sum(1 for f in flows if f.protocol == PROTO_ICMP)
        syn_only = sum(1 for f in flows
                       if "SYN" in f.flags and "ACK" not in f.flags
                       and "FIN" not in f.flags)
        syn = sum(1 for f in flows if "SYN" in f.flags)
        ack = sum(1 for f in flows if "ACK" in f.flags)
        durations = [f.duration for f in flows]
        bytes_per_flow = [f.total_bytes for f in flows]
        packets_per_flow = [f.total_packets for f in flows]
        fwd_bytes = sum(f.bytes_fwd for f in flows)
        bwd_bytes = sum(f.bytes_bwd for f in flows)
        small = sum(1 for f in flows if f.total_bytes <= 80)
        bytes_per_packet = [
            f.total_bytes / f.total_packets if f.total_packets > 0
            else 0.0 for f in flows]
        dns = sum(1 for f in flows if (f.dst_port == 53
                                       or f.dst_service == "dns"))
        http = sum(1 for f in flows if (f.dst_port in (80, 8080,)
                                        or f.dst_service == "http"))

        def safe_ratio(num: float, den: float) -> float:
            return num / den if den > 0 else 0.0

        amp_ratio = safe_ratio(bwd_bytes, fwd_bytes if fwd_bytes > 0
                               else bwd_bytes + 1)
        # If bwd > fwd we're seeing amplification (server -> spoofed
        # victim is bigger than attacker -> server). Cap to 100x.
        amp_ratio = min(amp_ratio, 100.0)
        # In our synthetic udp/dns amp generators, the *flow* is
        # server -> reflector with bytes_fwd >> bytes_bwd, so the
        # amplification is reflected as fwd/bwd. Use both directions:
        amp_ratio = max(amp_ratio,
                        min(safe_ratio(fwd_bytes, bwd_bytes), 100.0))

        values = (
            float(n),
            float(flows_per_sec),
            float(unique_src),
            float(_entropy(srcs)),
            float(unique_dst_ports),
            float(tcp / n),
            float(udp / n),
            float(icmp / n),
            float(syn_only / n),
            float(safe_ratio(syn, ack if ack > 0 else 1)),
            float(sum(durations) / n),
            float(max(durations)),
            float(sum(bytes_per_flow) / n),
            float(sum(packets_per_flow) / n),
            float(safe_ratio(fwd_bytes, bwd_bytes if bwd_bytes > 0
                             else 1)),
            float(sum(bytes_per_packet) / n),
            float(small / n),
            float(amp_ratio),
            float(dns / n),
            float(http / n),
        )
        return FlowFeatures(values=values)

    def transform_many(self,
                       windows: list[FlowWindow]) -> list[FlowFeatures]:
        return [self.transform(w) for w in windows]
