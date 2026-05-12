"""DDoS signature rules.

Each rule inspects a :class:`FlowWindow` (and the corresponding
:class:`FlowFeatures` when given) and returns a :class:`SignatureHit`
or ``None``. A hit carries:

- ``rule_id`` and ``label`` (e.g. ``"DDOS-SYN-001"`` / ``"syn_flood"``);
- ``confidence`` in [0, 1];
- ``evidence`` — a small dict explaining which threshold tripped.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

from .features import FlowFeatures
from .flows import FlowWindow, PROTO_ICMP


@dataclass(frozen=True)
class SignatureHit:
    rule_id: str
    label: str
    confidence: float
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class SignatureRule:
    """Base class for DDoS signatures."""

    rule_id: str = "DDOS-BASE-000"
    label: str = "unknown"

    # ------------------------------------------------------- API
    def check(self, window: FlowWindow,
              features: FlowFeatures | None = None
              ) -> SignatureHit | None:
        if not isinstance(window, FlowWindow):
            raise ValueError("window must be a FlowWindow")
        if features is None:
            from .features import FlowFeatureExtractor
            features = FlowFeatureExtractor().transform(window)
        return self._check(window, features)

    def _check(self, window: FlowWindow,
               features: FlowFeatures) -> SignatureHit | None:
        raise NotImplementedError


# ---------------------------------------------------- SYN flood
class SynFloodSignature(SignatureRule):
    rule_id = "DDOS-SYN-001"
    label = "syn_flood"

    def __init__(self, *, syn_only_ratio_min: float = 0.6,
                 flows_per_sec_min: float = 50.0,
                 small_packet_ratio_min: float = 0.7) -> None:
        self.syn_only_ratio_min = syn_only_ratio_min
        self.flows_per_sec_min = flows_per_sec_min
        self.small_packet_ratio_min = small_packet_ratio_min

    def _check(self, window, features):
        d = features.as_dict()
        if (d["syn_only_ratio"] >= self.syn_only_ratio_min and
                d["flows_per_sec"] >= self.flows_per_sec_min and
                d["small_packet_ratio"]
                    >= self.small_packet_ratio_min):
            conf = min(1.0, 0.4 + 0.6 * d["syn_only_ratio"])
            return SignatureHit(
                rule_id=self.rule_id, label=self.label,
                confidence=round(conf, 4),
                evidence={
                    "syn_only_ratio": d["syn_only_ratio"],
                    "flows_per_sec": d["flows_per_sec"],
                    "small_packet_ratio": d["small_packet_ratio"],
                })
        return None


# -------------------------------------------- UDP amplification
class UdpAmplificationSignature(SignatureRule):
    rule_id = "DDOS-UDPAMP-001"
    label = "udp_amplification"

    def __init__(self, *, udp_ratio_min: float = 0.7,
                 amp_ratio_min: float = 5.0) -> None:
        self.udp_ratio_min = udp_ratio_min
        self.amp_ratio_min = amp_ratio_min

    def _check(self, window, features):
        d = features.as_dict()
        if (d["udp_ratio"] >= self.udp_ratio_min and
                d["amp_ratio"] >= self.amp_ratio_min):
            conf = min(1.0, 0.5 + 0.05 * d["amp_ratio"])
            return SignatureHit(
                rule_id=self.rule_id, label=self.label,
                confidence=round(conf, 4),
                evidence={"udp_ratio": d["udp_ratio"],
                          "amp_ratio": d["amp_ratio"]})
        return None


# --------------------------------------------- DNS amplification
class DnsAmplificationSignature(SignatureRule):
    rule_id = "DDOS-DNSAMP-001"
    label = "dns_amplification"

    def __init__(self, *, dns_share_min: float = 0.7,
                 amp_ratio_min: float = 8.0) -> None:
        self.dns_share_min = dns_share_min
        self.amp_ratio_min = amp_ratio_min

    def _check(self, window, features):
        d = features.as_dict()
        if (d["dns_share"] >= self.dns_share_min and
                d["amp_ratio"] >= self.amp_ratio_min):
            return SignatureHit(
                rule_id=self.rule_id, label=self.label,
                confidence=min(1.0, 0.6 + 0.04 * d["amp_ratio"]),
                evidence={"dns_share": d["dns_share"],
                          "amp_ratio": d["amp_ratio"]})
        return None


# ----------------------------------------------------- HTTP flood
class HttpFloodSignature(SignatureRule):
    rule_id = "DDOS-HTTP-001"
    label = "http_flood"

    def __init__(self, *, http_share_min: float = 0.6,
                 flows_per_sec_min: float = 30.0,
                 src_ip_diversity_max: float = 3.0,
                 syn_only_ratio_max: float = 0.4) -> None:
        self.http_share_min = http_share_min
        self.flows_per_sec_min = flows_per_sec_min
        self.src_ip_diversity_max = src_ip_diversity_max
        self.syn_only_ratio_max = syn_only_ratio_max

    def _check(self, window, features):
        d = features.as_dict()
        if (d["http_share"] >= self.http_share_min and
                d["flows_per_sec"] >= self.flows_per_sec_min and
                d["src_ip_entropy"] <= self.src_ip_diversity_max and
                d["syn_only_ratio"] <= self.syn_only_ratio_max):
            return SignatureHit(
                rule_id=self.rule_id, label=self.label,
                confidence=min(1.0, 0.4 + 0.4 * d["http_share"]),
                evidence={"http_share": d["http_share"],
                          "flows_per_sec": d["flows_per_sec"],
                          "src_ip_entropy": d["src_ip_entropy"]})
        return None


# ----------------------------------------------------- Slowloris
class SlowlorisSignature(SignatureRule):
    rule_id = "DDOS-SLOWLORIS-001"
    label = "slowloris"

    def __init__(self, *, mean_duration_min: float = 60.0,
                 http_share_min: float = 0.5,
                 mean_bytes_per_flow_max: float = 1500.0) -> None:
        self.mean_duration_min = mean_duration_min
        self.http_share_min = http_share_min
        self.mean_bytes_per_flow_max = mean_bytes_per_flow_max

    def _check(self, window, features):
        d = features.as_dict()
        if (d["mean_duration"] >= self.mean_duration_min and
                d["http_share"] >= self.http_share_min and
                d["mean_bytes_per_flow"]
                    <= self.mean_bytes_per_flow_max):
            return SignatureHit(
                rule_id=self.rule_id, label=self.label,
                confidence=min(1.0, 0.5 + 0.005 * d["mean_duration"]),
                evidence={"mean_duration": d["mean_duration"],
                          "http_share": d["http_share"],
                          "mean_bytes_per_flow":
                              d["mean_bytes_per_flow"]})
        return None


# --------------------------------------------------- ICMP flood
class IcmpFloodSignature(SignatureRule):
    rule_id = "DDOS-ICMP-001"
    label = "icmp_flood"

    def __init__(self, *, icmp_ratio_min: float = 0.6,
                 flows_per_sec_min: float = 100.0) -> None:
        self.icmp_ratio_min = icmp_ratio_min
        self.flows_per_sec_min = flows_per_sec_min

    def _check(self, window, features):
        d = features.as_dict()
        if (d["icmp_ratio"] >= self.icmp_ratio_min and
                d["flows_per_sec"] >= self.flows_per_sec_min):
            return SignatureHit(
                rule_id=self.rule_id, label=self.label,
                confidence=min(1.0, 0.5 + 0.5 * d["icmp_ratio"]),
                evidence={"icmp_ratio": d["icmp_ratio"],
                          "flows_per_sec": d["flows_per_sec"]})
        return None


def default_signatures() -> list[SignatureRule]:
    # DNS amp is listed before generic UDP amp so a DNS-shaped flood
    # is reported as DDOS-DNSAMP-001 rather than the broader
    # DDOS-UDPAMP-001 (the hybrid picks the *most-confident* hit; ties
    # are broken by list order via :func:`max`).
    return [
        SynFloodSignature(),
        DnsAmplificationSignature(),
        UdpAmplificationSignature(),
        HttpFloodSignature(),
        SlowlorisSignature(),
        IcmpFloodSignature(),
    ]
