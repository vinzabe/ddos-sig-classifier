"""ddos-sig-classifier — DDoS attack classification from flow records.

Pieces:

- :class:`FlowRecord` — normalised network flow (src/dst, bytes,
  packets, start/end, protocol, flags). Built from synthetic
  generators or from CSV (NetFlow/Argus-style).
- :class:`FlowFeatureExtractor` — turns a window of flows into a
  numeric feature vector (rate, fan-in, src diversity, payload
  ratio, entropy, …).
- :class:`SignatureRule` and bundled rules:
  - :class:`SynFloodSignature`
  - :class:`UdpAmplificationSignature`
  - :class:`HttpFloodSignature`
  - :class:`SlowlorisSignature`
  - :class:`DnsAmplificationSignature`
  - :class:`IcmpFloodSignature`
- :class:`MLClassifier` — trainable softmax classifier (NumPy-free).
- :class:`HybridClassifier` — fuses signatures + ML into a single
  :class:`AttackVerdict`.
- :class:`AttackExplainer` — LLM-driven natural-language summary
  with a citation-style guard that refuses to mention rule_ids or
  attack labels not in the verdict.
"""
from __future__ import annotations

from .classifier import (
    AttackVerdict,
    HybridClassifier,
    MLClassifier,
    Verdict,
)
from .explain import AttackExplainer, ExplanationReport
from .features import FEATURE_NAMES, FlowFeatureExtractor, FlowFeatures
from .flows import FlowRecord, FlowWindow, generate_synthetic
from .signatures import (
    DnsAmplificationSignature,
    HttpFloodSignature,
    IcmpFloodSignature,
    SignatureHit,
    SignatureRule,
    SlowlorisSignature,
    SynFloodSignature,
    UdpAmplificationSignature,
    default_signatures,
)

__all__ = [
    "AttackExplainer",
    "AttackVerdict",
    "DnsAmplificationSignature",
    "ExplanationReport",
    "FEATURE_NAMES",
    "FlowFeatureExtractor",
    "FlowFeatures",
    "FlowRecord",
    "FlowWindow",
    "HttpFloodSignature",
    "HybridClassifier",
    "IcmpFloodSignature",
    "MLClassifier",
    "SignatureHit",
    "SignatureRule",
    "SlowlorisSignature",
    "SynFloodSignature",
    "UdpAmplificationSignature",
    "Verdict",
    "default_signatures",
    "generate_synthetic",
]
