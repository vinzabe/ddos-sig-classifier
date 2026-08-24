"""Traffic-window features that separate attack from flash crowd.

Volume is deliberately one signal among several. A flash crowd is high-volume but
*human-shaped*: diverse user agents, real sessions, requests spread across many
paths, normal payload sizes. A volumetric attack is high-volume and *degenerate*.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "packets_per_sec", "unique_src_ratio", "syn_ratio",
    "mean_pkt_size", "pkt_size_entropy", "dst_port_entropy",
    "session_completion_rate", "path_entropy",
)


@dataclasses.dataclass(frozen=True, slots=True)
class Window:
    """One aggregation window of traffic."""
    packets_per_sec: float
    unique_src_ratio: float        # unique sources / total requests
    syn_ratio: float               # SYN without completion
    mean_pkt_size: float
    pkt_size_entropy: float        # low = uniform packets (crafted)
    dst_port_entropy: float
    session_completion_rate: float  # fraction of sessions that completed
    path_entropy: float            # spread over URL paths

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in FEATURE_NAMES], dtype=float)


def normalise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    return (X - mu) / sigma, mu, sigma


def entropy_of(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ps = [c / total for c in counts if c > 0]
    h = -sum(p * math.log2(p) for p in ps)
    return h / math.log2(len(ps)) if len(ps) > 1 else 0.0
