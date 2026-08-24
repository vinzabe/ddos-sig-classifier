"""Traffic simulators: normal, volumetric attack, and — critically — flash crowd.

The flash crowd exists because it is the false positive that matters. A product
launch is high-volume from many sources; a naive volume threshold blocks your own
customers at the worst possible moment.
"""
from __future__ import annotations

import numpy as np

from .features import Window


def _win(rng: np.random.Generator, kind: str) -> Window:
    if kind == "normal":
        return Window(
            packets_per_sec=float(rng.normal(500, 120)),
            unique_src_ratio=float(np.clip(rng.normal(0.55, 0.08), 0, 1)),
            syn_ratio=float(np.clip(rng.normal(0.05, 0.02), 0, 1)),
            mean_pkt_size=float(rng.normal(780, 120)),
            pkt_size_entropy=float(np.clip(rng.normal(0.82, 0.05), 0, 1)),
            dst_port_entropy=float(np.clip(rng.normal(0.35, 0.06), 0, 1)),
            session_completion_rate=float(np.clip(rng.normal(0.93, 0.03), 0, 1)),
            path_entropy=float(np.clip(rng.normal(0.75, 0.06), 0, 1)))
    if kind == "attack":
        # Deliberately HARD: a mix of loud volumetric floods and low-rate
        # application-layer attacks that sit inside normal volume. If every attack
        # were a 100x traffic spike the problem would be trivial, class imbalance
        # would not bite, and the flash crowd would never be confusable — the
        # simulation would flatter the classifier instead of testing it.
        stealthy = rng.random() < 0.45
        if stealthy:
            pps = float(rng.normal(3500, 1500))          # overlaps flash crowd
            syn = float(np.clip(rng.normal(0.35, 0.15), 0, 1))
            size = float(rng.normal(420, 200))
            size_h = float(np.clip(rng.normal(0.45, 0.15), 0, 1))
            complete = float(np.clip(rng.normal(0.45, 0.15), 0, 1))
            path_h = float(np.clip(rng.normal(0.35, 0.15), 0, 1))
        else:
            pps = float(rng.normal(30000, 12000))
            syn = float(np.clip(rng.normal(0.70, 0.20), 0, 1))
            size = float(rng.normal(180, 120))
            size_h = float(np.clip(rng.normal(0.25, 0.15), 0, 1))
            complete = float(np.clip(rng.normal(0.20, 0.15), 0, 1))
            path_h = float(np.clip(rng.normal(0.25, 0.15), 0, 1))
        return Window(
            packets_per_sec=pps,
            unique_src_ratio=float(np.clip(rng.normal(0.80, 0.15), 0, 1)),
            syn_ratio=syn, mean_pkt_size=size, pkt_size_entropy=size_h,
            dst_port_entropy=float(np.clip(rng.normal(0.22, 0.15), 0, 1)),
            session_completion_rate=complete, path_entropy=path_h)
    # Flash crowd: high volume, human-shaped, and deliberately OVERLAPPING the
    # stealthy-attack volume band — this is the false positive that matters.
    return Window(
        packets_per_sec=float(rng.normal(5000, 2500)),
        unique_src_ratio=float(np.clip(rng.normal(0.74, 0.12), 0, 1)),
        syn_ratio=float(np.clip(rng.normal(0.14, 0.08), 0, 1)),
        mean_pkt_size=float(rng.normal(760, 200)),
        pkt_size_entropy=float(np.clip(rng.normal(0.72, 0.12), 0, 1)),
        dst_port_entropy=float(np.clip(rng.normal(0.32, 0.12), 0, 1)),
        session_completion_rate=float(np.clip(rng.normal(0.82, 0.10), 0, 1)),
        path_entropy=float(np.clip(rng.normal(0.64, 0.12), 0, 1)))


def make_dataset(n: int = 4000, *, attack_rate: float = 0.01,
                 flash_rate: float = 0.05, seed: int = 0
                 ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Realistically imbalanced: ~1% attack windows, 5% flash crowd, rest normal."""
    rng = np.random.default_rng(seed)
    rows, labels, kinds = [], [], []
    for _ in range(n):
        r = rng.random()
        if r < attack_rate:
            kind = "attack"
        elif r < attack_rate + flash_rate:
            kind = "flash"
        else:
            kind = "normal"
        w = _win(rng, kind)
        rows.append(w.vector())
        labels.append(1 if kind == "attack" else 0)   # flash crowd is NOT an attack
        kinds.append(kind)
    return np.array(rows), np.array(labels), kinds


def drifted_dataset(n: int = 1000, *, seed: int = 0) -> np.ndarray:
    """Normal traffic that has grown 4x — legitimate growth, not an attack."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        w = _win(rng, "normal")
        rows.append(Window(
            packets_per_sec=w.packets_per_sec * 4.0,
            unique_src_ratio=w.unique_src_ratio,
            syn_ratio=w.syn_ratio,
            mean_pkt_size=w.mean_pkt_size,
            pkt_size_entropy=w.pkt_size_entropy,
            dst_port_entropy=w.dst_port_entropy,
            session_completion_rate=w.session_completion_rate,
            path_entropy=w.path_entropy).vector())
    return np.array(rows)
