"""Synchronous complex-GMAC transmission model and PUPE / collision metrics."""

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import SystemConfig
from .polar import Polar5GCodec

MessageTuple = Tuple[int, int, str]


def generate_frame(cfg: SystemConfig, seed: int) -> Dict[str, np.ndarray]:
    """Sample independent uniform user messages and unit-variance complex Gaussian noise."""
    rng = np.random.default_rng(seed)
    q = rng.integers(0, cfg.num_patterns, size=cfg.ka, dtype=np.int32)
    t = rng.integers(0, cfg.num_tags, size=cfg.ka, dtype=np.int32)
    payloads = rng.integers(0, 2, size=(cfg.ka, cfg.data_bits), dtype=np.int8)
    noise = (
        rng.standard_normal(cfg.n_complex) + 1j * rng.standard_normal(cfg.n_complex)
    ) / np.sqrt(2.0)
    return {"q": q, "t": t, "payloads": payloads, "noise": noise}


def transmit(
    positions: np.ndarray,
    phase_weights: np.ndarray,
    codec: Polar5GCodec,
    frame: Dict[str, np.ndarray],
    cfg: SystemConfig,
) -> Tuple[np.ndarray, List[MessageTuple]]:
    """Generate the received GMAC signal y (Eq. (3)) and ground-truth message list."""
    q = frame["q"]
    t = frame["t"]
    payloads = frame["payloads"]
    noise = frame["noise"]

    symbols = codec.symbols(payloads)
    clean = np.zeros(cfg.n_complex, dtype=np.complex128)
    for k in range(cfg.ka):
        np.add.at(clean, positions[q[k]], phase_weights[t[k]] * symbols[k])

    y = clean + np.sqrt(cfg.n0) * noise
    truth: List[MessageTuple] = [
        (int(q[k]), int(t[k]), payloads[k].tobytes().hex()) for k in range(cfg.ka)
    ]
    return y, truth


def evaluate_outputs(
    truth: Sequence[MessageTuple], outputs: Sequence[MessageTuple]
) -> Dict[str, object]:
    """Compute PUPE (Eq. (4)), false outputs, and occupancy-class breakdown."""
    gt_set = set(truth)
    out_set = set(outputs)
    hits = gt_set & out_set
    ka = len(truth)
    missed = ka - len(hits)
    false_outputs = len(out_set - gt_set)

    q_counts = Counter(q for q, _, _ in truth)
    qt_counts = Counter((q, t) for q, t, _ in truth)

    def classify(row: MessageTuple) -> str:
        q, t, _ = row
        if q_counts[q] == 1:
            return "single"
        if q_counts[q] > 2:
            return "multi"
        return "equal_tag_pair" if qt_counts[(q, t)] == 2 else "distinct_tag_pair"

    groups: Dict[str, Dict[str, int]] = {}
    for name in ("single", "equal_tag_pair", "distinct_tag_pair", "multi"):
        members = [row for row in truth if classify(row) == name]
        patterns = {q for q, _, _ in members}
        groups[name] = {
            "users": len(members),
            "correct": sum(1 for row in members if row in hits),
            "patterns": len(patterns),
            "both_or_all_recovered": sum(
                1
                for q in patterns
                if all(m in hits for m in members if m[0] == q)
            ),
        }

    return {
        "ka": ka,
        "correct": len(hits),
        "missed": missed,
        "pupe": missed / float(ka),
        "false_outputs": false_outputs,
        "groups": groups,
    }
