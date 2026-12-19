"""Pattern book and phase-tag table generation."""

from typing import Tuple

import numpy as np


def generate_row_balanced_patterns(
    n_complex: int,
    num_patterns: int,
    num_symbols: int,
    seed: int = 2026,
) -> np.ndarray:
    """Generate a pseudo-random row-balanced on-off pattern table.

    Returns an integer array ``positions`` of shape ``(num_patterns, num_symbols)``
    with distinct slot indices in ``[0, n_complex)`` per row, such that every
    channel use appears either ``floor(M_s * J / n)`` or ``ceil(M_s * J / n)``
    times across all patterns.
    """
    if num_symbols > n_complex:
        raise ValueError("num_symbols cannot exceed n_complex.")
    rng = np.random.default_rng(seed)
    total_incidences = num_patterns * num_symbols
    base_deg, rem = divmod(total_incidences, n_complex)

    degrees = np.full(n_complex, base_deg, dtype=np.int64)
    if rem > 0:
        extra = rng.choice(n_complex, size=rem, replace=False)
        degrees[extra] += 1

    # Build slot pool and partition into num_patterns rows of length num_symbols.
    # For sparse regimes (J << n), a random permutation almost never collides
    # within a row; any rare intra-row duplicate is resolved by swapping.
    pool = np.repeat(np.arange(n_complex, dtype=np.int32), degrees)
    rng.shuffle(pool)
    positions = pool.reshape(num_patterns, num_symbols).copy()

    for q in range(num_patterns):
        row = positions[q]
        seen = {}
        for j in range(num_symbols):
            slot = int(row[j])
            if slot not in seen:
                seen[slot] = j
                continue
            # Swap duplicate with a random entry in another row that avoids collisions.
            swapped = False
            for _ in range(200):
                q2 = int(rng.integers(0, num_patterns))
                if q2 == q:
                    continue
                j2 = int(rng.integers(0, num_symbols))
                cand = int(positions[q2, j2])
                if cand not in seen and slot not in positions[q2]:
                    positions[q, j], positions[q2, j2] = cand, slot
                    seen[cand] = j
                    swapped = True
                    break
            if not swapped:
                raise RuntimeError("Failed to resolve intra-pattern slot duplicate.")

    return np.ascontiguousarray(positions, dtype=np.int32)


def fixed_angle_phase_table(num_tags: int, num_symbols: int) -> np.ndarray:
    """Equally spaced fixed-angle QPSK phase tags: theta_{tj} = t * pi / (2T)."""
    if num_tags < 1:
        raise ValueError("num_tags must be >= 1.")
    angles = (np.pi / (2.0 * num_tags)) * np.arange(num_tags, dtype=np.float64)
    weights = np.tile(np.exp(1j * angles)[:, None], (1, num_symbols))
    return np.ascontiguousarray(weights, dtype=np.complex128)


def zero_phase_table(num_symbols: int) -> np.ndarray:
    """Conventional unrotated QPSK phase table (T = 1)."""
    return np.ones((1, num_symbols), dtype=np.complex128)


def random_minimax_phase_table(
    num_tags: int,
    num_symbols: int,
    num_candidates: int = 4096,
    seed: int = 20261126,
) -> Tuple[np.ndarray, float]:
    """Select the random phase table minimizing max_{t != u} |C_{tu}| (Eq. (9))."""
    if num_tags < 2:
        return zero_phase_table(num_symbols), 0.0
    rng = np.random.default_rng(seed)
    best_corr = float("inf")
    best_weights = None
    tri_i, tri_j = np.triu_indices(num_tags, k=1)

    for _ in range(num_candidates):
        angles = rng.uniform(0.0, 2.0 * np.pi, size=(num_tags, num_symbols))
        w = np.exp(1j * angles)
        gram = (w.conj() @ w.T) / float(num_symbols)
        max_corr = float(np.max(np.abs(gram[tri_i, tri_j])))
        if max_corr < best_corr:
            best_corr = max_corr
            best_weights = w

    return np.ascontiguousarray(best_weights, dtype=np.complex128), best_corr
