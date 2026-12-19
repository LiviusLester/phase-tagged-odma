"""Active on-off pattern detection and soft interference estimation (Section III-A)."""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from numba import njit
from scipy.special import logsumexp


class TaggedActivityDetector:
    """Section III-A activity detector with extrinsic variance calibration.

    Implements Eqs. (12)-(15) for arbitrary phase tables, and uses the
    position-level projection reuse of Eq. (23) when ``fixed_angle=True``.
    """

    def __init__(
        self,
        positions: np.ndarray,
        phase_weights: np.ndarray,
        n_complex: int,
        n0: float,
        device: torch.device,
        max_iters: int = 25,
        min_iters: int = 5,
        tol: float = 1e-3,
        bisection_steps: int = 60,
        fixed_angle: bool = False,
    ) -> None:
        self.device = device
        self.n_complex = int(n_complex)
        self.n0 = float(n0)
        self.max_iters = int(max_iters)
        self.min_iters = int(min_iters)
        self.tol = float(tol)
        self.bisection_steps = int(bisection_steps)
        self.fixed_angle = bool(fixed_angle)

        self.num_patterns, self.num_symbols = positions.shape
        self.num_tags = phase_weights.shape[0]
        self.pos = torch.as_tensor(positions, dtype=torch.long, device=device)
        self.weights = torch.as_tensor(
            phase_weights, dtype=torch.complex128, device=device
        )

        # Precompute incidence gathering index for O(E) slot-occupancy summation.
        slots = positions.ravel()
        order = np.argsort(slots, kind="stable")
        counts = np.bincount(slots, minlength=self.n_complex)
        starts = np.cumsum(counts) - counts
        grouped = np.full(
            (self.n_complex, int(counts.max())), slots.size, dtype=np.int64
        )
        grouped[slots[order], np.arange(order.size) - starts[slots[order]]] = order
        self.grouped = torch.as_tensor(grouped, dtype=torch.long, device=device)

        if self.fixed_angle:
            qpsk = torch.as_tensor(
                [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j],
                dtype=torch.complex128,
                device=device,
            )
            angles = self.weights[:, 0]
            self.expanded_alphabet = (angles[:, None] * qpsk[None, :]).reshape(-1)
        else:
            self.expanded_alphabet = None

        self.variances: torch.Tensor = torch.empty(0, device=device)
        self.variances_cpu: np.ndarray = np.empty(0, dtype=np.float64)

    def _calibrate_bias(self, score: torch.Tensor, target_mass: float) -> torch.Tensor:
        lo = -score.max() - 50.0
        hi = -score.min() + 50.0
        for _ in range(self.bisection_steps):
            mid = 0.5 * (lo + hi)
            over = torch.sigmoid(score + mid).sum() > target_mass
            hi = torch.where(over, mid, hi)
            lo = torch.where(over, lo, mid)
        return 0.5 * (lo + hi)

    @torch.inference_mode()
    def rank(self, residual: np.ndarray, remaining: int) -> List[int]:
        """Rank all M_s patterns in descending order of H_q and store V_{qj}."""
        r_dev = torch.as_tensor(residual, dtype=torch.complex128, device=self.device)
        mass = -self.num_patterns * np.expm1(
            remaining * np.log1p(-1.0 / self.num_patterns)
        )
        rho = remaining / float(mass)

        message = torch.zeros(
            (self.num_patterns, self.num_symbols),
            dtype=torch.float64,
            device=self.device,
        )

        if self.fixed_angle and self.expanded_alphabet is not None:
            # Eq. (23): compute projections b_{px} = 2 Re{r_p^* x} - 2 once per slot.
            b_slot = (
                2.0 * (r_dev.conj()[:, None] * self.expanded_alphabet[None, :]).real
                - 2.0
            )
            log_norm = math.log(4.0 * self.num_tags)
        else:
            values = r_dev[self.pos]
            aligned = values[None, :, :] * self.weights[:, None, :].conj()
            log_t = math.log(self.num_tags)

        for it in range(self.max_iters):
            score = message.sum(dim=1)
            bias = self._calibrate_bias(score, mass)
            ext = rho * torch.sigmoid((score + bias)[:, None] - message)
            padded = torch.cat(
                (
                    ext.reshape(-1),
                    torch.zeros(1, dtype=torch.float64, device=self.device),
                )
            )
            slot_occ = padded[self.grouped].sum(dim=1)
            v_qj = self.n0 + 2.0 * (slot_occ[self.pos] - ext)

            if self.fixed_angle and self.expanded_alphabet is not None:
                # Evaluate Eq. (23) in chunks over patterns to keep peak VRAM small.
                g = torch.empty_like(message)
                chunk = 512
                for s in range(0, self.num_patterns, chunk):
                    e = min(s + chunk, self.num_patterns)
                    b_chunk = b_slot[self.pos[s:e]]  # (chunk, J, 4T)
                    g[s:e] = (
                        torch.logsumexp(b_chunk / v_qj[s:e, :, None], dim=-1) - log_norm
                    )
            else:
                ar = (2.0 * aligned.real / v_qj[None, :, :]).abs()
                ai = (2.0 * aligned.imag / v_qj[None, :, :]).abs()
                log_tag = (
                    ar
                    + torch.log1p(torch.exp(-2.0 * ar))
                    + ai
                    + torch.log1p(torch.exp(-2.0 * ai))
                    - 2.0 / v_qj[None, :, :]
                )
                g = torch.logsumexp(log_tag, dim=0) - log_t

            diff = 0.5 * (g - message)
            message = message + diff
            if it + 1 >= self.min_iters and float(diff.abs().max()) < self.tol:
                break

        score = message.sum(dim=1)
        bias = self._calibrate_bias(score, mass)
        ext = rho * torch.sigmoid((score + bias)[:, None] - message)
        padded = torch.cat(
            (ext.reshape(-1), torch.zeros(1, dtype=torch.float64, device=self.device))
        )
        slot_occ = padded[self.grouped].sum(dim=1)
        self.variances = self.n0 + 2.0 * (slot_occ[self.pos] - ext)
        self.variances_cpu = self.variances.cpu().numpy()
        return torch.argsort(score, descending=True, stable=True).cpu().numpy().tolist()


# --- Conventional ODMA baseline detector & top-4 interferer demapper (Section IV-A) ---


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0)))


def _calibrate_np(score: np.ndarray, mass: float, steps: int = 60) -> Tuple[float, np.ndarray]:
    lo = float(-np.max(score) - 50.0)
    hi = float(-np.min(score) + 50.0)
    for _ in range(steps):
        bias = 0.5 * (lo + hi)
        if np.sum(_sigmoid(score + bias)) > mass:
            hi = bias
        else:
            lo = bias
    bias = 0.5 * (lo + hi)
    return bias, _sigmoid(score + bias)


@njit(cache=True)
def _top_five_interferers(
    pos: np.ndarray, p: np.ndarray, n_complex: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep top-5 strongest overlapping pattern edges per slot (unit-modulus weights)."""
    probs = np.zeros((n_complex, 5), dtype=np.float64)
    labels = np.full((n_complex, 5), -1, dtype=np.int32)
    for q in range(pos.shape[0]):
        for j in range(pos.shape[1]):
            slot = pos[q, j]
            pr = p[q, j]
            for k in range(5):
                if pr > probs[slot, k]:
                    for h in range(4, k, -1):
                        probs[slot, h] = probs[slot, h - 1]
                        labels[slot, h] = labels[slot, h - 1]
                    probs[slot, k] = pr
                    labels[slot, k] = q
                    break
    return probs, labels


def conventional_activity(
    residual: np.ndarray,
    positions: np.ndarray,
    n0: float,
    remaining: int,
    max_iters: int = 25,
    min_iters: int = 5,
    tol: float = 1e-3,
) -> Dict[str, np.ndarray]:
    """Activity detection for unrotated QPSK conventional ODMA."""
    q_count, j_len = positions.shape
    n = residual.size
    mass = -q_count * np.expm1(remaining * np.log1p(-1.0 / q_count))
    rho = remaining / float(mass)
    message = np.zeros((q_count, j_len), dtype=np.float64)
    r_on = residual[positions]

    for it in range(max_iters):
        score = message.sum(axis=1)
        bias, _ = _calibrate_np(score, mass)
        edge = _sigmoid((score + bias)[:, None] - message)
        coeff = rho * edge
        var = n0 / 2.0 + np.bincount(
            positions.ravel(), weights=coeff.ravel(), minlength=n
        )
        cavity = var[positions] - coeff
        u = r_on / cavity
        ar = np.abs(u.real)
        ai = np.abs(u.imag)
        proposed = (
            ar
            + np.log1p(np.exp(-2.0 * ar))
            + ai
            + np.log1p(np.exp(-2.0 * ai))
            - 2.0 * np.log(2.0)
            - 1.0 / cavity
        )
        change = 0.5 * (proposed - message)
        message += change
        if it + 1 >= min_iters and float(np.max(np.abs(change))) < tol:
            break

    score = message.sum(axis=1)
    bias, _ = _calibrate_np(score, mass)
    edge = _sigmoid((score + bias)[:, None] - message)
    var = n0 / 2.0 + np.bincount(
        positions.ravel(), weights=(rho * edge).ravel(), minlength=n
    )
    top_p, top_q = _top_five_interferers(positions, edge, n)
    return {
        "score": score,
        "edge": edge,
        "var": var,
        "rho": rho,
        "top_p": top_p,
        "top_q": top_q,
    }


def conventional_candidate_llr(
    residual: np.ndarray, positions: np.ndarray, model: Dict[str, np.ndarray], q: int
) -> np.ndarray:
    """QPSK soft demapper marginalizing over the 4 strongest overlapping interferers."""
    pos = positions[q]
    rho = float(model["rho"])
    coeff = rho * model["edge"][q] - (rho - 1.0)
    var = model["var"][pos] - coeff
    pp = model["top_p"][pos].copy()
    qq = model["top_q"][pos]
    strength = pp.copy()
    strength[qq == q] = -np.inf
    order = np.argsort(-strength, axis=1, kind="stable")[:, :4]
    pp = np.take_along_axis(pp, order, axis=1)
    self_edge = np.take_along_axis(qq, order, axis=1) == q
    pp[self_edge] = 0.0

    crest = np.maximum(var - np.sum(pp, axis=1), 1e-9)
    r_q = residual[pos]
    j_len = len(r_q)
    mu = np.zeros((j_len, 1), dtype=np.complex128)
    prob = np.ones((j_len, 1), dtype=np.float64)
    alphabet = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128)

    for k in range(pp.shape[1]):
        old_mu, old_prob = mu, prob
        mu = np.concatenate(
            [old_mu] + [old_mu + s for s in alphabet], axis=1
        )
        prob = np.concatenate(
            [old_prob * (1.0 - pp[:, k, None])]
            + [old_prob * (pp[:, k, None] / 4.0) for _ in alphabet],
            axis=1,
        )

    with np.errstate(divide="ignore"):
        log_p = np.log(prob)
    logs = np.empty((j_len, 4), dtype=np.float64)
    for h, sym in enumerate(alphabet):
        z = r_q[:, None] - sym - mu
        e = -(z.real * z.real + z.imag * z.imag) / (2.0 * crest[:, None])
        logs[:, h] = logsumexp(log_p + e, axis=1)

    llr = np.empty(2 * j_len, dtype=np.float64)
    llr[0::2] = logsumexp(logs[:, [0, 1]], axis=1) - logsumexp(logs[:, [2, 3]], axis=1)
    llr[1::2] = logsumexp(logs[:, [0, 2]], axis=1) - logsumexp(logs[:, [1, 3]], axis=1)
    return llr
