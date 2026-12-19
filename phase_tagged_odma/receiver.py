"""Iterative SIC receivers for Phase-Tagged ODMA and conventional ODMA (Section III)."""

import math
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch

from .channel import MessageTuple
from .config import ReceiverConfig, SystemConfig
from .detector import (
    TaggedActivityDetector,
    conventional_activity,
    conventional_candidate_llr,
)
from .polar import Polar5GCodec

QPSK_POINTS = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128)


def _energy(x: np.ndarray) -> float:
    return float(np.vdot(x, x).real)


def _single_qpsk_llr(rotated_obs: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Single-user bit LLRs for rotated QPSK in circular Gaussian noise of variance V_{qj}."""
    inv_v = 2.0 / variance
    llr = np.empty(2 * rotated_obs.size, dtype=np.float64)
    # For s_j in {+-1 +- 1j} and V_{qj} = E[|eta|^2], Re{eta} has variance V_{qj}/2,
    # so LLR(bit_0) = 4 Re{r} / V_{qj} and LLR(bit_1) = 4 Im{r} / V_{qj}.
    llr[0::2] = 2.0 * rotated_obs.real * inv_v
    llr[1::2] = 2.0 * rotated_obs.imag * inv_v
    return llr


class _TaggedDemapper:
    """Precomputed single-tag and pair-tag constellations for Eqs. (16)-(19)."""

    def __init__(self, phase_weights: np.ndarray, device: torch.device) -> None:
        self.w = phase_weights
        self.num_tags, self.num_symbols = phase_weights.shape
        self.device = device

        pts = torch.as_tensor(QPSK_POINTS, dtype=torch.complex128, device=device)
        wt = torch.as_tensor(phase_weights, dtype=torch.complex128, device=device)

        self.singles: List[Tuple[int, ...]] = [(t,) for t in range(self.num_tags)]
        self.pairs: List[Tuple[int, int]] = [
            (a, b) for a in range(self.num_tags) for b in range(a, self.num_tags)
        ]

        self.log_prior_pair: Dict[Tuple[int, int], float] = {
            (a, b): math.log((1.0 if a == b else 2.0) / float(self.num_tags**2))
            for a, b in self.pairs
        }

        self.clouds: Dict[Tuple[int, ...], torch.Tensor] = {}
        for t in range(self.num_tags):
            self.clouds[(t,)] = wt[t, :, None] * pts[None, :]
        for a, b in self.pairs:
            comb = (
                wt[a, :, None, None] * pts[None, :, None]
                + wt[b, :, None, None] * pts[None, None, :]
            )
            self.clouds[(a, b)] = comb.reshape(self.num_symbols, 16)

        # Bit-index partitions matching Eq. (2): 0=(+1,+1), 1=(+1,-1), 2=(-1,+1), 3=(-1,-1).
        self._s_z0, self._s_o0 = [0, 1], [2, 3]
        self._s_z1, self._s_o1 = [0, 2], [1, 3]

        idx = np.arange(16)
        i0, i1 = idx // 4, idx % 4
        self._p_idx = {
            (0, 0): (np.where(i0 < 2)[0].tolist(), np.where(i0 >= 2)[0].tolist()),
            (0, 1): (
                np.where((i0 % 2) == 0)[0].tolist(),
                np.where((i0 % 2) == 1)[0].tolist(),
            ),
            (1, 0): (np.where(i1 < 2)[0].tolist(), np.where(i1 >= 2)[0].tolist()),
            (1, 1): (
                np.where((i1 % 2) == 0)[0].tolist(),
                np.where((i1 % 2) == 1)[0].tolist(),
            ),
        }

    @torch.inference_mode()
    def llr(
        self, hypothesis: Tuple[int, ...], side: int, metric: torch.Tensor
    ) -> np.ndarray:
        """Compute bit LLRs via Eq. (19) from unnormalized log-likelihoods."""
        if len(hypothesis) == 1:
            l0 = torch.logsumexp(metric[:, self._s_z0], dim=1) - torch.logsumexp(
                metric[:, self._s_o0], dim=1
            )
            l1 = torch.logsumexp(metric[:, self._s_z1], dim=1) - torch.logsumexp(
                metric[:, self._s_o1], dim=1
            )
        else:
            z0, o0 = self._p_idx[(side, 0)]
            z1, o1 = self._p_idx[(side, 1)]
            l0 = torch.logsumexp(metric[:, z0], dim=1) - torch.logsumexp(
                metric[:, o0], dim=1
            )
            l1 = torch.logsumexp(metric[:, z1], dim=1) - torch.logsumexp(
                metric[:, o1], dim=1
            )
        return torch.stack((l0, l1), dim=1).reshape(-1).cpu().numpy()


def _reestimate_tag(
    obs: np.ndarray, candidate_waves: np.ndarray
) -> Tuple[int, List[float]]:
    """Eq. (20): argmin_t ||r_q - v_t(b)||^2 over all T tags."""
    errs = [_energy(obs - candidate_waves[t]) for t in range(candidate_waves.shape[0])]
    best_t = int(np.argmin(errs))
    return best_t, errs


class _CandidateGroup:
    """Process one disjoint candidate group of size M_g under a fixed residual r."""

    def __init__(
        self,
        qids: Sequence[int],
        residual: np.ndarray,
        positions: np.ndarray,
        demapper: _TaggedDemapper,
        codec: Polar5GCodec,
        detector: TaggedActivityDetector,
        accepted: Set[MessageTuple],
        rx_cfg: ReceiverConfig,
    ) -> None:
        self.ids = list(qids)
        self.demapper = demapper
        self.codec = codec
        self.detector = detector
        self.accepted = accepted
        self.rx_cfg = rx_cfg

        self.obs = {q: residual[positions[q]] for q in self.ids}
        self.metric: Dict[int, Dict[Tuple[int, ...], torch.Tensor]] = {}
        self.single_order: Dict[int, List[int]] = {}
        self.tried: Set[Tuple[int, int]] = set()
        self.wave_cache: Dict[bytes, np.ndarray] = {}
        self.partner_jobs_seen: Set[Tuple[int, int, bytes, int]] = set()
        self.payload_seeds: Set[Tuple[int, bytes]] = set()
        self.candidates: Dict[int, Dict[Tuple[Tuple[int, bytes], ...], float]] = {
            q: {(): _energy(self.obs[q])} for q in self.ids
        }

        with torch.inference_mode():
            for q in self.ids:
                y_dev = torch.as_tensor(
                    self.obs[q], dtype=torch.complex128, device=demapper.device
                )
                v_q = detector.variances[q][:, None]
                self.metric[q] = {
                    h: -(y_dev[:, None] - demapper.clouds[h]).abs().square() / v_q
                    for h in demapper.singles
                }
                scores = [
                    float(torch.logsumexp(self.metric[q][h], dim=1).sum())
                    for h in demapper.singles
                ]
                self.single_order[q] = sorted(
                    range(demapper.num_tags), key=lambda t: -scores[t]
                )

    def _wave_table(self, payload_bytes: bytes) -> np.ndarray:
        if payload_bytes not in self.wave_cache:
            bits = np.frombuffer(payload_bytes, dtype=np.int8)[None, :]
            sym = self.codec.symbols(bits)[0]
            self.wave_cache[payload_bytes] = self.demapper.w * sym[None, :]
        return self.wave_cache[payload_bytes]

    def _register(
        self, q: int, entries: Sequence[Tuple[int, bytes]], err: float
    ) -> None:
        key = tuple(sorted(entries))
        if len(set(key)) == len(key) and all(
            (q, t, b.hex()) not in self.accepted for t, b in key
        ):
            if key not in self.candidates[q] or err < self.candidates[q][key]:
                self.candidates[q][key] = err

    def selected(self) -> List[MessageTuple]:
        """Select per-pattern message set minimizing Eq. (22) in pattern rank order."""
        out: List[MessageTuple] = []
        for q in self.ids:
            best_set = min(self.candidates[q], key=self.candidates[q].get)
            for t, b in best_set:
                out.append((q, t, b.hex()))
        return out

    def run_singles(self, limit: int) -> None:
        jobs: List[Tuple[int, Tuple[int, ...], int]] = []
        for q in self.ids:
            for t in self.single_order[q][:limit]:
                if (q, t) in self.tried:
                    continue
                self.tried.add((q, t))
                jobs.append((q, (t,), 0))
        self._decode_jobs(jobs)

    @torch.inference_mode()
    def run_pairs(self) -> None:
        jobs: List[Tuple[int, Tuple[int, ...], int]] = []
        for q in self.ids:
            y_dev = torch.as_tensor(
                self.obs[q], dtype=torch.complex128, device=self.demapper.device
            )
            v_q = self.detector.variances[q][:, None]
            scored: List[Tuple[float, Tuple[int, int]]] = []
            for h in self.demapper.pairs:
                m = -(y_dev[:, None] - self.demapper.clouds[h]).abs().square() / v_q
                self.metric[q][h] = m
                sc = self.demapper.log_prior_pair[h] + float(
                    (torch.logsumexp(m, dim=1) - math.log(16.0)).sum()
                )
                scored.append((sc, h))
            scored.sort(key=lambda x: -x[0])
            for _, h in scored[: self.rx_cfg.top_pair_hypotheses]:
                for side, t in enumerate(h):
                    if side == 1 and t == h[0]:
                        continue
                    jobs.append((q, h, side))
        self._decode_jobs(jobs)

    def _decode_jobs(self, jobs: Sequence[Tuple[int, Tuple[int, ...], int]]) -> None:
        if not jobs:
            return
        seeds: List[Tuple[int, int, bytes]] = []
        bs = self.rx_cfg.decode_batch_size
        for start in range(0, len(jobs), bs):
            part = jobs[start : start + bs]
            llrs = [self.demapper.llr(h, side, self.metric[q][h]) for q, h, side in part]
            decoded = self.codec.decode_batch(llrs, batch_size=bs)
            for (q, h, side), payload in zip(part, decoded):
                if payload is None or (q, payload) in self.payload_seeds:
                    continue
                self.payload_seeds.add((q, payload))
                tab = self._wave_table(payload)
                if self.rx_cfg.enable_recheck:
                    t_hat, errs = _reestimate_tag(self.obs[q], tab)
                    err_val = errs[t_hat]
                else:
                    t_hat = h[side]
                    err_val = _energy(self.obs[q] - tab[t_hat])
                if (q, t_hat, payload.hex()) in self.accepted:
                    continue
                self._register(q, [(t_hat, payload)], err_val)
                seeds.append((q, t_hat, payload))
        if seeds and self.rx_cfg.enable_pair_and_local:
            self._local_partner_search(seeds)

    def _local_partner_search(self, seeds: Sequence[Tuple[int, int, bytes]]) -> None:
        jobs: List[Tuple[int, int, bytes, int]] = []
        llrs: List[np.ndarray] = []
        for q, t, p in seeds:
            rem = self.obs[q] - self._wave_table(p)[t]
            v_cpu = self.detector.variances_cpu[q]
            for u in range(self.demapper.num_tags):
                key = (q, t, p, u)
                if key in self.partner_jobs_seen:
                    continue
                self.partner_jobs_seen.add(key)
                jobs.append(key)
                llrs.append(_single_qpsk_llr(rem * self.demapper.w[u].conj(), v_cpu))
        if not jobs:
            return
        bs = self.rx_cfg.decode_batch_size
        decoded = self.codec.decode_batch(llrs, batch_size=bs)
        for (q, t, p, u), other in zip(jobs, decoded):
            if other is None:
                continue
            rem = self.obs[q] - self._wave_table(p)[t]
            tab_other = self._wave_table(other)
            if self.rx_cfg.enable_recheck:
                tag_other, errs = _reestimate_tag(rem, tab_other)
                err_val = errs[tag_other]
            else:
                tag_other = u
                err_val = _energy(rem - tab_other[u])
            if (tag_other, other) != (t, p):
                self._register(q, [(t, p), (tag_other, other)], err_val)


class PhaseTaggedODMAReceiver:
    """Iterative SIC receiver for Phase-Tagged ODMA (Section III)."""

    def __init__(
        self,
        positions: np.ndarray,
        phase_weights: np.ndarray,
        codec: Polar5GCodec,
        sys_cfg: SystemConfig,
        rx_cfg: ReceiverConfig = ReceiverConfig(),
        fixed_angle: bool = True,
    ) -> None:
        self.positions = positions
        self.phase_weights = phase_weights
        self.codec = codec
        self.sys_cfg = sys_cfg
        self.rx_cfg = rx_cfg
        self.detector = TaggedActivityDetector(
            positions=positions,
            phase_weights=phase_weights,
            n_complex=sys_cfg.n_complex,
            n0=sys_cfg.n0,
            device=codec.device,
            max_iters=rx_cfg.max_detector_iters,
            min_iters=rx_cfg.min_detector_iters,
            tol=rx_cfg.detector_tol,
            bisection_steps=rx_cfg.bisection_steps,
            fixed_angle=fixed_angle,
        )
        self.demapper = _TaggedDemapper(phase_weights, device=codec.device)

    def _final_tag_update(
        self, outputs: List[MessageTuple], final_residual: np.ndarray
    ) -> List[MessageTuple]:
        """Simultaneously refine every accepted message tag via Eq. (20) upon termination."""
        refined: List[MessageTuple] = []
        seen: Set[MessageTuple] = set()
        for q, t, hex_payload in outputs:
            bits = np.frombuffer(bytes.fromhex(hex_payload), dtype=np.int8)[None, :]
            sym = self.codec.symbols(bits)[0]
            waves = self.phase_weights * sym[None, :]
            obs_q = final_residual[self.positions[q]] + waves[t]
            t_new, _ = _reestimate_tag(obs_q, waves)
            row = (q, t_new, hex_payload)
            if row not in seen:
                seen.add(row)
                refined.append(row)
        return refined

    def receive(self, y: np.ndarray) -> Tuple[List[MessageTuple], Dict[str, object]]:
        """Run iterative SIC until |L_hat| = K_a or a round yields no new message."""
        residual = y.copy()
        outputs: List[MessageTuple] = []
        accepted: Set[MessageTuple] = set()
        rounds = 0
        stop_reason = ""

        while len(outputs) < self.sys_cfg.ka:
            rounds += 1
            remaining = self.sys_cfg.ka - len(outputs)
            order = self.detector.rank(residual, remaining)
            width = remaining + self.rx_cfg.group_margin
            new_rows: List[MessageTuple] = []

            max_scan = min(self.rx_cfg.max_groups * width, self.sys_cfg.num_patterns)
            for begin in range(0, max_scan, width):
                qids = order[begin : begin + width]
                group = _CandidateGroup(
                    qids=qids,
                    residual=residual,
                    positions=self.positions,
                    demapper=self.demapper,
                    codec=self.codec,
                    detector=self.detector,
                    accepted=accepted,
                    rx_cfg=self.rx_cfg,
                )
                # Stage 1: best single tag
                group.run_singles(1)
                rows = group.selected()
                # Stage 2: remaining T - 1 single tags
                if not rows and self.rx_cfg.enable_multistage:
                    group.run_singles(self.demapper.num_tags)
                    rows = group.selected()
                # Stage 3: top K_p unordered tag pairs
                if (
                    not rows
                    and self.rx_cfg.enable_multistage
                    and self.rx_cfg.enable_pair_and_local
                ):
                    group.run_pairs()
                    rows = group.selected()

                for row in rows:
                    if row not in accepted and len(new_rows) < remaining:
                        accepted.add(row)
                        new_rows.append(row)
                if new_rows:
                    break

            if not new_rows:
                stop_reason = "no_new_output"
                break

            for q, t, hex_payload in new_rows:
                bits = np.frombuffer(bytes.fromhex(hex_payload), dtype=np.int8)[None, :]
                sym = self.codec.symbols(bits)[0]
                residual[self.positions[q]] -= self.phase_weights[t] * sym
            outputs.extend(new_rows)

            if len(outputs) >= self.sys_cfg.ka:
                stop_reason = "all_outputs"
                break

        if self.rx_cfg.enable_final_update and outputs:
            outputs = self._final_tag_update(outputs, residual)

        info = {"rounds": rounds, "stop_reason": stop_reason, "num_outputs": len(outputs)}
        return outputs, info


class ConventionalODMAReceiver:
    """Iterative SIC receiver for conventional unrotated-QPSK ODMA (12+88 / 14+86)."""

    def __init__(
        self,
        positions: np.ndarray,
        codec: Polar5GCodec,
        sys_cfg: SystemConfig,
        rx_cfg: ReceiverConfig = ReceiverConfig(),
        enable_local_partner: bool = False,
    ) -> None:
        self.positions = positions
        self.codec = codec
        self.sys_cfg = sys_cfg
        self.rx_cfg = rx_cfg
        self.enable_local_partner = bool(enable_local_partner)

    def receive(self, y: np.ndarray) -> Tuple[List[MessageTuple], Dict[str, object]]:
        """Run iterative SIC with top-4 interferer QPSK demapping."""
        residual = y.copy()
        outputs: List[MessageTuple] = []
        accepted: Set[MessageTuple] = set()
        rounds = 0
        stop_reason = ""
        bs = self.rx_cfg.decode_batch_size

        while len(outputs) < self.sys_cfg.ka:
            rounds += 1
            remaining = self.sys_cfg.ka - len(outputs)
            model = conventional_activity(
                residual=residual,
                positions=self.positions,
                n0=self.sys_cfg.n0,
                remaining=remaining,
                max_iters=self.rx_cfg.max_detector_iters,
                min_iters=self.rx_cfg.min_detector_iters,
                tol=self.rx_cfg.detector_tol,
            )
            order = np.argsort(-model["score"], kind="stable").tolist()
            width = remaining + self.rx_cfg.group_margin
            new_rows: List[MessageTuple] = []

            max_scan = min(self.rx_cfg.max_groups * width, self.sys_cfg.num_patterns)
            for begin in range(0, max_scan, width):
                qids = order[begin : begin + width]
                for start in range(0, len(qids), bs):
                    chunk = qids[start : start + bs]
                    llrs = [
                        conventional_candidate_llr(residual, self.positions, model, q)
                        for q in chunk
                    ]
                    decoded = self.codec.decode_batch(llrs, batch_size=bs)
                    partner_jobs: List[Tuple[int, np.ndarray]] = []
                    for q, payload in zip(chunk, decoded):
                        if payload is None:
                            continue
                        row = (q, 0, payload.hex())
                        if row not in accepted and len(new_rows) < remaining:
                            accepted.add(row)
                            new_rows.append(row)
                            if self.enable_local_partner:
                                bits = np.frombuffer(payload, dtype=np.int8)[None, :]
                                sym = self.codec.symbols(bits)[0]
                                rem_q = residual[self.positions[q]] - sym
                                v_q = 2.0 * np.maximum(
                                    model["var"][self.positions[q]]
                                    - model["rho"] * model["edge"][q],
                                    1e-9,
                                )
                                partner_jobs.append((q, _single_qpsk_llr(rem_q, v_q)))
                    if partner_jobs and len(new_rows) < remaining:
                        p_dec = self.codec.decode_batch(
                            [x[1] for x in partner_jobs], batch_size=bs
                        )
                        for (q, _), other in zip(partner_jobs, p_dec):
                            if other is None:
                                continue
                            row = (q, 0, other.hex())
                            if row not in accepted and len(new_rows) < remaining:
                                accepted.add(row)
                                new_rows.append(row)
                if new_rows:
                    break

            if not new_rows:
                stop_reason = "no_new_output"
                break

            for q, _, hex_payload in new_rows:
                bits = np.frombuffer(bytes.fromhex(hex_payload), dtype=np.int8)[None, :]
                sym = self.codec.symbols(bits)[0]
                residual[self.positions[q]] -= sym
            outputs.extend(new_rows)

            if len(outputs) >= self.sys_cfg.ka:
                stop_reason = "all_outputs"
                break

        info = {"rounds": rounds, "stop_reason": stop_reason, "num_outputs": len(outputs)}
        return outputs, info
