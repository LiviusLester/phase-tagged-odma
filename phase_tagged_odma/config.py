"""System and receiver configuration dataclasses."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SystemConfig:
    """Synchronous complex-GMAC Phase-Tagged ODMA system parameters."""

    ka: int = 200
    n_complex: int = 30000
    total_bits: int = 100
    pattern_bits: int = 12
    phase_bits: int = 2
    code_length: int = 512
    crc_bits: int = 24
    list_size: int = 128
    eb_n0_db: float = 0.6

    @property
    def num_patterns(self) -> int:
        return 1 << self.pattern_bits

    @property
    def num_tags(self) -> int:
        return 1 << self.phase_bits

    @property
    def num_joint_indices(self) -> int:
        return 1 << (self.pattern_bits + self.phase_bits)

    @property
    def data_bits(self) -> int:
        return self.total_bits - self.pattern_bits - self.phase_bits

    @property
    def polar_k(self) -> int:
        return self.data_bits + self.crc_bits

    @property
    def num_symbols(self) -> int:
        if self.code_length % 2 != 0:
            raise ValueError("code_length must be even for QPSK modulation.")
        return self.code_length // 2

    @property
    def symbol_energy_total(self) -> float:
        """Each QPSK symbol in {+-1 +- 1j} has energy 2, so total energy is 2*J = N."""
        return float(2 * self.num_symbols)

    @property
    def eb(self) -> float:
        return self.symbol_energy_total / self.total_bits

    @property
    def n0(self) -> float:
        return self.eb / (10.0 ** (self.eb_n0_db / 10.0))


@dataclass(frozen=True)
class ReceiverConfig:
    """Iterative SIC receiver parameters and ablation toggles."""

    max_detector_iters: int = 25
    min_detector_iters: int = 5
    detector_tol: float = 1e-3
    bisection_steps: int = 60
    max_groups: int = 8
    group_margin: int = 20
    top_pair_hypotheses: int = 3
    llr_clip: float = 40.0
    decode_batch_size: int = 16
    # Ablation switches (Section IV-D / Table II)
    enable_multistage: bool = True
    enable_pair_and_local: bool = True
    enable_recheck: bool = True
    enable_final_update: bool = True
