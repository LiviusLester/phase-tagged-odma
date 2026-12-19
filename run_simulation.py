"""Command-line entry point for Phase-Tagged ODMA simulations."""

import argparse
import os
import time

# Limit CPU BLAS/OpenMP threads before importing NumPy/PyTorch for deterministic execution.
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np

from phase_tagged_odma import (
    ConventionalODMAReceiver,
    PhaseTaggedODMAReceiver,
    Polar5GCodec,
    ReceiverConfig,
    SystemConfig,
    evaluate_outputs,
    fixed_angle_phase_table,
    generate_frame,
    generate_row_balanced_patterns,
    random_minimax_phase_table,
    transmit,
    zero_phase_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate Phase-Tagged ODMA over a synchronous complex GMAC."
    )
    parser.add_argument(
        "--scheme",
        choices=["fixed", "random", "conventional"],
        default="fixed",
        help="Transmission scheme: fixed-angle tags, minimax random tags, or conventional ODMA.",
    )
    parser.add_argument("--ka", type=int, default=200, help="Number of active users K_a.")
    parser.add_argument("--eb-n0-db", type=float, default=0.6, help="E_b / N_0 in dB.")
    parser.add_argument("--n-complex", type=int, default=30000, help="Complex channel uses n.")
    parser.add_argument("--total-bits", type=int, default=100, help="Bits per user B.")
    parser.add_argument("--pattern-bits", type=int, default=12, help="Pattern index bits B_s.")
    parser.add_argument(
        "--phase-bits",
        type=int,
        default=2,
        help="Phase tag bits B_phi (forced to 0 for conventional ODMA).",
    )
    parser.add_argument("--code-length", type=int, default=512, help="Polar code length N.")
    parser.add_argument("--list-size", type=int, default=128, help="SCL decoder list size L.")
    parser.add_argument("--frames", type=int, default=1, help="Number of Monte Carlo frames.")
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device ('auto', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Polar SCL decoding batch size."
    )
    # Receiver ablation flags (Section IV-D / Table II)
    parser.add_argument(
        "--no-multistage",
        action="store_true",
        help="Ablation: restrict detection to the top-ranked single tag only.",
    )
    parser.add_argument(
        "--no-pair-local",
        action="store_true",
        help="Ablation: disable tag-pair stage and local partner search.",
    )
    parser.add_argument(
        "--no-recheck",
        action="store_true",
        help="Ablation: disable post-decoding tag re-estimation and final tag refinement.",
    )
    parser.add_argument(
        "--conventional-local-partner",
        action="store_true",
        help="Ablation: enable local partner search for conventional ODMA.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase_bits = 0 if args.scheme == "conventional" else args.phase_bits
    sys_cfg = SystemConfig(
        ka=args.ka,
        n_complex=args.n_complex,
        total_bits=args.total_bits,
        pattern_bits=args.pattern_bits,
        phase_bits=phase_bits,
        code_length=args.code_length,
        list_size=args.list_size,
        eb_n0_db=args.eb_n0_db,
    )
    rx_cfg = ReceiverConfig(
        decode_batch_size=args.batch_size,
        enable_multistage=not args.no_multistage,
        enable_pair_and_local=not args.no_pair_local,
        enable_recheck=not args.no_recheck,
        enable_final_update=not args.no_recheck,
    )

    print(
        f"Scheme={args.scheme} | Allocation={sys_cfg.pattern_bits}+{sys_cfg.phase_bits}+{sys_cfg.data_bits} "
        f"| Ka={sys_cfg.ka} | Eb/N0={sys_cfg.eb_n0_db:.2f} dB | N0={sys_cfg.n0:.5f}"
    )

    positions = generate_row_balanced_patterns(
        n_complex=sys_cfg.n_complex,
        num_patterns=sys_cfg.num_patterns,
        num_symbols=sys_cfg.num_symbols,
        seed=args.seed,
    )
    if args.scheme == "fixed":
        phase_weights = fixed_angle_phase_table(sys_cfg.num_tags, sys_cfg.num_symbols)
    elif args.scheme == "random":
        phase_weights, max_corr = random_minimax_phase_table(
            sys_cfg.num_tags, sys_cfg.num_symbols
        )
        print(f"Selected minimax random phase table: max|C_tu|={max_corr:.5f}")
    else:
        phase_weights = zero_phase_table(sys_cfg.num_symbols)

    codec = Polar5GCodec(
        code_length=sys_cfg.code_length,
        data_bits=sys_cfg.data_bits,
        list_size=sys_cfg.list_size,
        llr_clip=rx_cfg.llr_clip,
        device=args.device,
    )

    if args.scheme == "conventional":
        receiver = ConventionalODMAReceiver(
            positions=positions,
            codec=codec,
            sys_cfg=sys_cfg,
            rx_cfg=rx_cfg,
            enable_local_partner=args.conventional_local_partner,
        )
    else:
        receiver = PhaseTaggedODMAReceiver(
            positions=positions,
            phase_weights=phase_weights,
            codec=codec,
            sys_cfg=sys_cfg,
            rx_cfg=rx_cfg,
            fixed_angle=(args.scheme == "fixed"),
        )

    pupes = []
    falses = []
    for f_idx in range(1, args.frames + 1):
        t0 = time.perf_counter()
        frame = generate_frame(sys_cfg, seed=args.seed + 1000 * f_idx)
        y, truth = transmit(positions, phase_weights, codec, frame, sys_cfg)
        outputs, info = receiver.receive(y)
        metrics = evaluate_outputs(truth, outputs)
        elapsed = time.perf_counter() - t0
        pupes.append(metrics["pupe"])
        falses.append(metrics["false_outputs"])
        print(
            f"[Frame {f_idx:02d}/{args.frames:02d}] "
            f"PUPE={100.0 * metrics['pupe']:.2f}% "
            f"(missed={metrics['missed']}/{sys_cfg.ka}, false={metrics['false_outputs']}) "
            f"| rounds={info['rounds']} ({info['stop_reason']}) | {elapsed:.1f}s"
        )

    print(
        f"Summary ({args.frames} frame(s)): "
        f"mean PUPE={100.0 * float(np.mean(pupes)):.2f}%, "
        f"mean false/frame={float(np.mean(falses)):.2f}"
    )


if __name__ == "__main__":
    main()
