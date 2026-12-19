# Phase-Tagged ODMA for Unsourced Random Access

Reference simulation code for **"Phase-Tagged On-Off Division Multiple Access for Unsourced Random Access"**.

## Overview

This repository provides a standalone Python/PyTorch implementation of fixed-angle phase-tagged on-off division multiple access (ODMA) over a synchronous complex Gaussian multiple access channel (GMAC), along with the minimax random-tag and conventional unrotated-QPSK ODMA baselines:

- **Transmitter (`phase_tagged_odma/codebook.py`, `channel.py`, `polar.py`)**:
  - Message partitioning into pattern bits $B_s$, phase bits $B_\phi$, and data bits $B_c = B - B_s - B_\phi$.
  - Row-balanced on-off pattern book generation and fixed-angle QPSK phase rotation table $\theta_{tj} = t\pi/(2T)$ (default $T=4$, $\theta_{tj} = t\pi/8$).
  - 5G NR Polar coding ($N=512$, `CRC24C`, input interleaving) via Sionna + PyTorch.
- **Receiver (`phase_tagged_odma/detector.py`, `receiver.py`)**:
  - Active on-off pattern detection and extrinsic interference variance calibration with position-level projection reuse for fixed-angle tagging.
  - Multi-stage block-level phase-tag ranking, single- and pair-tag soft demapping, CRC-aided SCL decoding ($L=128$), post-decoding tag re-estimation, local partner collision resolution, and final simultaneous tag refinement.
  - Conventional ODMA baseline receiver with top-4 overlapping interferer QPSK marginalization.
  - Built-in CLI switches for receiver component ablations.

## Repository Structure

```text
phase-tagged-odma/
├── phase_tagged_odma/
│   ├── __init__.py
│   ├── config.py        # System and receiver configuration dataclasses
│   ├── codebook.py      # Row-balanced pattern book and fixed/random phase tables
│   ├── polar.py         # 5G NR Polar + CRC24C + SCL codec (Sionna / PyTorch)
│   ├── channel.py       # Synchronous complex GMAC channel and PUPE evaluation
│   ├── detector.py      # Active pattern detection and soft interference estimation
│   └── receiver.py      # Iterative SIC receivers (phase-tagged & conventional)
├── run_simulation.py    # Main CLI entry point
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ with PyTorch (CUDA recommended for $L=128$ SCL decoding) and `sionna-no-rt`:

```bash
pip install -r requirements.txt
```

## Usage

### Fixed-Angle Phase-Tagged ODMA ($12+2+86$, $T=4$)

```bash
python run_simulation.py --scheme fixed --ka 200 --eb-n0-db 0.6 --frames 5
```

### Minimax Random Phase Tags ($12+2+86$, $T=4$)

```bash
python run_simulation.py --scheme random --ka 200 --eb-n0-db 0.6 --frames 5
```

### Conventional ODMA Baselines ($12+88$ and $14+86$)

```bash
# Equal pattern count (4,096 patterns, 12+88)
python run_simulation.py --scheme conventional --pattern-bits 12 --ka 200 --eb-n0-db 0.6 --frames 5

# Equal complete collision probability (16,384 patterns, 14+86)
python run_simulation.py --scheme conventional --pattern-bits 14 --ka 200 --eb-n0-db 0.6 --frames 5
```

### Alternative Tag Count ($T=2$, $12+1+87$) and Receiver Ablations

```bash
# T = 2 fixed-angle tagging
python run_simulation.py --scheme fixed --phase-bits 1 --ka 200 --eb-n0-db 0.6 --frames 5

# Receiver ablations
python run_simulation.py --scheme fixed --no-pair-local --ka 200 --eb-n0-db 0.6 --frames 5
python run_simulation.py --scheme fixed --no-recheck --ka 200 --eb-n0-db 0.6 --frames 5
python run_simulation.py --scheme fixed --no-multistage --ka 200 --eb-n0-db 0.6 --frames 5
```

## License

MIT License. See [LICENSE](LICENSE).
