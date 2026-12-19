"""5G NR Polar codec with CRC24C, input interleaving, and SCL decoding via Sionna."""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from sionna.phy.fec.crc import CRCDecoder, CRCEncoder
from sionna.phy.fec.polar import Polar5GEncoder, PolarEncoder, PolarSCLDecoder
from sionna.phy.fec.polar.utils import generate_5g_ranking


class Polar5GCodec:
    """5G NR Polar(N, data_bits + 24) codec using CRC24C and SCL decoding."""

    def __init__(
        self,
        code_length: int = 512,
        data_bits: int = 86,
        list_size: int = 128,
        llr_clip: float = 40.0,
        device: str = "auto",
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.n = int(code_length)
        self.data_bits = int(data_bits)
        self.crc_bits = 24
        self.k = self.data_bits + self.crc_bits
        self.list_size = int(list_size)
        self.llr_clip = float(llr_clip)

        frozen, _ = generate_5g_ranking(self.k, self.n)
        self.interleave = Polar5GEncoder.input_interleaver(None, np.arange(self.k))
        self.inverse = np.argsort(self.interleave)
        self.inverse_dev = torch.as_tensor(self.inverse, device=self.device)

        # Encoding runs on CPU in float64 for bit-exact determinism.
        self.encoder = PolarEncoder(frozen, self.n, precision="double", device="cpu")
        self.crc_encoder = CRCEncoder(
            "CRC24C", k=self.data_bits, precision="double", device="cpu"
        )

        # SCL decoding runs on the target device (CUDA or CPU).
        use_cpu_only = self.device.type == "cpu"
        self.decoder = PolarSCLDecoder(
            frozen,
            self.n,
            list_size=self.list_size,
            crc_degree="CRC24C",
            ind_iil_inv=self.inverse,
            return_crc_status=True,
            use_fast_scl=True,
            use_hybrid_sc=False,
            cpu_only=use_cpu_only,
            precision="double",
            device=str(self.device),
        )
        crc_enc_dev = CRCEncoder(
            "CRC24C", k=self.data_bits, precision="double", device=str(self.device)
        )
        self.crc_decoder = CRCDecoder(
            crc_enc_dev, precision="double", device=str(self.device)
        )

    @torch.inference_mode()
    def encode(self, payload: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Encode binary payloads of shape ``(..., data_bits)`` into ``(..., N)``."""
        x = torch.as_tensor(np.asarray(payload, dtype=np.float64))
        crc = self.crc_encoder(x)
        code = self.encoder(crc[..., self.interleave])
        return code.numpy().astype(np.int8), crc.numpy().astype(np.int8)

    def symbols(self, payload: np.ndarray) -> np.ndarray:
        """Map binary payloads to QPSK symbols ``s_j = (1 - 2 c_{2j}) + i (1 - 2 c_{2j+1})``."""
        code, _ = self.encode(payload)
        b = 1.0 - 2.0 * code.astype(np.float64)
        return b[..., 0::2] + 1j * b[..., 1::2]

    @torch.inference_mode()
    def decode_batch(
        self, llrs: Sequence[np.ndarray], batch_size: int = 16
    ) -> List[Optional[bytes]]:
        """Decode a list of bit-LLR vectors (positive = bit 0) into CRC-valid payload bytes."""
        if not llrs:
            return []
        results: List[Optional[bytes]] = []
        for start in range(0, len(llrs), batch_size):
            chunk = np.asarray(llrs[start : start + batch_size], dtype=np.float64)
            # Sionna PolarSCLDecoder uses logit = log P(1)/P(0), opposite to our LLR convention.
            x = torch.as_tensor(
                -np.clip(chunk, -self.llr_clip, self.llr_clip),
                dtype=torch.float64,
                device=self.device,
            )
            u, valid = self.decoder(x)
            decoded = u[..., self.inverse_dev]
            _, check = self.crc_decoder(decoded)
            valid = valid & check.reshape(valid.shape)
            out = decoded[:, : self.data_bits].cpu().numpy().astype(np.int8)
            ok = valid.cpu().numpy()
            for i in range(len(out)):
                results.append(out[i].tobytes() if ok[i] else None)
        return results
