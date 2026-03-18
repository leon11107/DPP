from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from dpp.config import BASE_QSTEP


@dataclass(slots=True)
class TransformOutput:
    coeffs: torch.Tensor
    quantized_subbands: torch.Tensor
    reconstructed_residual: torch.Tensor
    qstep: torch.Tensor


def h264_core_matrices(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    forward = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 1.0, -1.0, -2.0],
            [1.0, -1.0, -1.0, 1.0],
            [1.0, -2.0, 2.0, -1.0],
        ],
        device=device,
        dtype=dtype,
    )
    inverse = torch.tensor(
        [
            [0.25, 0.2, 0.25, 0.1],
            [0.25, 0.1, -0.25, -0.2],
            [0.25, -0.1, -0.25, 0.2],
            [0.25, -0.2, 0.25, -0.1],
        ],
        device=device,
        dtype=dtype,
    )
    return forward, inverse


class BlockDCTQuantizer(nn.Module):
    def __init__(
        self,
        block_size: int = 4,
    ) -> None:
        super().__init__()
        if block_size != 4:
            raise ValueError("paper-inspired transform only supports 4x4 blocks")
        self.block_size = block_size
        forward_core, inverse_core = h264_core_matrices(torch.device("cpu"), torch.float32)
        self.register_buffer(
            "base_qstep",
            torch.tensor(BASE_QSTEP, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("forward_core", forward_core, persistent=False)
        self.register_buffer("inverse_core", inverse_core, persistent=False)

    def qp_to_qstep(self, qp: torch.Tensor) -> torch.Tensor:
        qp = qp.to(dtype=torch.int64)
        base = self.base_qstep[qp % 6]
        qstep = base * (2.0 ** torch.div(qp, 6, rounding_mode="floor"))
        return qstep

    def _to_blocks(self, x: torch.Tensor) -> torch.Tensor:
        bs = self.block_size
        unfolded = F.unfold(x, kernel_size=bs, stride=bs)
        b, _, l = unfolded.shape
        return unfolded.transpose(1, 2).reshape(b, l, bs, bs)

    def _from_blocks(self, blocks: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bs = self.block_size
        b, l, _, _ = blocks.shape
        flat = blocks.reshape(b, l, bs * bs).transpose(1, 2)
        return F.fold(flat, output_size=(height, width), kernel_size=bs, stride=bs)

    def _blocks_to_subbands(self, blocks: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bs = self.block_size
        gh, gw = height // bs, width // bs
        subbands = blocks.reshape(blocks.shape[0], gh, gw, bs, bs).permute(0, 3, 4, 1, 2)
        return subbands.reshape(blocks.shape[0], bs * bs, gh, gw)

    def forward(
        self,
        residual: torch.Tensor,
        qp: torch.Tensor | int,
    ) -> TransformOutput:
        if not torch.is_tensor(qp):
            qp = torch.tensor([qp], device=residual.device)
        if qp.ndim == 0:
            qp = qp.unsqueeze(0)
        if qp.shape[0] == 1 and residual.shape[0] > 1:
            qp = qp.expand(residual.shape[0])
        qstep = self.qp_to_qstep(qp).view(-1, 1, 1, 1)
        qstep = qstep.clamp_min(1e-6)
        blocks = self._to_blocks(residual * 255.0)
        forward_core = self.forward_core.to(dtype=residual.dtype)
        inverse_core = self.inverse_core.to(dtype=residual.dtype)
        coeffs = forward_core @ blocks @ forward_core.t()
        quant = coeffs / qstep
        if self.training:
            quant_for_entropy = quant + torch.empty_like(quant).uniform_(-0.5, 0.5)
        else:
            quant_for_entropy = torch.round(quant)
        quantized_ste = torch.round(quant) - quant.detach() + quant
        dequant = quantized_ste * qstep
        recon_blocks = inverse_core @ dequant @ inverse_core.t()
        reconstructed = self._from_blocks(recon_blocks, residual.shape[-2], residual.shape[-1]) / 255.0
        quantized_subbands = self._blocks_to_subbands(
            quant_for_entropy,
            residual.shape[-2],
            residual.shape[-1],
        )
        coeff_maps = self._blocks_to_subbands(coeffs, residual.shape[-2], residual.shape[-1])
        return TransformOutput(
            coeffs=coeff_maps,
            quantized_subbands=quantized_subbands,
            reconstructed_residual=reconstructed,
            qstep=qstep,
        )
