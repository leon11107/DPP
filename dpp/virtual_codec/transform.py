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
        qscale_qp_min: int = 18,
        qscale_qp_max: int = 42,
        global_deadzone_beta: float = 0.0,
        band_qscale_strength: float = 0.0,
        band_qscale_qp_slope: float = 0.0,
        deadzone_base: float = 0.0,
        deadzone_band_strength: float = 0.0,
        deadzone_qp_slope: float = 0.0,
        qp_reference: int = 18,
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
        band_map = self._build_band_map(device=torch.device("cpu"), dtype=torch.float32)
        self.register_buffer("band_map", band_map, persistent=False)
        self.qscale_qp_min = int(qscale_qp_min)
        self.qscale_qp_max = int(qscale_qp_max)
        self.global_deadzone_beta = float(global_deadzone_beta)
        self.band_qscale_strength = float(band_qscale_strength)
        self.band_qscale_qp_slope = float(band_qscale_qp_slope)
        self.deadzone_base = float(deadzone_base)
        self.deadzone_band_strength = float(deadzone_band_strength)
        self.deadzone_qp_slope = float(deadzone_qp_slope)
        self.qp_reference = int(qp_reference)

    def _build_band_map(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        bs = self.block_size
        vals = torch.zeros((bs, bs), device=device, dtype=dtype)
        denom = float(max(1, 2 * (bs - 1)))
        for y in range(bs):
            for x in range(bs):
                vals[y, x] = float(x + y) / denom
        return vals.view(1, 1, bs, bs)

    def qp_to_qstep(self, qp: torch.Tensor) -> torch.Tensor:
        qp = qp.to(dtype=torch.int64)
        base = self.base_qstep[qp % 6]
        qstep = base * (2.0 ** torch.div(qp, 6, rounding_mode="floor"))
        return qstep

    def _compression_strength_t(self, qstep_base: torch.Tensor) -> torch.Tensor:
        qstep_min = self.qp_to_qstep(torch.full_like(qstep_base.reshape(-1), self.qscale_qp_min)).view_as(qstep_base)
        qstep_max = self.qp_to_qstep(torch.full_like(qstep_base.reshape(-1), self.qscale_qp_max)).view_as(qstep_base)
        eps = 1e-8
        log_q = torch.log(qstep_base + eps)
        log_min = torch.log(qstep_min + eps)
        log_max = torch.log(qstep_max + eps)
        t = (log_q - log_min) / (log_max - log_min + eps)
        return t.clamp(0.0, 1.0)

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
        t = self._compression_strength_t(qstep)
        qstep_ref = self.qp_to_qstep(torch.full_like(qp, self.qp_reference)).view(-1, 1, 1, 1).clamp_min(1e-6)
        rel_log_qstep = torch.log2(qstep / qstep_ref)
        blocks = self._to_blocks(residual * 255.0)
        forward_core = self.forward_core.to(dtype=residual.dtype)
        inverse_core = self.inverse_core.to(dtype=residual.dtype)
        band_map = self.band_map.to(device=residual.device, dtype=residual.dtype)
        coeffs = forward_core @ blocks @ forward_core.t()
        band_qscale = torch.exp(
            band_map
            * (
                self.band_qscale_strength
                + self.band_qscale_qp_slope * rel_log_qstep
            )
        )
        effective_qstep = qstep * band_qscale
        global_deadzone = self.global_deadzone_beta * t * qstep
        band_deadzone_gate = 1.0 + self.deadzone_band_strength * band_map
        deadzone = (
            global_deadzone * band_deadzone_gate
            + self.deadzone_base
            + self.deadzone_qp_slope * rel_log_qstep
        ).clamp_min(0.0)
        coeffs_shrunk = coeffs.sign() * torch.clamp(coeffs.abs() - deadzone, min=0.0)
        quant = coeffs_shrunk / effective_qstep
        quant_soft = quant
        quant_hard = torch.round(quant)
        if self.training:
            quant_for_entropy = quant_soft + torch.empty_like(quant).uniform_(-0.5, 0.5)
        else:
            quant_for_entropy = quant_hard
        quantized_ste = quant_hard - quant_soft.detach() + quant_soft
        dequant = quantized_ste * effective_qstep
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
