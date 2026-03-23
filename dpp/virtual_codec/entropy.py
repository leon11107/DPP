from __future__ import annotations

from dataclasses import dataclass

import math

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class EntropyOutput:
    normalized: torch.Tensor
    rate_loss: torch.Tensor
    bpp: torch.Tensor
    factorized_rate_loss: torch.Tensor
    factorized_bpp: torch.Tensor
    occ_ratio: torch.Tensor
    hf_occ_ratio: torch.Tensor
    tail_ratio: torch.Tensor
    hf_tail_ratio: torch.Tensor
    subband_nz_ratio: torch.Tensor
    subband_ge2_ratio: torch.Tensor
    subband_mag_mean: torch.Tensor
    hybrid_entropy_term: torch.Tensor
    hybrid_occ_term: torch.Tensor
    hybrid_tail_term: torch.Tensor
    hybrid_mag_term: torch.Tensor
    hybrid_log_qstep_term: torch.Tensor
    hybrid_bias_term: torch.Tensor
    hybrid_rate_loss: torch.Tensor
    hybrid_bpp: torch.Tensor


class FactorizedEntropyModel(nn.Module):
    def __init__(
        self,
        channels: int = 16,
        kernel_size: int = 3,
        eps: float = 1e-4,
        filters: tuple[int, ...] = (3, 3, 3),
        init_scale: float = 10.0,
        hybrid_w_entropy: float = 0.043931,
        hybrid_w_occ: float = 0.38694827,
        hybrid_w_tail: float = 1.91376331,
        hybrid_w_mag: float = 0.0,
        hybrid_w_qstep: float = 0.0,
        hybrid_bias: float = 0.0,
        hybrid_occ_threshold: float = 0.5,
        hybrid_tail_threshold: float = 1.5,
        hybrid_sigmoid_slope: float = 8.0,
        hybrid_use_hf_tail: bool = True,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = kernel_size
        self.eps = eps
        self.log_gain = nn.Parameter(torch.zeros(channels))
        self.filters = tuple(int(v) for v in filters)

        sizes = (1,) + self.filters + (1,)
        scale = float(init_scale) ** (1.0 / (len(self.filters) + 1))
        self.matrices = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.factors = nn.ParameterList()
        for i in range(len(sizes) - 1):
            in_ch = sizes[i]
            out_ch = sizes[i + 1]
            init = math.log(math.expm1(1.0 / (scale * out_ch)))
            matrix = torch.full((self.channels, out_ch, in_ch), init, dtype=torch.float32)
            self.matrices.append(nn.Parameter(matrix))
            bias = torch.empty((self.channels, out_ch, 1), dtype=torch.float32).uniform_(-0.5, 0.5)
            self.biases.append(nn.Parameter(bias))
            if i < len(sizes) - 2:
                factor = torch.zeros((self.channels, out_ch, 1), dtype=torch.float32)
                self.factors.append(nn.Parameter(factor))
        self.hybrid_occ_threshold = float(hybrid_occ_threshold)
        self.hybrid_tail_threshold = float(hybrid_tail_threshold)
        self.hybrid_sigmoid_slope = float(hybrid_sigmoid_slope)
        self.hybrid_use_hf_tail = bool(hybrid_use_hf_tail)
        group_index = self._default_group_index(self.channels)
        self.register_buffer("hybrid_group_index", group_index, persistent=True)
        self.hybrid_group_count = int(group_index.max().item()) + 1
        self.hybrid_base_weight = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_occ_group_weights = nn.Parameter(torch.zeros(self.hybrid_group_count, dtype=torch.float32))
        self.hybrid_tail_group_weights = nn.Parameter(torch.zeros(self.hybrid_group_count, dtype=torch.float32))
        self.hybrid_mag_group_weights = nn.Parameter(torch.zeros(self.hybrid_group_count, dtype=torch.float32))
        self.hybrid_occ_gate_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_occ_gate_slope = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_tail_gate_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_tail_gate_slope = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_mag_gate_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_mag_gate_slope = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_log_qstep_weight = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.hybrid_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.configure_hybrid(
            w_entropy=hybrid_w_entropy,
            w_occ=hybrid_w_occ,
            w_tail=hybrid_w_tail,
            w_mag=hybrid_w_mag,
            w_qstep=hybrid_w_qstep,
            bias=hybrid_bias,
            occ_threshold=hybrid_occ_threshold,
            tail_threshold=hybrid_tail_threshold,
            sigmoid_slope=hybrid_sigmoid_slope,
            use_hf_tail=hybrid_use_hf_tail,
        )

    @staticmethod
    def _default_group_index(channels: int) -> torch.Tensor:
        side = int(math.isqrt(channels))
        if side * side != channels:
            return torch.zeros(channels, dtype=torch.long)
        group_index = []
        for idx in range(channels):
            y = idx // side
            x = idx % side
            band_sum = x + y
            if band_sum == 0:
                group = 0  # DC
            elif band_sum <= 2:
                group = 1  # low
            elif band_sum <= 4:
                group = 2  # mid
            else:
                group = 3  # high
            group_index.append(group)
        return torch.tensor(group_index, dtype=torch.long)

    @staticmethod
    def _inverse_softplus(value: float) -> float:
        value = max(float(value), 1e-8)
        if value > 20.0:
            return value
        return math.log(math.expm1(value))

    @staticmethod
    def _group_means(values: torch.Tensor, group_index: torch.Tensor, group_count: int) -> torch.Tensor:
        grouped = []
        for group in range(group_count):
            mask = group_index == group
            grouped.append(values[:, mask].mean(dim=1))
        return torch.stack(grouped, dim=1)

    def configure_hybrid(
        self,
        *,
        w_entropy: float | None = None,
        w_occ: float | None = None,
        w_tail: float | None = None,
        w_mag: float | None = None,
        w_qstep: float | None = None,
        bias: float | None = None,
        occ_threshold: float | None = None,
        tail_threshold: float | None = None,
        sigmoid_slope: float | None = None,
        use_hf_tail: bool | None = None,
    ) -> None:
        if w_entropy is not None:
            self.hybrid_base_weight.data.fill_(self._inverse_softplus(float(w_entropy)))
        if w_occ is not None:
            per_group_occ = float(w_occ) / float(self.hybrid_group_count)
            self.hybrid_occ_group_weights.data.fill_(self._inverse_softplus(per_group_occ))
            self.hybrid_occ_gate_bias.data.fill_(self._inverse_softplus(1.0))
            self.hybrid_occ_gate_slope.data.zero_()
        if w_tail is not None:
            if use_hf_tail is None:
                use_hf_tail = self.hybrid_use_hf_tail
            tail_mask = torch.ones(self.hybrid_group_count, dtype=torch.bool, device=self.hybrid_tail_group_weights.device)
            tail_mask[0] = False
            if not bool(use_hf_tail):
                tail_mask[:] = True
            denom = max(1, int(tail_mask.sum().item()))
            per_group_tail = float(w_tail) / float(denom)
            self.hybrid_tail_group_weights.data.fill_(self._inverse_softplus(1e-8))
            self.hybrid_tail_group_weights.data[tail_mask] = self._inverse_softplus(per_group_tail)
            self.hybrid_tail_gate_bias.data.fill_(self._inverse_softplus(1.0))
            self.hybrid_tail_gate_slope.data.zero_()
        if w_mag is not None:
            per_group_mag = float(w_mag) / float(self.hybrid_group_count)
            self.hybrid_mag_group_weights.data.fill_(self._inverse_softplus(max(per_group_mag, 1e-8)))
            self.hybrid_mag_gate_bias.data.fill_(self._inverse_softplus(1.0))
            self.hybrid_mag_gate_slope.data.zero_()
        if w_qstep is not None:
            self.hybrid_log_qstep_weight.data.fill_(float(w_qstep))
        if bias is not None:
            self.hybrid_bias.data.fill_(float(bias))
        if occ_threshold is not None:
            self.hybrid_occ_threshold = float(occ_threshold)
        if tail_threshold is not None:
            self.hybrid_tail_threshold = float(tail_threshold)
        if sigmoid_slope is not None:
            self.hybrid_sigmoid_slope = float(sigmoid_slope)
        if use_hf_tail is not None:
            self.hybrid_use_hf_tail = bool(use_hf_tail)

    def _logits_cumulative(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = inputs.permute(1, 2, 0)  # [C, 1, N]
        for i, matrix in enumerate(self.matrices):
            weight = F.softplus(matrix).to(dtype=logits.dtype)
            bias = self.biases[i].to(dtype=logits.dtype)
            logits = torch.matmul(weight, logits) + bias
            if i < len(self.factors):
                factor = torch.tanh(self.factors[i]).to(dtype=logits.dtype)
                logits = logits + factor * torch.tanh(logits)
        return logits.permute(2, 0, 1)  # [N, C, 1]

    def _likelihood(self, values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        # 修改點 1：先加減 0.5 (原始 Y 空間的量化邊界)，再除以局部 scale (D) 映射到 Z 空間
        upper = torch.sigmoid(self._logits_cumulative((values + 0.5) / scales))
        lower = torch.sigmoid(self._logits_cumulative((values - 0.5) / scales))
        return (upper - lower).clamp_min(1e-9)

    def forward(
        self,
        coeffs: torch.Tensor,
        qstep: torch.Tensor | None = None,
    ) -> EntropyOutput:
        # 修改點 2：不要先算出 z，而是分別保留 coeffs (也就是 y) 和 scales (也就是 D)
        denom = F.avg_pool2d(
            coeffs.abs(),
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.kernel_size // 2,
        )
        gain = self.log_gain.exp().view(1, -1, 1, 1)
        scales = denom + gain + self.eps  # 這就是局部尺度 D

        b, c, h, w = coeffs.shape
        if c != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {c}")
            
        # 攤平 coeffs 和 scales
        values_flat = coeffs.permute(0, 2, 3, 1).reshape(-1, c, 1)
        scales_flat = scales.permute(0, 2, 3, 1).reshape(-1, c, 1)

        # 修改點 3：將 Y 空間的數值與對應的 D 一起傳入 _likelihood
        probs = self._likelihood(values_flat, scales_flat).reshape(b, h, w, c).permute(0, 3, 1, 2)
        bits = -torch.log2(probs)
        factorized_rate_loss = bits.mean()
        factorized_bpp = bits.sum(dim=(1, 2, 3)) / (coeffs.shape[-2] * coeffs.shape[-1] * coeffs.shape[1])

        q_abs = coeffs.abs()
        sigmoid_slope = float(self.hybrid_sigmoid_slope)
        subband_nz_ratio = torch.sigmoid(
            sigmoid_slope * (q_abs - float(self.hybrid_occ_threshold))
        ).mean(dim=(2, 3))
        subband_ge2_ratio = torch.sigmoid(
            sigmoid_slope * (q_abs - float(self.hybrid_tail_threshold))
        ).mean(dim=(2, 3))
        subband_mag_mean = q_abs.mean(dim=(2, 3))
        occ_ratio = subband_nz_ratio.mean(dim=1)
        tail_ratio = subband_ge2_ratio.mean(dim=1)
        hf_occ_ratio = subband_nz_ratio[:, 1:].mean(dim=1) if c > 1 else occ_ratio
        hf_tail_ratio = subband_ge2_ratio[:, 1:].mean(dim=1) if c > 1 else tail_ratio
        group_index = self.hybrid_group_index.to(device=coeffs.device)
        group_nz_ratio = self._group_means(subband_nz_ratio, group_index, self.hybrid_group_count)
        group_ge2_ratio = self._group_means(subband_ge2_ratio, group_index, self.hybrid_group_count)
        group_mag_mean = self._group_means(subband_mag_mean, group_index, self.hybrid_group_count)

        base_weight = F.softplus(self.hybrid_base_weight).to(dtype=coeffs.dtype)
        if qstep is None:
            log_qstep = torch.zeros_like(factorized_bpp)
        else:
            if qstep.ndim == 0:
                qstep = qstep.view(1)
            if qstep.ndim > 1:
                qstep = qstep.reshape(qstep.shape[0], -1).mean(dim=1)
            log_qstep = torch.log(qstep.to(device=coeffs.device, dtype=coeffs.dtype).clamp_min(1e-6))
        occ_weights = F.softplus(self.hybrid_occ_group_weights).to(device=coeffs.device, dtype=coeffs.dtype)
        tail_weights = F.softplus(self.hybrid_tail_group_weights).to(device=coeffs.device, dtype=coeffs.dtype)
        mag_weights = F.softplus(self.hybrid_mag_group_weights).to(device=coeffs.device, dtype=coeffs.dtype)
        occ_gate = F.softplus(
            self.hybrid_occ_gate_bias.to(device=coeffs.device, dtype=coeffs.dtype)
            + self.hybrid_occ_gate_slope.to(device=coeffs.device, dtype=coeffs.dtype) * log_qstep
        )
        tail_gate = F.softplus(
            self.hybrid_tail_gate_bias.to(device=coeffs.device, dtype=coeffs.dtype)
            + self.hybrid_tail_gate_slope.to(device=coeffs.device, dtype=coeffs.dtype) * log_qstep
        )
        mag_gate = F.softplus(
            self.hybrid_mag_gate_bias.to(device=coeffs.device, dtype=coeffs.dtype)
            + self.hybrid_mag_gate_slope.to(device=coeffs.device, dtype=coeffs.dtype) * log_qstep
        )
        hybrid_entropy_term = base_weight * factorized_bpp
        hybrid_occ_term = occ_gate * (group_nz_ratio * occ_weights.view(1, -1)).sum(dim=1)
        hybrid_tail_term = tail_gate * (group_ge2_ratio * tail_weights.view(1, -1)).sum(dim=1)
        hybrid_mag_term = mag_gate * (group_mag_mean * mag_weights.view(1, -1)).sum(dim=1)
        hybrid_log_qstep_term = self.hybrid_log_qstep_weight.to(
            device=coeffs.device,
            dtype=coeffs.dtype,
        ) * log_qstep
        hybrid_bias_term = self.hybrid_bias.to(device=coeffs.device, dtype=coeffs.dtype).expand_as(factorized_bpp)
        hybrid_bpp = (
            hybrid_entropy_term
            + hybrid_occ_term
            + hybrid_tail_term
            + hybrid_mag_term
            + hybrid_log_qstep_term
            + hybrid_bias_term
        )
        hybrid_bpp = hybrid_bpp.clamp_min(0.0)
        hybrid_rate_loss = hybrid_bpp.mean()

        return EntropyOutput(
            normalized=(coeffs / scales),  # 這裡輸出 z 供後續分析使用
            rate_loss=factorized_rate_loss,
            bpp=factorized_bpp,
            factorized_rate_loss=factorized_rate_loss,
            factorized_bpp=factorized_bpp,
            occ_ratio=occ_ratio,
            hf_occ_ratio=hf_occ_ratio,
            tail_ratio=tail_ratio,
            hf_tail_ratio=hf_tail_ratio,
            subband_nz_ratio=subband_nz_ratio,
            subband_ge2_ratio=subband_ge2_ratio,
            subband_mag_mean=subband_mag_mean,
            hybrid_entropy_term=hybrid_entropy_term,
            hybrid_occ_term=hybrid_occ_term,
            hybrid_tail_term=hybrid_tail_term,
            hybrid_mag_term=hybrid_mag_term,
            hybrid_log_qstep_term=hybrid_log_qstep_term,
            hybrid_bias_term=hybrid_bias_term,
            hybrid_rate_loss=hybrid_rate_loss,
            hybrid_bpp=hybrid_bpp,
        )
