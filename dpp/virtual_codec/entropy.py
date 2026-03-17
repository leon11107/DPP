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


class FactorizedEntropyModel(nn.Module):
    def __init__(
        self,
        channels: int = 16,
        kernel_size: int = 3,
        eps: float = 1e-4,
        filters: tuple[int, ...] = (3, 3, 3),
        init_scale: float = 10.0,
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

    def divisive_normalize(self, coeffs: torch.Tensor) -> torch.Tensor:
        denom = F.avg_pool2d(
            coeffs.abs(),
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.kernel_size // 2,
        )
        gain = self.log_gain.exp().view(1, -1, 1, 1)
        return coeffs / (denom + gain + self.eps)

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

    def _likelihood(self, values: torch.Tensor) -> torch.Tensor:
        upper = torch.sigmoid(self._logits_cumulative(values + 0.5))
        lower = torch.sigmoid(self._logits_cumulative(values - 0.5))
        return (upper - lower).clamp_min(1e-9)

    def forward(self, coeffs: torch.Tensor) -> EntropyOutput:
        z = self.divisive_normalize(coeffs)
        b, c, h, w = z.shape
        if c != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {c}")
        values = z.permute(0, 2, 3, 1).reshape(-1, c, 1)
        probs = self._likelihood(values).reshape(b, h, w, c).permute(0, 3, 1, 2)
        bits = -torch.log2(probs)
        rate_loss = bits.mean()
        bpp = bits.sum(dim=(1, 2, 3)) / (coeffs.shape[-2] * coeffs.shape[-1] * coeffs.shape[1])
        return EntropyOutput(
            normalized=z,
            rate_loss=rate_loss,
            bpp=bpp,
        )
