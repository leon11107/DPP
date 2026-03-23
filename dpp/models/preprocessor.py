from __future__ import annotations

import torch
from torch import nn


class DPPPreprocessor(nn.Module):
    """Paper-inspired luminance preprocessor from the SPIE preprint."""

    def __init__(
        self,
        residual_mode: bool = True,
        residual_strength: float = 1.0,
        final_init_std: float = 1e-3,
    ) -> None:
        super().__init__()
        dilations = (1, 1, 2, 4, 8, 1)
        channels = (1, 16, 16, 16, 16, 16, 1)
        layers = []
        for idx, dilation in enumerate(dilations):
            in_ch = channels[idx]
            out_ch = channels[idx + 1]
            layers.append(
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=3,
                    padding=dilation,
                    dilation=dilation,
                )
            )
            if idx != len(dilations) - 1:
                layers.append(nn.PReLU(out_ch))
        self.net = nn.Sequential(*layers)
        self.residual_mode = residual_mode
        self.residual_strength = float(residual_strength)
        self.final_init_std = float(final_init_std)
        final_conv = next(module for module in reversed(self.net) if isinstance(module, nn.Conv2d))
        if self.final_init_std > 0.0:
            nn.init.normal_(final_conv.weight, mean=0.0, std=self.final_init_std)
        else:
            nn.init.zeros_(final_conv.weight)
        nn.init.zeros_(final_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.residual_mode:
            out = x + self.residual_strength * out
        return torch.clamp(out, 0.0, 1.0)
