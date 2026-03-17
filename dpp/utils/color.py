from __future__ import annotations

import torch


def rgb_to_yuv(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14713 * r - 0.28886 * g + 0.436 * b
    v = 0.615 * r - 0.51499 * g - 0.10001 * b
    return torch.cat([y, u, v], dim=1)


def yuv_to_rgb(yuv: torch.Tensor) -> torch.Tensor:
    y, u, v = yuv[:, 0:1], yuv[:, 1:2], yuv[:, 2:3]
    r = y + 1.13983 * v
    g = y - 0.39465 * u - 0.58060 * v
    b = y + 2.03211 * u
    return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)


def replace_luma(rgb: torch.Tensor, new_y: torch.Tensor) -> torch.Tensor:
    yuv = rgb_to_yuv(rgb)
    yuv[:, 0:1] = new_y
    return yuv_to_rgb(yuv)
