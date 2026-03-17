from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16


@dataclass(slots=True)
class PerceptualBatch:
    probs: torch.Tensor
    mos: torch.Tensor


class KonIQPerceptualModel(nn.Module):
    """No-reference IQA model that predicts the 5-way ACR distribution."""

    def __init__(
        self,
        pretrained: bool = True,
        layer_fusion: bool = False,
        tap_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = vgg16(weights=weights).features
        self.layer_fusion = bool(layer_fusion)
        if self.layer_fusion:
            default_taps = (4, 9, 16, 23, 30)
            taps = default_taps if tap_indices is None else tuple(int(v) for v in tap_indices)
            if len(taps) == 0:
                raise ValueError("tap_indices must not be empty when layer_fusion is enabled")
            self.tap_indices = tuple(sorted(set(taps)))
        else:
            self.tap_indices = tuple()

        # imageNet mean/std
        self.register_buffer(
            "mean",
            torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(output_size=1)
        self.pool = nn.AdaptiveMaxPool2d(output_size=1)
        if self.layer_fusion:
            channels_by_tap = self._tap_channels()
            missing = [idx for idx in self.tap_indices if idx not in channels_by_tap]
            if missing:
                raise ValueError(f"tap_indices out of range for VGG16 features: {missing}")
            head_in = sum(channels_by_tap[idx] for idx in self.tap_indices)
        else:
            head_in = 512
        self.head = nn.Linear(head_in, 5)

    def _tap_channels(self) -> dict[int, int]:
        channels: dict[int, int] = {}
        cur_channels = 3
        for idx, layer in enumerate(self.backbone):
            if isinstance(layer, nn.Conv2d):
                cur_channels = int(layer.out_channels)
            if idx in self.tap_indices:
                channels[idx] = cur_channels
        return channels

    def forward(self, x: torch.Tensor) -> PerceptualBatch:
        cur = (x - self.mean) / self.std
        pooled_features: list[torch.Tensor] = []
        for idx, layer in enumerate(self.backbone):
            cur = layer(cur)
            if self.layer_fusion and idx in self.tap_indices:
                pooled_features.append(self.avg_pool(cur).flatten(1))
        if self.layer_fusion:
            pooled = torch.cat(pooled_features, dim=1)
        else:
            pooled = self.pool(cur).flatten(1)
        logits = self.head(pooled)
        probs = torch.softmax(logits, dim=1)
        scores = torch.arange(1, 6, device=probs.device, dtype=probs.dtype)
        mos = (probs * scores.unsqueeze(0)).sum(dim=1)
        return PerceptualBatch(probs=probs, mos=mos)


def total_variation_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.abs(pred - target).sum(dim=1).mean()
