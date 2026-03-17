from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class MotionPrediction:
    predicted: torch.Tensor
    residual: torch.Tensor
    probs: torch.Tensor
    offsets: torch.Tensor


class MotionPredictor(nn.Module):
    def __init__(
        self,
        block_size: int = 8,
        search_radius: int = 12,
        temperature: float = 8.0,
        hard: bool = True,
        topk: int = 0,
        motion_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.search_radius = search_radius
        self.temperature = temperature
        self.hard = hard
        self.topk = topk
        self.motion_bias = motion_bias
        offsets = []
        for dy in range(-search_radius, search_radius + 1):
            for dx in range(-search_radius, search_radius + 1):
                offsets.append((dy, dx))
        intra_offsets = []
        for dy in range(-search_radius, search_radius + 1):
            if dy % block_size != 0:
                continue
            for dx in range(-search_radius, search_radius + 1):
                if dx % block_size != 0:
                    continue
                intra_offsets.append((dy, dx))
        if len(intra_offsets) == 0:
            intra_offsets = [(0, 0)]
        self.register_buffer(
            "offsets",
            torch.tensor(offsets, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "intra_offsets",
            torch.tensor(intra_offsets, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "offset_cost",
            torch.tensor([abs(dy) + abs(dx) for dy, dx in offsets], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "intra_offset_cost",
            torch.tensor([abs(dy) + abs(dx) for dy, dx in intra_offsets], dtype=torch.float32),
            persistent=False,
        )

    def _candidate_blocks(self, reference: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        b, c, h, w = reference.shape
        pad = self.search_radius
        ref = F.pad(reference, (pad, pad, pad, pad), mode="replicate")
        candidates = []
        for dy, dx in offsets.tolist():
            y0 = pad + dy
            x0 = pad + dx
            shifted = ref[:, :, y0 : y0 + h, x0 : x0 + w]
            candidates.append(
                F.unfold(shifted, kernel_size=self.block_size, stride=self.block_size)
            )
        return torch.stack(candidates, dim=1)

    def _causal_mask(self, offsets: torch.Tensor, device: torch.device) -> torch.Tensor:
        dy = offsets[:, 0]
        dx = offsets[:, 1]
        valid = (dy < 0) | ((dy == 0) & (dx < 0))
        return valid.to(device)

    def _predict(
        self,
        current: torch.Tensor,
        reference: torch.Tensor,
        causal_only: bool,
    ) -> MotionPrediction:
        current_blocks = F.unfold(
            current,
            kernel_size=self.block_size,
            stride=self.block_size,
        )
        if causal_only:
            offsets = self.intra_offsets
            offset_cost = self.intra_offset_cost
        else:
            offsets = self.offsets
            offset_cost = self.offset_cost
        candidates = self._candidate_blocks(reference, offsets=offsets)
        distances = (current_blocks.unsqueeze(1) - candidates).abs().mean(dim=2)
        distances = distances + self.motion_bias * offset_cost.view(1, -1, 1)
        if causal_only:
            valid = self._causal_mask(offsets=offsets, device=current.device).view(1, -1, 1)
            distances = distances.masked_fill(~valid, 1e4)
        num_candidates = distances.shape[1]
        if 0 < self.topk < num_candidates:
            topk_dist, topk_idx = distances.topk(k=self.topk, dim=1, largest=False)
            topk_probs = torch.softmax(-self.temperature * topk_dist, dim=1)
            probs = torch.zeros_like(distances).scatter_(1, topk_idx, topk_probs)
        else:
            probs = torch.softmax(-self.temperature * distances, dim=1)
        if self.hard:
            hard_idx = probs.argmax(dim=1, keepdim=True)
            hard = torch.zeros_like(probs).scatter_(1, hard_idx, 1.0)
            weights = hard + probs - probs.detach()
        else:
            weights = probs
        predicted_blocks = (weights.unsqueeze(2) * candidates).sum(dim=1)
        predicted = F.fold(
            predicted_blocks,
            output_size=current.shape[-2:],
            kernel_size=self.block_size,
            stride=self.block_size,
        )
        residual = current - predicted
        return MotionPrediction(
            predicted=predicted,
            residual=residual,
            probs=probs,
            offsets=offsets,
        )

    def forward_inter(self, current: torch.Tensor, previous: torch.Tensor) -> MotionPrediction:
        return self._predict(current, previous, causal_only=False)

    def forward_intra(self, current: torch.Tensor) -> MotionPrediction:
        return self._predict(current, current, causal_only=True)
