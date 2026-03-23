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
    expected_field: torch.Tensor | None = None
    best_field: torch.Tensor | None = None


class MotionPredictor(nn.Module):
    def __init__(
        self,
        block_size: int = 8,
        search_radius: int = 12,
        cost_mode: str = "l1",
        temperature: float = 8.0,
        hard: bool = True,
        topk: int = 0,
        motion_bias: float = 0.0,
        motion_nonzero_bias: float = 0.0,
        adaptive_nonzero_bias_strength: float = 0.0,
        adaptive_zero_margin: float = 0.15,
        adaptive_zero_sharpness: float = 12.0,
        adaptive_zero_max_prob_threshold: float = 0.025,
        adaptive_zero_prob_sharpness: float = 80.0,
        adaptive_zero_global_mv_threshold: float = 6.0,
        adaptive_zero_global_mv_sharpness: float = 0.8,
        inter_subpel_refine: bool = False,
        consistency_strength: float = 0.25,
        consistency_kernel: int = 3,
        adaptive_soft_strength: float = 0.7,
        adaptive_soft_topk: int = 9,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.search_radius = search_radius
        self.cost_mode = cost_mode
        self.temperature = temperature
        self.hard = hard
        self.topk = topk
        self.motion_bias = motion_bias
        self.motion_nonzero_bias = motion_nonzero_bias
        self.adaptive_nonzero_bias_strength = adaptive_nonzero_bias_strength
        self.adaptive_zero_margin = adaptive_zero_margin
        self.adaptive_zero_sharpness = adaptive_zero_sharpness
        self.adaptive_zero_max_prob_threshold = adaptive_zero_max_prob_threshold
        self.adaptive_zero_prob_sharpness = adaptive_zero_prob_sharpness
        self.adaptive_zero_global_mv_threshold = adaptive_zero_global_mv_threshold
        self.adaptive_zero_global_mv_sharpness = adaptive_zero_global_mv_sharpness
        self.inter_subpel_refine = inter_subpel_refine
        self.consistency_strength = consistency_strength
        self.consistency_kernel = max(1, int(consistency_kernel))
        self.adaptive_soft_strength = adaptive_soft_strength
        self.adaptive_soft_topk = max(0, int(adaptive_soft_topk))
        if self.cost_mode not in {"l1", "satd"}:
            raise ValueError(f"unsupported cost_mode: {self.cost_mode}")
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
                if dy < 0 or (dy == 0 and dx < 0):
                    intra_offsets.append((dy, dx))
        self.register_buffer(
            "offsets",
            torch.tensor(offsets, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "intra_offsets",
            torch.tensor(intra_offsets, dtype=torch.int64).reshape(-1, 2),
            persistent=False,
        )
        self.register_buffer(
            "offset_cost",
            torch.tensor([abs(dy) + abs(dx) for dy, dx in offsets], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "offset_nonzero_cost",
            torch.tensor([1.0 if (dy != 0 or dx != 0) else 0.0 for dy, dx in offsets], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "intra_offset_cost",
            torch.tensor([abs(dy) + abs(dx) for dy, dx in intra_offsets], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "intra_offset_nonzero_cost",
            torch.tensor([1.0 if (dy != 0 or dx != 0) else 0.0 for dy, dx in intra_offsets], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "hadamard",
            self._build_hadamard(block_size),
            persistent=False,
        )

    @staticmethod
    def _build_hadamard(size: int) -> torch.Tensor:
        if size <= 0 or (size & (size - 1)) != 0:
            raise ValueError("block_size for SATD must be a positive power of two")
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < size:
            h = torch.cat(
                (
                    torch.cat((h, h), dim=1),
                    torch.cat((h, -h), dim=1),
                ),
                dim=0,
            )
        return h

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

    def _apply_spatial_consistency(
        self,
        distances: torch.Tensor,
        current_blocks: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        if self.consistency_strength <= 0.0 or self.consistency_kernel <= 1:
            return distances
        if grid_h <= 1 and grid_w <= 1:
            return distances

        dist_maps = distances.view(distances.shape[0], distances.shape[1], grid_h, grid_w)
        pad = self.consistency_kernel // 2
        smooth_maps = F.avg_pool2d(
            dist_maps,
            kernel_size=self.consistency_kernel,
            stride=1,
            padding=pad,
        )

        # Low-texture blocks get more motion smoothing; noisy/textured blocks keep local decisions.
        block_var = current_blocks.var(dim=1, unbiased=False).view(current_blocks.shape[0], 1, grid_h, grid_w)
        norm = block_var / block_var.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        smooth_weight = self.consistency_strength / (1.0 + norm)
        blended = dist_maps + smooth_weight * (smooth_maps - dist_maps)
        return blended.view_as(distances)

    def _low_texture_gate(
        self,
        current_blocks: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        if self.adaptive_soft_strength <= 0.0:
            return torch.zeros(
                current_blocks.shape[0],
                1,
                grid_h * grid_w,
                device=current_blocks.device,
                dtype=current_blocks.dtype,
            )
        block_var = current_blocks.var(dim=1, unbiased=False).view(current_blocks.shape[0], 1, grid_h, grid_w)
        norm = block_var / block_var.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gate = self.adaptive_soft_strength / (1.0 + norm)
        return gate.view(current_blocks.shape[0], 1, grid_h * grid_w)

    def _zero_preference_gate(
        self,
        *,
        distances: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor | None:
        offset_cost = offsets.abs().sum(dim=-1)
        zero_idx = torch.nonzero(offset_cost == 0, as_tuple=False)
        if zero_idx.numel() == 0:
            return None
        z = int(zero_idx[0, 0].item())
        zero_dist = distances[:, z : z + 1, :]
        best_dist = distances.min(dim=1, keepdim=True).values
        relative_gap = (zero_dist - best_dist).clamp_min(0.0) / best_dist.detach().clamp_min(1e-4)
        margin = float(self.adaptive_zero_margin)
        sharpness = float(self.adaptive_zero_sharpness)
        return torch.sigmoid((margin - relative_gap) * sharpness)

    def _uncertainty_gate(
        self,
        *,
        distances: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.softmax(-self.temperature * distances, dim=1)
        max_prob = probs.max(dim=1, keepdim=True).values
        threshold = float(self.adaptive_zero_max_prob_threshold)
        sharpness = float(self.adaptive_zero_prob_sharpness)
        return torch.sigmoid((threshold - max_prob) * sharpness)

    def _global_motion_gate(
        self,
        *,
        distances: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        best_idx = distances.argmin(dim=1)
        best_offsets = offsets[best_idx].to(distances.dtype)
        mean_best_mv = best_offsets.abs().sum(dim=-1).mean(dim=1)
        threshold = float(self.adaptive_zero_global_mv_threshold)
        sharpness = float(self.adaptive_zero_global_mv_sharpness)
        return torch.sigmoid((threshold - mean_best_mv) * sharpness).view(distances.shape[0], 1, 1)

    def _topk_probs(self, distances: torch.Tensor, topk: int) -> torch.Tensor:
        num_candidates = distances.shape[1]
        if 0 < topk < num_candidates:
            topk_dist, topk_idx = distances.topk(k=topk, dim=1, largest=False)
            topk_probs = torch.softmax(-self.temperature * topk_dist, dim=1)
            return torch.zeros_like(distances).scatter_(1, topk_idx, topk_probs)
        return torch.softmax(-self.temperature * distances, dim=1)

    @staticmethod
    def _gather_candidates(candidates: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather_idx = indices.unsqueeze(1).unsqueeze(2).expand(-1, 1, candidates.shape[2], -1)
        return torch.gather(candidates, 1, gather_idx).squeeze(1)

    def _block_distances(self, current_blocks: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        residual = current_blocks.unsqueeze(1) - candidates
        if self.cost_mode == "l1":
            return residual.abs().mean(dim=2)
        bs = self.block_size
        hadamard = self.hadamard.to(device=residual.device, dtype=residual.dtype)
        blocks = residual.permute(0, 1, 3, 2).reshape(-1, bs, bs)
        transformed = torch.matmul(torch.matmul(hadamard, blocks), hadamard.t())
        satd = transformed.abs().mean(dim=(1, 2))
        return satd.view(residual.shape[0], residual.shape[1], residual.shape[3])

    def _offset_metrics(self, offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        offset_cost = offsets.abs().sum(dim=-1)
        offset_nonzero = (offset_cost > 1e-6).to(offsets.dtype)
        return offset_cost, offset_nonzero

    def _subpel_refine(
        self,
        *,
        current_blocks: torch.Tensor,
        candidates: torch.Tensor,
        weights: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_idx = weights.argmax(dim=1)
        radius = self.search_radius
        num_x = 2 * radius + 1
        base_offsets = self.offsets.to(device=current_blocks.device, dtype=current_blocks.dtype)[base_idx]
        local_deltas = current_blocks.new_tensor(
            [
                [0.0, 0.0],
                [-0.5, 0.0],
                [0.5, 0.0],
                [0.0, -0.5],
                [0.0, 0.5],
                [-0.5, -0.5],
                [-0.5, 0.5],
                [0.5, -0.5],
                [0.5, 0.5],
            ]
        )
        local_blocks = []
        local_offsets = []
        for delta in local_deltas:
            target = (base_offsets + delta.view(1, 1, 2)).clamp(-float(radius), float(radius))
            ty = target[..., 0]
            tx = target[..., 1]
            y0 = torch.floor(ty).long().clamp(-radius, radius)
            x0 = torch.floor(tx).long().clamp(-radius, radius)
            y1 = (y0 + 1).clamp(-radius, radius)
            x1 = (x0 + 1).clamp(-radius, radius)
            fy = (ty - y0.to(ty.dtype)).clamp(0.0, 1.0)
            fx = (tx - x0.to(tx.dtype)).clamp(0.0, 1.0)
            w00 = (1.0 - fy) * (1.0 - fx)
            w01 = (1.0 - fy) * fx
            w10 = fy * (1.0 - fx)
            w11 = fy * fx

            idx00 = ((y0 + radius) * num_x + (x0 + radius)).long()
            idx01 = ((y0 + radius) * num_x + (x1 + radius)).long()
            idx10 = ((y1 + radius) * num_x + (x0 + radius)).long()
            idx11 = ((y1 + radius) * num_x + (x1 + radius)).long()

            b00 = self._gather_candidates(candidates, idx00)
            b01 = self._gather_candidates(candidates, idx01)
            b10 = self._gather_candidates(candidates, idx10)
            b11 = self._gather_candidates(candidates, idx11)
            refined = (
                w00.unsqueeze(1) * b00
                + w01.unsqueeze(1) * b01
                + w10.unsqueeze(1) * b10
                + w11.unsqueeze(1) * b11
            )
            local_blocks.append(refined)
            local_offsets.append(target)

        local_candidates = torch.stack(local_blocks, dim=1)
        local_offsets_tensor = torch.stack(local_offsets, dim=1)
        local_distances = self._block_distances(current_blocks, local_candidates)
        local_offset_cost, local_offset_nonzero = self._offset_metrics(local_offsets_tensor)
        local_distances = local_distances + self.motion_bias * local_offset_cost
        local_distances = local_distances + self.motion_nonzero_bias * local_offset_nonzero
        if self.adaptive_nonzero_bias_strength > 0.0:
            nonzero_gate = self._low_texture_gate(
                current_blocks=current_blocks,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            zero_gate = self._zero_preference_gate(
                distances=local_distances.detach(),
                offsets=local_offsets_tensor.detach(),
            )
            if zero_gate is not None:
                nonzero_gate = nonzero_gate * zero_gate
            local_distances = local_distances + self.adaptive_nonzero_bias_strength * nonzero_gate * local_offset_nonzero
        local_probs = torch.softmax(-self.temperature * local_distances, dim=1)
        if self.hard:
            local_hard_idx = local_probs.argmax(dim=1, keepdim=True)
            local_hard = torch.zeros_like(local_probs).scatter_(1, local_hard_idx, 1.0)
            local_weights = local_hard + local_probs - local_probs.detach()
        else:
            local_weights = local_probs
        predicted_blocks = (local_weights.unsqueeze(2) * local_candidates).sum(dim=1)
        expected_offsets = (local_weights.unsqueeze(-1) * local_offsets_tensor).sum(dim=1)
        best_idx = local_weights.argmax(dim=1)
        best_offsets = local_offsets_tensor.gather(
            1,
            best_idx.unsqueeze(1).unsqueeze(-1).expand(-1, 1, -1, 2),
        ).squeeze(1)
        expected_field = expected_offsets.view(current_blocks.shape[0], grid_h, grid_w, 2)
        best_field = best_offsets.view(current_blocks.shape[0], grid_h, grid_w, 2)
        return predicted_blocks, expected_field, best_field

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
        grid_h = current.shape[-2] // self.block_size
        grid_w = current.shape[-1] // self.block_size
        if causal_only:
            offsets = self.intra_offsets
            offset_cost = self.intra_offset_cost
            offset_nonzero_cost = self.intra_offset_nonzero_cost
        else:
            offsets = self.offsets
            offset_cost = self.offset_cost
            offset_nonzero_cost = self.offset_nonzero_cost
        if causal_only and offsets.numel() == 0:
            raise ValueError(
                f"no valid causal intra offsets for block_size={self.block_size} "
                f"under search_radius={self.search_radius}"
            )
        candidates = self._candidate_blocks(reference, offsets=offsets)
        distances = self._block_distances(current_blocks, candidates)
        distances = distances + self.motion_bias * offset_cost.view(1, -1, 1)
        distances = distances + self.motion_nonzero_bias * offset_nonzero_cost.view(1, -1, 1)
        distances = self._apply_spatial_consistency(
            distances=distances,
            current_blocks=current_blocks,
            grid_h=grid_h,
            grid_w=grid_w,
        )
        if (not causal_only) and self.adaptive_nonzero_bias_strength > 0.0:
            nonzero_gate = self._low_texture_gate(
                current_blocks=current_blocks,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            zero_gate = self._zero_preference_gate(
                distances=distances.detach(),
                offsets=offsets.detach(),
            )
            if zero_gate is not None:
                nonzero_gate = nonzero_gate * zero_gate
            nonzero_gate = nonzero_gate * self._uncertainty_gate(distances=distances.detach())
            nonzero_gate = nonzero_gate * self._global_motion_gate(
                distances=distances.detach(),
                offsets=offsets.detach(),
            )
            distances = distances + (
                self.adaptive_nonzero_bias_strength
                * nonzero_gate
                * offset_nonzero_cost.view(1, -1, 1)
            )
        if causal_only:
            valid = self._causal_mask(offsets=offsets, device=current.device).view(1, -1, 1)
            distances = distances.masked_fill(~valid, 1e4)
        probs = self._topk_probs(distances, topk=self.topk)
        if self.hard:
            hard_idx = probs.argmax(dim=1, keepdim=True)
            hard = torch.zeros_like(probs).scatter_(1, hard_idx, 1.0)
            soft_topk = self.topk if self.topk > 0 else self.adaptive_soft_topk
            soft_probs = self._topk_probs(distances, topk=soft_topk)
            gate = self._low_texture_gate(current_blocks=current_blocks, grid_h=grid_h, grid_w=grid_w)
            hard_st = hard + probs - probs.detach()
            weights = (1.0 - gate) * hard_st + gate * soft_probs
        else:
            weights = probs
        expected_offsets = (weights.unsqueeze(-1) * offsets.to(device=current.device, dtype=current.dtype).view(1, -1, 1, 2)).sum(dim=1)
        best_idx = weights.argmax(dim=1)
        best_offsets = offsets.to(device=current.device, dtype=current.dtype)[best_idx]
        if (not causal_only) and self.inter_subpel_refine:
            predicted_blocks, expected_field, best_field = self._subpel_refine(
                current_blocks=current_blocks,
                candidates=candidates,
                weights=weights,
                grid_h=grid_h,
                grid_w=grid_w,
            )
        else:
            predicted_blocks = (weights.unsqueeze(2) * candidates).sum(dim=1)
            expected_field = expected_offsets.view(current_blocks.shape[0], grid_h, grid_w, 2)
            best_field = best_offsets.view(current_blocks.shape[0], grid_h, grid_w, 2)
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
            expected_field=expected_field,
            best_field=best_field,
        )

    def forward_inter(self, current: torch.Tensor, previous: torch.Tensor) -> MotionPrediction:
        return self._predict(current, previous, causal_only=False)

    def forward_intra(self, current: torch.Tensor) -> MotionPrediction:
        return self._predict(current, current, causal_only=True)
