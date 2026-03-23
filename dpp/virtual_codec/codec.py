from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .entropy import EntropyOutput, FactorizedEntropyModel
from .motion import MotionPrediction, MotionPredictor
from .transform import BlockDCTQuantizer, TransformOutput


@dataclass(slots=True)
class CodecOutput:
    predicted: torch.Tensor
    residual: torch.Tensor
    reconstructed: torch.Tensor
    motion: MotionPrediction
    transform: TransformOutput
    entropy: EntropyOutput


class VirtualCodec(nn.Module):
    def __init__(
        self,
        block_size: int = 8,
        block_sizes: tuple[int, ...] | None = None,
        search_radius: int = 12,
        motion_cost_mode: str = "satd",
        motion_temperature: float = 8.0,
        motion_hard: bool = True,
        motion_topk: int = 0,
        motion_bias: float = 0.0,
        motion_nonzero_bias: float = 0.0,
        motion_adaptive_nonzero_bias_strength: float = 0.3,
        motion_adaptive_zero_margin: float = 0.08,
        motion_adaptive_zero_sharpness: float = 12.0,
        motion_adaptive_zero_max_prob_threshold: float = 0.020,
        motion_adaptive_zero_prob_sharpness: float = 80.0,
        motion_adaptive_zero_global_mv_threshold: float = 6.0,
        motion_adaptive_zero_global_mv_sharpness: float = 0.8,
        motion_inter_subpel_refine: bool = True,
        motion_consistency_strength: float = 0.6,
        motion_consistency_kernel: int = 3,
        motion_adaptive_soft_strength: float = 0.7,
        motion_adaptive_soft_topk: int = 9,
        transform_qscale_qp_min: int = 18,
        transform_qscale_qp_max: int = 42,
        transform_global_deadzone_beta: float = 1.0,
        transform_band_qscale_strength: float = 0.0,
        transform_band_qscale_qp_slope: float = 0.0,
        transform_deadzone_base: float = 0.0,
        transform_deadzone_band_strength: float = 0.75,
        transform_deadzone_qp_slope: float = 0.0,
        transform_qp_reference: int = 18,
    ) -> None:
        super().__init__()
        if block_sizes is None:
            block_sizes = (int(block_size),)
        unique_block_sizes = tuple(sorted({int(v) for v in block_sizes}))
        if len(unique_block_sizes) == 0:
            raise ValueError("at least one block size is required")
        if int(block_size) not in unique_block_sizes:
            raise ValueError("default block_size must be included in block_sizes")
        self.default_block_size = int(block_size)
        self.motion_predictors = nn.ModuleDict(
            {
                str(bs): MotionPredictor(
                    block_size=bs,
                    search_radius=search_radius,
                    cost_mode=motion_cost_mode,
                    temperature=motion_temperature,
                    hard=motion_hard,
                    topk=motion_topk,
                    motion_bias=motion_bias,
                    motion_nonzero_bias=motion_nonzero_bias,
                    adaptive_nonzero_bias_strength=motion_adaptive_nonzero_bias_strength,
                    adaptive_zero_margin=motion_adaptive_zero_margin,
                    adaptive_zero_sharpness=motion_adaptive_zero_sharpness,
                    adaptive_zero_max_prob_threshold=motion_adaptive_zero_max_prob_threshold,
                    adaptive_zero_prob_sharpness=motion_adaptive_zero_prob_sharpness,
                    adaptive_zero_global_mv_threshold=motion_adaptive_zero_global_mv_threshold,
                    adaptive_zero_global_mv_sharpness=motion_adaptive_zero_global_mv_sharpness,
                    inter_subpel_refine=motion_inter_subpel_refine,
                    consistency_strength=motion_consistency_strength,
                    consistency_kernel=motion_consistency_kernel,
                    adaptive_soft_strength=motion_adaptive_soft_strength,
                    adaptive_soft_topk=motion_adaptive_soft_topk,
                )
                for bs in unique_block_sizes
            }
        )
        # Keep `motion` for backward compatibility (logs/tests inspect `codec.motion`).
        self.motion = self.motion_predictors[str(self.default_block_size)]
        self.transform = BlockDCTQuantizer(
            block_size=4,
            qscale_qp_min=transform_qscale_qp_min,
            qscale_qp_max=transform_qscale_qp_max,
            global_deadzone_beta=transform_global_deadzone_beta,
            band_qscale_strength=transform_band_qscale_strength,
            band_qscale_qp_slope=transform_band_qscale_qp_slope,
            deadzone_base=transform_deadzone_base,
            deadzone_band_strength=transform_deadzone_band_strength,
            deadzone_qp_slope=transform_deadzone_qp_slope,
            qp_reference=transform_qp_reference,
        )
        self.entropy = FactorizedEntropyModel(channels=16)

    def _valid_intra_block_sizes(self) -> tuple[int, ...]:
        valid = []
        for key, predictor in self.motion_predictors.items():
            if predictor.intra_offsets.numel() > 0:
                valid.append(int(key))
        return tuple(sorted(valid))

    def _resolve_motion_module(
        self,
        selected_block_size: int,
        mode: str,
    ) -> tuple[int, MotionPredictor]:
        try:
            motion_module = self.motion_predictors[str(selected_block_size)]
        except KeyError as exc:
            allowed = ", ".join(sorted(self.motion_predictors.keys()))
            raise ValueError(
                f"unsupported block_size={selected_block_size}; available: {allowed}"
            ) from exc
        if mode != "intra" or motion_module.intra_offsets.numel() > 0:
            return selected_block_size, motion_module

        valid_intra = self._valid_intra_block_sizes()
        if len(valid_intra) == 0:
            raise ValueError("no valid intra block sizes available for current search settings")

        # Keep the fix conservative: prefer the paper/debug baseline block size 8 when legal.
        fallback_block_size = 8 if 8 in valid_intra else min(
            valid_intra,
            key=lambda bs: (abs(bs - selected_block_size), abs(bs - self.default_block_size), bs),
        )
        return fallback_block_size, self.motion_predictors[str(fallback_block_size)]

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor | None = None,
        qp: torch.Tensor | int = 30,
        mode: str = "inter",
        block_size: int | None = None,
    ) -> CodecOutput:
        selected_block_size = self.default_block_size if block_size is None else int(block_size)
        resolved_block_size, motion_module = self._resolve_motion_module(
            selected_block_size=selected_block_size,
            mode=mode,
        )
        self.motion = motion_module
        if mode == "inter":
            if previous is None:
                raise ValueError("previous frame is required for inter mode")
            motion = motion_module.forward_inter(current, previous)
        elif mode == "intra":
            motion = motion_module.forward_intra(current)
        else:
            raise ValueError(f"unsupported mode: {mode}")
        transform = self.transform(motion.residual, qp=qp)
        entropy = self.entropy(transform.quantized_subbands, qstep=transform.qstep)
        reconstructed = torch.clamp(motion.predicted + transform.reconstructed_residual, 0.0, 1.0)
        return CodecOutput(
            predicted=motion.predicted,
            residual=motion.residual,
            reconstructed=reconstructed,
            motion=motion,
            transform=transform,
            entropy=entropy,
        )
