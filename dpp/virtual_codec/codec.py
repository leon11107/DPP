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
        motion_temperature: float = 8.0,
        motion_hard: bool = True,
        motion_topk: int = 0,
        motion_bias: float = 0.0,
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
                    temperature=motion_temperature,
                    hard=motion_hard,
                    topk=motion_topk,
                    motion_bias=motion_bias,
                )
                for bs in unique_block_sizes
            }
        )
        # Keep `motion` for backward compatibility (logs/tests inspect `codec.motion`).
        self.motion = self.motion_predictors[str(self.default_block_size)]
        self.transform = BlockDCTQuantizer(block_size=4)
        self.entropy = FactorizedEntropyModel(channels=16)

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor | None = None,
        qp: torch.Tensor | int = 30,
        mode: str = "inter",
        block_size: int | None = None,
    ) -> CodecOutput:
        selected_block_size = self.default_block_size if block_size is None else int(block_size)
        try:
            motion_module = self.motion_predictors[str(selected_block_size)]
        except KeyError as exc:
            allowed = ", ".join(sorted(self.motion_predictors.keys()))
            raise ValueError(
                f"unsupported block_size={selected_block_size}; available: {allowed}"
            ) from exc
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
        entropy = self.entropy(transform.quantized_subbands)
        reconstructed = torch.clamp(motion.predicted + transform.reconstructed_residual, 0.0, 1.0)
        return CodecOutput(
            predicted=motion.predicted,
            residual=motion.residual,
            reconstructed=reconstructed,
            motion=motion,
            transform=transform,
            entropy=entropy,
        )
