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
        search_radius: int = 12,
        motion_temperature: float = 8.0,
        motion_hard: bool = True,
        motion_topk: int = 0,
        motion_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.motion = MotionPredictor(
            block_size=block_size,
            search_radius=search_radius,
            temperature=motion_temperature,
            hard=motion_hard,
            topk=motion_topk,
            motion_bias=motion_bias,
        )
        self.transform = BlockDCTQuantizer(block_size=4)
        self.entropy = FactorizedEntropyModel(channels=16)

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor | None = None,
        qp: torch.Tensor | int = 30,
        mode: str = "inter",
    ) -> CodecOutput:
        if mode == "inter":
            if previous is None:
                raise ValueError("previous frame is required for inter mode")
            motion = self.motion.forward_inter(current, previous)
        elif mode == "intra":
            motion = self.motion.forward_intra(current)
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
