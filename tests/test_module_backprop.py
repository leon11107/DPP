from __future__ import annotations

import torch

from dpp.losses import fidelity_loss
from dpp.models.perceptual import KonIQPerceptualModel
from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.motion import MotionPredictor


def test_motion_predictor_recovers_simple_shift() -> None:
    model = MotionPredictor(block_size=8, search_radius=4, temperature=50.0)
    ref = torch.zeros(1, 1, 32, 32)
    ref[:, :, 8:16, 8:16] = 1.0
    cur = torch.zeros_like(ref)
    cur[:, :, 10:18, 11:19] = 1.0
    out = model.forward_inter(cur, ref)
    assert out.residual.abs().mean().item() < 0.2


def test_virtual_codec_backprop() -> None:
    codec = VirtualCodec()
    cur = torch.rand(1, 1, 64, 64, requires_grad=True)
    prev = torch.rand(1, 1, 64, 64)
    out = codec(cur, previous=prev, qp=22, mode="inter")
    loss = fidelity_loss(cur, out.reconstructed) + 0.01 * out.entropy.rate_loss
    loss.backward()
    assert cur.grad is not None
    assert torch.isfinite(cur.grad).all()


def test_vmaf_fidelity_backprop() -> None:
    target = torch.rand(1, 1, 64, 64)
    recon = torch.rand(1, 1, 64, 64, requires_grad=True)
    loss = fidelity_loss(target, recon, metric="vmaf")
    loss.backward()
    assert recon.grad is not None
    assert torch.isfinite(recon.grad).all()


def test_perceptual_head_outputs_distribution() -> None:
    model = KonIQPerceptualModel(pretrained=False)
    x = torch.rand(2, 3, 224, 224, requires_grad=True)
    out = model(x)
    assert torch.allclose(out.probs.sum(dim=1), torch.ones(2), atol=1e-5)
    out.mos.mean().backward()
    assert x.grad is not None
