from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from vmaf_torch import VMAF
except Exception:
    VMAF = None


_VMAF_MODELS: dict[str, VMAF] = {}


def _gaussian_kernel(
    window_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    gauss = torch.exp(-(coords**2) / (2 * sigma**2))
    gauss = gauss / gauss.sum()
    return gauss[:, None] @ gauss[None, :]


def _filter(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    kernel = kernel.view(1, 1, *kernel.shape)
    return F.conv2d(x, kernel, padding=kernel.shape[-1] // 2)


def ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    kernel = _gaussian_kernel(window_size, sigma, x.device, x.dtype)
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = _filter(x, kernel)
    mu_y = _filter(y, kernel)
    sigma_x = (_filter(x * x, kernel) - mu_x.square()).clamp_min(0.0)
    sigma_y = (_filter(y * y, kernel) - mu_y.square()).clamp_min(0.0)
    sigma_xy = _filter(x * y, kernel) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    return (num / den.clamp_min(1e-6)).clamp(0.0, 1.0).mean(dim=(1, 2, 3))


def ms_ssim(x: torch.Tensor, y: torch.Tensor, levels: int = 5) -> torch.Tensor:
    # Standard MS-SSIM weights from Wang et al.
    weights = torch.tensor((0.0448, 0.2856, 0.3001, 0.2363, 0.1333), device=x.device, dtype=x.dtype)
    scores = []
    cur_x, cur_y = x, y
    for _ in range(levels):
        scores.append(ssim(cur_x, cur_y))
        cur_x = F.avg_pool2d(cur_x, kernel_size=2, stride=2, ceil_mode=True)
        cur_y = F.avg_pool2d(cur_y, kernel_size=2, stride=2, ceil_mode=True)
    stacked = torch.stack(scores, dim=1)
    return torch.prod(stacked.clamp_min(1e-6) ** weights[: stacked.shape[1]], dim=1)


def _vmaf_model_for_device(device: torch.device) -> VMAF:
    if VMAF is None:
        raise RuntimeError("vmaf_torch is required for VMAF fidelity. Install with: pip install vmaf-torch")
    key = str(device)
    model = _VMAF_MODELS.get(key)
    if model is None:
        model = VMAF(temporal_pooling=False).to(device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _VMAF_MODELS[key] = model
    return model


def vmaf_score(target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    model = _vmaf_model_for_device(target.device)
    # vmaf_torch expects Y input in [0, 255].
    target_255 = target.clamp(0.0, 1.0) * 255.0
    recon_255 = recon.clamp(0.0, 1.0) * 255.0
    return model(target_255, recon_255).squeeze(-1)


def fidelity_loss(
    target: torch.Tensor,
    recon: torch.Tensor,
    alpha: float = 0.2,
    beta: float = 0.8,
    metric: str = "ms_ssim",
) -> torch.Tensor:
    l1 = F.l1_loss(recon, target)
    if metric == "ms_ssim":
        metric_loss = 1.0 - ms_ssim(recon, target).mean()
    elif metric == "ssim":
        metric_loss = 1.0 - ssim(recon, target).mean()
    elif metric == "mse":
        metric_loss = F.mse_loss(recon, target)
    elif metric == "vmaf":
        vmaf = torch.clamp(vmaf_score(target, recon).mean(), 0.0, 100.0)
        metric_loss = 1.0 - (vmaf / 100.0)
    elif metric == "l1":
        metric_loss = l1
    else:
        raise ValueError(f"unsupported fidelity metric: {metric}")
    return alpha * l1 + beta * metric_loss


def perceptual_loss(
    perceptual_mos: torch.Tensor,
    *,
    reference_mos: torch.Tensor | None = None,
    mode: str = "absolute_mos",
    margin: float = 0.0,
) -> torch.Tensor:
    if mode == "absolute_mos":
        # Legacy behavior: maximize absolute MOS of the reconstructed frame.
        return (5.0 - perceptual_mos).clamp_min(0.0).mean()
    if reference_mos is None:
        raise ValueError(f"perceptual mode '{mode}' requires reference_mos")
    if mode == "relative_mos":
        return (reference_mos.detach() - perceptual_mos).mean()
    if mode == "relative_mos_hinge":
        return torch.relu(reference_mos.detach() + float(margin) - perceptual_mos).mean()
    raise ValueError(f"unsupported perceptual mode: {mode}")
