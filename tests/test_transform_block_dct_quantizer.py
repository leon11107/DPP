from __future__ import annotations

import json
import sys
from pathlib import Path
import torch
from skimage import data

try:
    from dpp.virtual_codec.transform import BlockDCTQuantizer
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dpp.virtual_codec.transform import BlockDCTQuantizer


def _to_luma_tensor() -> torch.Tensor:
    """Load a real image and convert it to [1, 1, H, W] luma in [0, 1]."""
    rgb = torch.from_numpy(data.astronaut()).float() / 255.0
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    y = y.unsqueeze(0).unsqueeze(0)
    h = (y.shape[-2] // 4) * 4
    w = (y.shape[-1] // 4) * 4
    return y[:, :, :h, :w]


def _perfect_reconstruct_without_quant(
    quantizer: BlockDCTQuantizer,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = residual.shape
    flat = residual.reshape(b * c, 1, h, w)
    blocks = quantizer._to_blocks(flat * 255.0)
    coeffs = quantizer.forward_core @ blocks @ quantizer.forward_core.t()
    recon_blocks = quantizer.inverse_core @ coeffs @ quantizer.inverse_core.t()
    recon = quantizer._from_blocks(recon_blocks, h, w) / 255.0
    recon = recon.reshape(b, c, h, w)
    coeff_maps = quantizer._blocks_to_subbands(coeffs, h, w)
    coeff_maps = coeff_maps.reshape(b, c, 16, h // 4, w // 4)
    return recon, coeff_maps


def _reconstruct_with_hard_quant(
    quantizer: BlockDCTQuantizer,
    residual: torch.Tensor,
    qp: int,
) -> torch.Tensor:
    b, c, h, w = residual.shape
    flat = residual.reshape(b * c, 1, h, w)
    qp_t = torch.tensor([qp], dtype=torch.int64, device=residual.device)
    qstep = quantizer.qp_to_qstep(qp_t).view(-1, 1, 1, 1).clamp_min(1e-6)
    blocks = quantizer._to_blocks(flat * 255.0)
    coeffs = quantizer.forward_core @ blocks @ quantizer.forward_core.t()
    quantized = torch.round(coeffs / qstep)
    recon_blocks = quantizer.inverse_core @ (quantized * qstep) @ quantizer.inverse_core.t()
    recon = quantizer._from_blocks(recon_blocks, h, w) / 255.0
    return recon.reshape(b, c, h, w)


def _psnr(ref: torch.Tensor, pred: torch.Tensor) -> float:
    mse = torch.mean((ref - pred) ** 2).item()
    if mse == 0.0:
        return 99.0
    return float(10.0 * torch.log10(torch.tensor(1.0 / mse)).item())


def _block_boundary_error_ratio(error_map: torch.Tensor) -> float:
    mask = torch.zeros_like(error_map)
    mask[:, :, :, 3::4] = 1.0
    mask[:, :, 3::4, :] = 1.0
    boundary = error_map[mask.bool()].mean().item()
    interior = error_map[(1.0 - mask).bool()].mean().item()
    return boundary / (interior + 1e-12)


def run_case_a_perfect_reconstruction() -> dict[str, float | bool]:
    torch.manual_seed(0)
    residual = torch.rand(1, 3, 64, 64) - 0.5
    quantizer = BlockDCTQuantizer(block_size=4)
    recon, _ = _perfect_reconstruct_without_quant(quantizer, residual)
    mae = torch.mean(torch.abs(recon - residual)).item()
    passed = mae < 1e-6
    return {
        "mae": mae,
        "threshold": 1e-6,
        "pass": passed,
    }


def run_case_b_energy_compaction() -> dict[str, float | bool]:
    quantizer = BlockDCTQuantizer(block_size=4)
    real_y = _to_luma_tensor()
    _, coeff_subbands = _perfect_reconstruct_without_quant(quantizer, real_y)
    abs_means = coeff_subbands.abs().mean(dim=(0, 1, 3, 4))
    dc_energy = abs_means[0].item()
    ac_max_energy = abs_means[1:].max().item()
    ratio = dc_energy / (ac_max_energy + 1e-12)
    passed = ratio > 4.0
    return {
        "dc_abs_mean": dc_energy,
        "max_ac_abs_mean": ac_max_energy,
        "dc_over_max_ac": ratio,
        "threshold": 4.0,
        "pass": passed,
    }


def run_case_c_qp_quantization_effect() -> dict[str, float | bool]:
    quantizer = BlockDCTQuantizer(block_size=4)
    real_y = _to_luma_tensor()
    recon_qp18 = _reconstruct_with_hard_quant(quantizer, real_y, qp=18)
    recon_qp42 = _reconstruct_with_hard_quant(quantizer, real_y, qp=42)
    psnr_qp18 = _psnr(real_y, recon_qp18)
    psnr_qp42 = _psnr(real_y, recon_qp42)
    ratio_qp18 = _block_boundary_error_ratio(torch.abs(recon_qp18 - real_y))
    ratio_qp42 = _block_boundary_error_ratio(torch.abs(recon_qp42 - real_y))
    pass_psnr18 = psnr_qp18 > 50.0
    pass_drop = psnr_qp42 < psnr_qp18 - 15.0
    pass_blocking = ratio_qp42 > ratio_qp18 + 0.01
    return {
        "psnr_qp18": psnr_qp18,
        "psnr_qp42": psnr_qp42,
        "block_ratio_qp18": ratio_qp18,
        "block_ratio_qp42": ratio_qp42,
        "pass_psnr18": pass_psnr18,
        "pass_psnr_drop": pass_drop,
        "pass_blocking_increase": pass_blocking,
        "pass": pass_psnr18 and pass_drop and pass_blocking,
    }


def test_transform_perfect_reconstruction_without_quantization() -> None:
    result = run_case_a_perfect_reconstruction()
    assert result["pass"], (
        f"PR failed: MAE={float(result['mae']):.3e} "
        f"(expected < {float(result['threshold']):.1e})"
    )


def test_transform_energy_compaction_dc_is_dominant() -> None:
    result = run_case_b_energy_compaction()
    assert result["pass"], (
        f"Energy compaction failed: DC/MaxAC={float(result['dc_over_max_ac']):.3f}, "
        f"DC={float(result['dc_abs_mean']):.6f}, MaxAC={float(result['max_ac_abs_mean']):.6f}"
    )


def test_transform_qp_controls_distortion_and_blockiness() -> None:
    result = run_case_c_qp_quantization_effect()
    assert result["pass_psnr18"], f"QP18 PSNR too low: {float(result['psnr_qp18']):.3f} dB"
    assert result["pass_psnr_drop"], (
        f"QP42 should be much worse than QP18: "
        f"PSNR18={float(result['psnr_qp18']):.3f}, PSNR42={float(result['psnr_qp42']):.3f}"
    )
    assert result["pass_blocking_increase"], (
        f"Blocking effect did not increase enough: "
        f"ratio18={float(result['block_ratio_qp18']):.4f}, "
        f"ratio42={float(result['block_ratio_qp42']):.4f}"
    )


def main() -> None:
    report = {
        "case_a_perfect_reconstruction": run_case_a_perfect_reconstruction(),
        "case_b_energy_compaction": run_case_b_energy_compaction(),
        "case_c_qp_quantization_effect": run_case_c_qp_quantization_effect(),
    }
    report["all_pass"] = all(bool(v["pass"]) for k, v in report.items() if k.startswith("case_"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
