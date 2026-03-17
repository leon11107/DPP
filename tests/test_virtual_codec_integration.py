from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from dpp.virtual_codec.codec import VirtualCodec
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dpp.virtual_codec.codec import VirtualCodec


def _set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_case_1_gradient_flow() -> dict[str, float | bool]:
    _set_seed(0)
    codec = VirtualCodec()
    current = torch.rand(1, 1, 128, 128, requires_grad=True)
    previous = torch.rand(1, 1, 128, 128)
    out = codec(current, previous=previous, qp=30, mode="inter")
    loss = out.reconstructed.sum() + out.entropy.rate_loss
    loss.backward()
    grad = current.grad
    grad_abs_mean = float(grad.abs().mean().item()) if grad is not None else 0.0
    grad_nonzero = bool(grad is not None and torch.count_nonzero(grad).item() > 0)
    grad_finite = bool(grad is not None and torch.isfinite(grad).all().item())
    passed = grad_nonzero and grad_finite
    return {
        "grad_exists": bool(grad is not None),
        "grad_nonzero": grad_nonzero,
        "grad_finite": grad_finite,
        "grad_abs_mean": grad_abs_mean,
        "pass": passed,
    }


def run_case_2_rd_curve() -> dict[str, object]:
    _set_seed(1)
    codec = VirtualCodec()
    current = torch.rand(1, 1, 128, 128)
    previous = torch.roll(current, shifts=(1, 2), dims=(2, 3))
    qps = [18, 24, 30, 36, 42]
    bpps: list[float] = []
    mses: list[float] = []
    for qp in qps:
        _set_seed(100 + qp)
        out = codec(current, previous=previous, qp=qp, mode="inter")
        bpps.append(float(out.entropy.bpp.mean().item()))
        mses.append(float(F.mse_loss(current, out.reconstructed).item()))
    bpp_monotonic = all(bpps[i] > bpps[i + 1] for i in range(len(bpps) - 1))
    mse_monotonic = all(mses[i] < mses[i + 1] for i in range(len(mses) - 1))
    return {
        "qps": qps,
        "bpps": bpps,
        "mses": mses,
        "bpp_strictly_decreasing": bpp_monotonic,
        "mse_strictly_increasing": mse_monotonic,
        "pass": bpp_monotonic and mse_monotonic,
    }


def run_case_3_inter_vs_intra() -> dict[str, float | bool]:
    _set_seed(2)
    codec = VirtualCodec()
    current = torch.rand(1, 1, 128, 128)
    previous = current.clone()
    out_inter = codec(current, previous=previous, qp=30, mode="inter")
    out_intra = codec(current, qp=30, mode="intra")
    rate_inter = float(out_inter.entropy.rate_loss.item())
    rate_intra = float(out_intra.entropy.rate_loss.item())
    residual_inter = float(out_inter.residual.abs().mean().item())
    residual_intra = float(out_intra.residual.abs().mean().item())
    rate_better = bool(rate_inter < rate_intra)
    residual_better = bool(residual_inter < residual_intra * 0.1)
    return {
        "rate_inter": rate_inter,
        "rate_intra": rate_intra,
        "residual_mae_inter": residual_inter,
        "residual_mae_intra": residual_intra,
        "rate_inter_lower_than_intra": rate_better,
        "residual_inter_much_lower_than_intra": residual_better,
        "pass": rate_better and residual_better,
    }


def run_case_4_shape_and_boundary() -> dict[str, object]:
    _set_seed(3)
    codec = VirtualCodec()
    # VirtualCodec in this repo is luma-only (C=1); batch test still validates unfold/fold integrity.
    current = torch.rand(2, 1, 256, 256)
    previous = torch.rand(2, 1, 256, 256)
    out = codec(current, previous=previous, qp=30, mode="inter")
    shape_ok = tuple(out.reconstructed.shape) == tuple(current.shape)
    range_ok = bool(float(out.reconstructed.min()) >= 0.0 and float(out.reconstructed.max()) <= 1.0)
    rate_scalar = bool(out.entropy.rate_loss.ndim == 0)
    return {
        "input_shape": list(current.shape),
        "reconstructed_shape": list(out.reconstructed.shape),
        "reconstructed_min": float(out.reconstructed.min().item()),
        "reconstructed_max": float(out.reconstructed.max().item()),
        "rate_loss_ndim": int(out.entropy.rate_loss.ndim),
        "shape_ok": shape_ok,
        "range_ok": range_ok,
        "rate_loss_is_scalar": rate_scalar,
        "pass": shape_ok and range_ok and rate_scalar,
    }


def run_case_5_zero_residual_stress() -> dict[str, float | bool]:
    _set_seed(4)
    codec = VirtualCodec()
    current = torch.zeros(1, 1, 128, 128)
    previous = torch.zeros_like(current)
    out = codec(current, previous=previous, qp=30, mode="inter")
    reconstructed = out.reconstructed
    finite_ok = bool(torch.isfinite(reconstructed).all().item() and torch.isfinite(out.entropy.rate_loss).item())
    near_black = bool(float(reconstructed.max().item()) < 0.02)
    return {
        "reconstructed_min": float(reconstructed.min().item()),
        "reconstructed_max": float(reconstructed.max().item()),
        "reconstructed_mean": float(reconstructed.mean().item()),
        "finite_ok": finite_ok,
        "near_black": near_black,
        "pass": finite_ok and near_black,
    }


def test_virtual_codec_case_1_gradient_flow() -> None:
    report = run_case_1_gradient_flow()
    assert bool(report["pass"]), f"Case1 failed: {report}"


def test_virtual_codec_case_2_rd_curve() -> None:
    report = run_case_2_rd_curve()
    assert bool(report["pass"]), f"Case2 failed: {report}"


def test_virtual_codec_case_3_inter_vs_intra() -> None:
    report = run_case_3_inter_vs_intra()
    assert bool(report["pass"]), f"Case3 failed: {report}"


def test_virtual_codec_case_4_shape_and_boundary() -> None:
    report = run_case_4_shape_and_boundary()
    assert bool(report["pass"]), f"Case4 failed: {report}"


def test_virtual_codec_case_5_zero_residual_stress() -> None:
    report = run_case_5_zero_residual_stress()
    assert bool(report["pass"]), f"Case5 failed: {report}"


def main() -> None:
    results = {
        "case_1_gradient_flow": run_case_1_gradient_flow(),
        "case_2_rd_curve": run_case_2_rd_curve(),
        "case_3_inter_vs_intra": run_case_3_inter_vs_intra(),
        "case_4_shape_and_boundary": run_case_4_shape_and_boundary(),
        "case_5_zero_residual_stress": run_case_5_zero_residual_stress(),
    }
    results["all_pass"] = all(bool(v["pass"]) for v in results.values() if isinstance(v, dict))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
