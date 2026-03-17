from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import optim

try:
    from dpp.virtual_codec.entropy import FactorizedEntropyModel
    from dpp.virtual_codec.transform import BlockDCTQuantizer
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dpp.virtual_codec.entropy import FactorizedEntropyModel
    from dpp.virtual_codec.transform import BlockDCTQuantizer


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_entropy_single_batch(
    *,
    steps: int = 500,
    lr: float = 1e-2,
    qp_train: int = 30,
    residual_std: float = 0.1,
    seed: int = 0,
    log_every: int = 50,
    verbose: bool = False,
) -> tuple[FactorizedEntropyModel, BlockDCTQuantizer, torch.Tensor, list[dict[str, float]]]:
    device = _get_device()
    _set_seed(seed)

    quantizer = BlockDCTQuantizer(block_size=4).to(device)
    entropy_model = FactorizedEntropyModel(channels=16).to(device)
    optimizer = optim.Adam(entropy_model.parameters(), lr=lr)

    dummy_residual = torch.randn(1, 1, 256, 256, device=device) * residual_std
    with torch.no_grad():
        fixed_subbands = quantizer(dummy_residual, qp=qp_train).quantized_subbands.detach()

    history: list[dict[str, float]] = []
    if verbose:
        print("=== 開始 Entropy Model 獨立過擬合測試 ===")

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        entropy_out = entropy_model(fixed_subbands)
        loss = entropy_out.rate_loss
        loss.backward()
        optimizer.step()

        loss_v = float(loss.detach().item())
        bpp_v = float(entropy_out.bpp.mean().detach().item())
        history.append({"step": float(step), "loss": loss_v, "bpp": bpp_v})

        if verbose and (step == 1 or step % log_every == 0 or step == steps):
            print(f"Step {step:3d} | Rate Loss: {loss_v:.4f} | BPP: {bpp_v:.4f}")

    if verbose:
        print("=== 測試完成 ===")
    return entropy_model, quantizer, dummy_residual, history


def run_case_entropy_overfit(
    *,
    steps: int = 500,
    lr: float = 1e-2,
    qp_train: int = 30,
    residual_std: float = 0.1,
    seed: int = 0,
    log_every: int = 50,
    verbose: bool = False,
) -> tuple[dict[str, float | bool], FactorizedEntropyModel, BlockDCTQuantizer, torch.Tensor]:
    entropy_model, quantizer, dummy_residual, history = train_entropy_single_batch(
        steps=steps,
        lr=lr,
        qp_train=qp_train,
        residual_std=residual_std,
        seed=seed,
        log_every=log_every,
        verbose=verbose,
    )
    bpp_initial = history[0]["bpp"]
    bpp_final = history[-1]["bpp"]
    loss_initial = history[0]["loss"]
    loss_final = history[-1]["loss"]
    bpp_decay_ratio = bpp_final / (bpp_initial + 1e-12)

    initial_high = bpp_initial > 3.0
    strong_decay = bpp_final < bpp_initial * 0.2
    converged_low = bpp_final < 1.0
    passed = initial_high and strong_decay and converged_low

    report: dict[str, float | bool] = {
        "steps": float(steps),
        "lr": float(lr),
        "qp_train": float(qp_train),
        "bpp_initial": bpp_initial,
        "bpp_final": bpp_final,
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "bpp_decay_ratio": bpp_decay_ratio,
        "initial_high": initial_high,
        "strong_decay": strong_decay,
        "converged_low": converged_low,
        "pass": passed,
    }
    return report, entropy_model, quantizer, dummy_residual


def run_case_qp_vs_rate(
    entropy_model: FactorizedEntropyModel,
    quantizer: BlockDCTQuantizer,
    dummy_residual: torch.Tensor,
    *,
    qps: tuple[int, ...] = (18, 24, 30, 36, 42),
    verbose: bool = False,
) -> dict[str, object]:
    entropy_model.eval()
    bpps: list[float] = []

    if verbose:
        print("\n=== 驗證 QP 與 BPP 的物理關係 ===")
    with torch.no_grad():
        for qp in qps:
            subbands = quantizer(dummy_residual, qp=qp).quantized_subbands
            bpp = float(entropy_model(subbands).bpp.mean().item())
            bpps.append(bpp)
            if verbose:
                print(f"QP = {qp} | BPP = {bpp:.6f}")

    monotonic_decreasing = all(bpps[i] > bpps[i + 1] for i in range(len(bpps) - 1))
    return {
        "qps": list(qps),
        "bpps": bpps,
        "monotonic_decreasing": monotonic_decreasing,
        "pass": monotonic_decreasing,
    }


def run_case_a_cdf_monotonicity(
    entropy_model: FactorizedEntropyModel,
    *,
    value_min: float = -20.0,
    value_max: float = 20.0,
    num_points: int = 401,
) -> dict[str, object]:
    entropy_model.eval()
    device = next(entropy_model.parameters()).device
    channels = entropy_model.channels
    values = torch.linspace(value_min, value_max, num_points, device=device).view(-1, 1, 1)
    values = values.repeat(1, channels, 1)
    with torch.no_grad():
        cdf = torch.sigmoid(entropy_model._logits_cumulative(values)).squeeze(-1)  # [N, C]
    diffs = cdf[1:] - cdf[:-1]
    min_diff = float(diffs.min().item())
    max_drop = float((-diffs.clamp_max(0.0)).max().item())
    start_mean = float(cdf[0].mean().item())
    end_mean = float(cdf[-1].mean().item())
    monotonic = bool(min_diff >= -1e-7)
    s_shape = bool(start_mean < 0.05 and end_mean > 0.95)
    sample_idx = [0, 100, 200, 300, 400]
    sample_curve_ch0 = [float(cdf[i, 0].item()) for i in sample_idx]
    return {
        "value_range": [value_min, value_max],
        "num_points": num_points,
        "min_diff": min_diff,
        "max_drop": max_drop,
        "start_mean": start_mean,
        "end_mean": end_mean,
        "sample_curve_channel0": sample_curve_ch0,
        "monotonic_non_decreasing": monotonic,
        "s_shape_range_ok": s_shape,
        "pass": monotonic and s_shape,
    }


def run_case_c_highfreq_zero_probability(
    entropy_model: FactorizedEntropyModel,
    quantizer: BlockDCTQuantizer,
    dummy_residual: torch.Tensor,
    *,
    high_qp: int = 42,
    target_channel: int = 15,
) -> dict[str, object]:
    entropy_model.eval()
    with torch.no_grad():
        qp_t = torch.tensor([high_qp], dtype=torch.int64, device=dummy_residual.device)
        qstep = quantizer.qp_to_qstep(qp_t).view(-1, 1, 1, 1).clamp_min(1e-6)
        blocks = quantizer._to_blocks(dummy_residual * 255.0)
        coeffs = quantizer.forward_core @ blocks @ quantizer.forward_core.t()
        quantized = torch.round(coeffs / qstep)
        subbands = quantizer._blocks_to_subbands(
            quantized, dummy_residual.shape[-2], dummy_residual.shape[-1]
        )
        zero_ratio_ch = float((subbands[:, target_channel : target_channel + 1] == 0).float().mean().item())
        probe = torch.zeros(1, entropy_model.channels, 1, device=subbands.device, dtype=subbands.dtype)
        likelihood_zero = entropy_model._likelihood(probe)
        p0 = float(likelihood_zero[0, target_channel, 0].item())
    passed = bool(p0 >= 0.99)
    return {
        "high_qp": high_qp,
        "target_channel": target_channel,
        "uses_hard_quantization": True,
        "zero_ratio_channel": zero_ratio_ch,
        "p0_channel": p0,
        "threshold": 0.99,
        "pass": passed,
    }


def test_entropy_single_batch_overfit_converges() -> None:
    report, _, _, _ = run_case_entropy_overfit(steps=300, verbose=False)
    assert bool(report["initial_high"]), f"Expected high initial BPP, got {report['bpp_initial']}"
    assert bool(report["strong_decay"]), (
        f"Expected strong BPP decay, got initial={report['bpp_initial']}, final={report['bpp_final']}"
    )
    assert bool(report["converged_low"]), f"Expected low final BPP, got {report['bpp_final']}"


def test_entropy_qp_bpp_monotonic_after_overfit() -> None:
    _, entropy_model, quantizer, dummy_residual = run_case_entropy_overfit(steps=300, verbose=False)
    qp_report = run_case_qp_vs_rate(entropy_model, quantizer, dummy_residual, verbose=False)
    assert bool(qp_report["pass"]), f"QP-BPP monotonic failed: {qp_report}"


def test_entropy_cdf_monotonic_after_overfit() -> None:
    _, entropy_model, _, _ = run_case_entropy_overfit(steps=300, verbose=False)
    cdf_report = run_case_a_cdf_monotonicity(entropy_model)
    assert bool(cdf_report["pass"]), f"CDF monotonicity failed: {cdf_report}"


def test_entropy_highfreq_zero_probability_after_overfit() -> None:
    _, entropy_model, quantizer, dummy_residual = run_case_entropy_overfit(steps=300, verbose=False)
    p0_report = run_case_c_highfreq_zero_probability(entropy_model, quantizer, dummy_residual)
    assert bool(p0_report["pass"]), f"High-frequency P(0) failed: {p0_report}"


def main() -> None:
    overfit_report, entropy_model, quantizer, dummy_residual = run_case_entropy_overfit(
        steps=500,
        lr=1e-2,
        qp_train=30,
        residual_std=0.1,
        seed=0,
        log_every=50,
        verbose=True,
    )
    qp_report = run_case_qp_vs_rate(
        entropy_model=entropy_model,
        quantizer=quantizer,
        dummy_residual=dummy_residual,
        qps=(18, 24, 30, 36, 42),
        verbose=True,
    )
    cdf_report = run_case_a_cdf_monotonicity(entropy_model)
    p0_report = run_case_c_highfreq_zero_probability(entropy_model, quantizer, dummy_residual)
    summary = {
        "case_a_cdf_monotonicity": cdf_report,
        "case_overfit": overfit_report,
        "case_b_qp_vs_rate": qp_report,
        "case_c_highfreq_p0": p0_report,
        "all_pass": bool(cdf_report["pass"])
        and bool(overfit_report["pass"])
        and bool(qp_report["pass"])
        and bool(p0_report["pass"]),
    }
    print("\n=== Entropy Module Test Report ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
