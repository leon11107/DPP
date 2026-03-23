from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dpp.data.raw_yuv import RawYUVCropPairDataset
from dpp.losses import fidelity_loss
from dpp.models.preprocessor import DPPPreprocessor
from dpp.virtual_codec.codec import VirtualCodec
from scripts.train_dpp import (
    compute_rate_objective,
    quantize_luma_for_deployment,
    quantized_identity_delta,
)


def _tensor_norm(value: torch.Tensor | None) -> float:
    if value is None:
        return 0.0
    if value.numel() == 0:
        return 0.0
    return float(value.detach().norm().cpu().item())


def _global_norm(grads: list[torch.Tensor | None]) -> float:
    total_sq = 0.0
    for grad in grads:
        if grad is None:
            continue
        norm = float(grad.detach().norm().cpu().item())
        total_sq += norm * norm
    return math.sqrt(total_sq)


def _grad_stats(
    term: torch.Tensor,
    *,
    pre_y: torch.Tensor,
    params: list[torch.nn.Parameter],
    param_names: list[str],
) -> dict[str, object]:
    grads = torch.autograd.grad(
        term,
        [pre_y, *params],
        retain_graph=True,
        allow_unused=True,
    )
    pre_y_grad = grads[0]
    param_grads = list(grads[1:])
    zero_param_count = sum(1 for g in param_grads if g is None or float(g.detach().abs().max().cpu().item()) == 0.0)
    per_param = {
        name: _tensor_norm(grad)
        for name, grad in zip(param_names, param_grads)
    }
    return {
        "loss": float(term.detach().cpu().item()),
        "pre_y_grad_norm": _tensor_norm(pre_y_grad),
        "param_grad_global_norm": _global_norm(param_grads),
        "zero_param_count": zero_param_count,
        "param_count": len(param_grads),
        "per_param_grad_norm": per_param,
    }


def _mean_stats(stats_list: list[dict[str, object]]) -> dict[str, object]:
    if not stats_list:
        return {}
    keys = [k for k in stats_list[0].keys() if k != "per_param_grad_norm"]
    result: dict[str, object] = {}
    for key in keys:
        result[key] = float(sum(float(s[key]) for s in stats_list) / len(stats_list))
    per_param_keys = list(stats_list[0]["per_param_grad_norm"].keys())
    result["per_param_grad_norm"] = {
        key: float(
            sum(float(s["per_param_grad_norm"][key]) for s in stats_list) / len(stats_list)
        )
        for key in per_param_keys
    }
    return result


def load_preprocessor_and_codec(
    checkpoint: Path | None,
    device: torch.device,
) -> tuple[DPPPreprocessor, VirtualCodec]:
    preprocessor = DPPPreprocessor(residual_mode=True, residual_strength=1.0).to(device)
    codec = VirtualCodec(block_size=8, block_sizes=(8,)).to(device)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")
        if "preprocessor" in state:
            preprocessor.load_state_dict(state["preprocessor"], strict=True)
        if "entropy" in state:
            codec.entropy.load_state_dict(state["entropy"], strict=False)
    codec.eval()
    codec.entropy.requires_grad_(False)
    return preprocessor, codec


def run_probe(
    *,
    manifest: Path,
    checkpoint: Path | None,
    num_batches: int,
    batch_size: int,
    crop_size: int,
    seed: int,
    fidelity_metric: str,
    fidelity_alpha: float,
    fidelity_beta: float,
    lambda_rate: float,
    quantized_identity_margin_u8: float,
    deploy_quant_aware: bool,
    yuv_limited_range: bool,
    device: torch.device,
) -> dict[str, object]:
    random.seed(seed)
    torch.manual_seed(seed)
    dataset = RawYUVCropPairDataset(
        manifest,
        crop_sizes=(crop_size,),
        yuv_limited_range=yuv_limited_range,
        emit_rgb=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    preprocessor, codec = load_preprocessor_and_codec(checkpoint, device)
    preprocessor.eval()

    param_names = [name for name, _ in preprocessor.named_parameters()]
    params = [param for _, param in preprocessor.named_parameters()]
    qid_margin = float(quantized_identity_margin_u8) / 255.0

    fidelity_stats: list[dict[str, object]] = []
    rate_stats: list[dict[str, object]] = []
    qid_stats: list[dict[str, object]] = []
    total_stats: list[dict[str, object]] = []
    batch_metrics: list[dict[str, float]] = []

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= num_batches:
            break
        cur_y = batch["cur_y"].to(device)
        prev_y = batch["prev_y"].to(device)

        pre_y = preprocessor(cur_y)
        pre_prev_y = preprocessor(prev_y)
        if deploy_quant_aware:
            pre_y = quantize_luma_for_deployment(
                pre_y,
                yuv_limited_range=yuv_limited_range,
                ste=True,
            )
            pre_prev_y = quantize_luma_for_deployment(
                pre_prev_y,
                yuv_limited_range=yuv_limited_range,
                ste=True,
            )
        pre_y.retain_grad()

        codec_out = codec(pre_y, previous=pre_prev_y, qp=26, mode="inter", block_size=8)
        loss_f = fidelity_loss(
            cur_y,
            codec_out.reconstructed,
            alpha=fidelity_alpha,
            beta=fidelity_beta,
            metric=fidelity_metric,
        )
        loss_r, _, _ = compute_rate_objective(codec_out, None, rate_mode="entropy")
        quant_pre_delta_abs = quantized_identity_delta(
            pre_y,
            cur_y,
            yuv_limited_range=yuv_limited_range,
            pre_already_quantized=deploy_quant_aware,
        )
        loss_qid = torch.relu(
            torch.full((), qid_margin, device=device) - quant_pre_delta_abs
        )
        total = loss_f + float(lambda_rate) * loss_r + loss_qid

        fidelity_stats.append(_grad_stats(loss_f, pre_y=pre_y, params=params, param_names=param_names))
        rate_stats.append(_grad_stats(loss_r, pre_y=pre_y, params=params, param_names=param_names))
        qid_stats.append(_grad_stats(loss_qid, pre_y=pre_y, params=params, param_names=param_names))
        total_stats.append(_grad_stats(total, pre_y=pre_y, params=params, param_names=param_names))

        batch_metrics.append(
            {
                "pre_y_abs_diff_u8_mean": float(((pre_y - cur_y).abs().mean() * 255.0).detach().cpu().item()),
                "quant_pre_y_abs_diff_u8_mean": float((quant_pre_delta_abs * 255.0).detach().cpu().item()),
                "recon_abs_diff_u8_mean": float(((codec_out.reconstructed - cur_y).abs().mean() * 255.0).detach().cpu().item()),
            }
        )

    return {
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "num_batches": len(batch_metrics),
        "fidelity": _mean_stats(fidelity_stats),
        "rate": _mean_stats(rate_stats),
        "qid": _mean_stats(qid_stats),
        "total": _mean_stats(total_stats),
        "batch_metrics": batch_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fidelity-metric", choices=("ms_ssim", "ssim", "mse", "vmaf", "l1"), default="ms_ssim")
    parser.add_argument("--fidelity-alpha", type=float, default=0.2)
    parser.add_argument("--fidelity-beta", type=float, default=0.8)
    parser.add_argument("--lambda-rate", type=float, default=0.0005)
    parser.add_argument("--quantized-identity-margin-u8", type=float, default=0.25)
    parser.add_argument("--deploy-quant-aware", action="store_true")
    parser.add_argument("--yuv-limited-range", action="store_true")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = run_probe(
        manifest=args.manifest,
        checkpoint=args.checkpoint,
        num_batches=int(args.num_batches),
        batch_size=int(args.batch_size),
        crop_size=int(args.crop_size),
        seed=int(args.seed),
        fidelity_metric=str(args.fidelity_metric),
        fidelity_alpha=float(args.fidelity_alpha),
        fidelity_beta=float(args.fidelity_beta),
        lambda_rate=float(args.lambda_rate),
        quantized_identity_margin_u8=float(args.quantized_identity_margin_u8),
        deploy_quant_aware=bool(args.deploy_quant_aware),
        yuv_limited_range=bool(args.yuv_limited_range),
        device=device,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.work_dir / "gradient_probe.summary.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(out_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
