from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from dpp.data.raw_yuv import RawYUVCropPairDataset
from dpp.data.vimeo import VimeoTripletDataset
from dpp.losses import fidelity_loss, perceptual_loss
from dpp.models.perceptual import KonIQPerceptualModel
from dpp.models.preprocessor import DPPPreprocessor
from dpp.utils.color import replace_luma
from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.rate_surrogate import (
    StructuredRateSurrogate,
    extract_structured_rate_features,
    load_named_or_json_surrogate,
    surrogate_bpp_from_features,
)


def _as_float(value: torch.Tensor | float) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


def quantize_luma_for_deployment(
    y: torch.Tensor,
    *,
    yuv_limited_range: bool,
    ste: bool = True,
) -> torch.Tensor:
    y = y.clamp(0.0, 1.0)
    if yuv_limited_range:
        y_encoded = ((y * 219.0 + 16.0) / 255.0).clamp(16.0 / 255.0, 235.0 / 255.0)
    else:
        y_encoded = y
    y_quant = torch.round(y_encoded * 255.0) / 255.0
    if yuv_limited_range:
        y_decoded = ((y_quant * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0)
    else:
        y_decoded = y_quant.clamp(0.0, 1.0)
    if ste:
        return y + (y_decoded - y).detach()
    return y_decoded


def quantized_identity_delta(
    pre_y: torch.Tensor,
    cur_y: torch.Tensor,
    *,
    yuv_limited_range: bool,
    pre_already_quantized: bool,
) -> torch.Tensor:
    if pre_already_quantized:
        quant_pre_y = pre_y
    else:
        quant_pre_y = quantize_luma_for_deployment(
            pre_y,
            yuv_limited_range=yuv_limited_range,
            ste=True,
        )
    quant_cur_y = quantize_luma_for_deployment(
        cur_y,
        yuv_limited_range=yuv_limited_range,
        ste=False,
    )
    return (quant_pre_y - quant_cur_y).abs().mean()


def quantized_identity_term(
    pre_y: torch.Tensor,
    cur_y: torch.Tensor,
    *,
    yuv_limited_range: bool,
    pre_already_quantized: bool,
    weight: float,
    margin_u8: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if float(weight) <= 0.0:
        zero = torch.zeros((), device=device)
        return zero, zero
    quant_pre_delta_abs = quantized_identity_delta(
        pre_y,
        cur_y,
        yuv_limited_range=yuv_limited_range,
        pre_already_quantized=pre_already_quantized,
    )
    quantized_identity_margin = float(margin_u8) / 255.0
    loss_qid = torch.relu(
        torch.full((), quantized_identity_margin, device=device) - quant_pre_delta_abs
    )
    return quant_pre_delta_abs, loss_qid


def _upsample_block_map(
    block_map: torch.Tensor,
    *,
    block_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    return (
        block_map.repeat_interleave(block_size, dim=-2)
        .repeat_interleave(block_size, dim=-1)[..., :height, :width]
    )


def _motion_boundary_map(expected_field: torch.Tensor, *, block_size: int, height: int, width: int) -> torch.Tensor:
    field = expected_field  # [B, gh, gw, 2], (dy, dx)
    batch_size, gh, gw, _ = field.shape
    device = field.device
    dtype = field.dtype
    rough = torch.zeros((batch_size, gh, gw), device=device, dtype=dtype)
    count = torch.zeros((batch_size, gh, gw), device=device, dtype=dtype)
    if gh > 1:
        dv = (field[:, 1:, :, :] - field[:, :-1, :, :]).abs().sum(dim=-1)
        rough[:, :-1, :] += dv
        rough[:, 1:, :] += dv
        count[:, :-1, :] += 1.0
        count[:, 1:, :] += 1.0
    if gw > 1:
        dh = (field[:, :, 1:, :] - field[:, :, :-1, :]).abs().sum(dim=-1)
        rough[:, :, :-1] += dh
        rough[:, :, 1:] += dh
        count[:, :, :-1] += 1.0
        count[:, :, 1:] += 1.0
    rough = rough / count.clamp_min(1.0)
    return _upsample_block_map(
        rough.unsqueeze(1),
        block_size=block_size,
        height=height,
        width=width,
    )


def _normalize_hotspot_component(component: torch.Tensor) -> torch.Tensor:
    flat = component.flatten(start_dim=1)
    mean = flat.mean(dim=1, keepdim=True).view(-1, 1, 1, 1)
    return component / mean.clamp_min(1e-6)


def build_hotspot_map(
    codec_out,
    *,
    residual_weight: float,
    qhf_weight: float,
    motion_weight: float,
) -> torch.Tensor:
    residual_map = codec_out.motion.residual.detach().abs()
    _, _, height, width = residual_map.shape
    hotspot = torch.zeros_like(residual_map)
    total_weight = 0.0

    if residual_weight > 0.0:
        hotspot = hotspot + float(residual_weight) * _normalize_hotspot_component(residual_map)
        total_weight += float(residual_weight)

    if qhf_weight > 0.0:
        qhf_block = codec_out.transform.quantized_subbands.detach()[:, 1:, :, :].abs().mean(dim=1, keepdim=True)
        qhf_map = _upsample_block_map(
            qhf_block,
            block_size=4,
            height=height,
            width=width,
        )
        hotspot = hotspot + float(qhf_weight) * _normalize_hotspot_component(qhf_map)
        total_weight += float(qhf_weight)

    if motion_weight > 0.0 and codec_out.motion.expected_field is not None:
        _, _, height, width = residual_map.shape
        grid_h = int(codec_out.motion.expected_field.shape[1])
        inferred_block_size = max(1, height // max(grid_h, 1))
        motion_map = _motion_boundary_map(
            codec_out.motion.expected_field.detach(),
            block_size=inferred_block_size,
            height=height,
            width=width,
        )
        hotspot = hotspot + float(motion_weight) * _normalize_hotspot_component(motion_map)
        total_weight += float(motion_weight)

    if total_weight <= 0.0:
        return torch.ones_like(residual_map)
    return hotspot / total_weight


def hotspot_targeting_term(
    pre_y: torch.Tensor,
    cur_y: torch.Tensor,
    hotspot_map: torch.Tensor,
    *,
    weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = pre_y.device
    if float(weight) <= 0.0:
        zero = torch.zeros((), device=device)
        return zero, zero
    change_map = (pre_y - cur_y).abs()
    global_change = change_map.flatten(start_dim=1).mean(dim=1)
    weighted_change = (change_map * hotspot_map).flatten(start_dim=1).mean(dim=1)
    focus = weighted_change / global_change.clamp_min(1e-6)
    loss = -focus.mean()
    return focus.mean(), loss


def _serialize_args(args: argparse.Namespace) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def load_perceptual(checkpoint: Path | None, device: torch.device) -> KonIQPerceptualModel:
    model_args: dict[str, object] = {}
    state: dict[str, object] | None = None
    weights: dict[str, torch.Tensor] | None = None
    if checkpoint is not None and checkpoint.exists():
        loaded = torch.load(checkpoint, map_location="cpu")
        if isinstance(loaded, dict):
            state = loaded
            model_args = loaded.get("model_args", {}) if isinstance(loaded.get("model_args", {}), dict) else {}
            if "model" in loaded and isinstance(loaded["model"], dict):
                weights = loaded["model"]  # type: ignore[assignment]
            else:
                weights = loaded  # type: ignore[assignment]
    model = KonIQPerceptualModel(
        pretrained=True,
        layer_fusion=bool(model_args.get("layer_fusion", False)),
        tap_indices=(
            None
            if model_args.get("tap_indices", None) is None
            else tuple(int(v) for v in model_args["tap_indices"])  # type: ignore[index]
        ),
    )
    if weights is not None:
        model.load_state_dict(weights, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model.to(device)


def load_init_checkpoint(
    checkpoint: Path | None,
    preprocessor: DPPPreprocessor,
    codec: VirtualCodec,
) -> None:
    if checkpoint is None:
        return
    if not checkpoint.exists():
        raise FileNotFoundError(f"找不到檔案: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu")
    if "preprocessor" in state:
        preprocessor.load_state_dict(state["preprocessor"], strict=True)
    if "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)


def build_checkpoint_payload(
    *,
    codec: VirtualCodec,
    preprocessor: DPPPreprocessor,
    residual_mode: bool,
    residual_strength: float,
    preprocessor_final_init_std: float,
    intra_period: int,
) -> dict[str, object]:
    return {
        "entropy": codec.entropy.state_dict(),
        "residual_mode": residual_mode,
        "residual_strength": residual_strength,
        "preprocessor_final_init_std": preprocessor_final_init_std,
        "intra_period": intra_period,
        "preprocessor": preprocessor.state_dict(),
    }


def save_step_checkpoint(
    *,
    output_base: Path,
    step: int,
    codec: VirtualCodec,
    preprocessor: DPPPreprocessor,
    residual_mode: bool,
    residual_strength: float,
    preprocessor_final_init_std: float,
    intra_period: int,
) -> Path:
    ckpt_path = output_base.parent / f"{output_base.stem}_step{step:06d}.pt"
    payload = build_checkpoint_payload(
        codec=codec,
        preprocessor=preprocessor,
        residual_mode=residual_mode,
        residual_strength=residual_strength,
        preprocessor_final_init_std=preprocessor_final_init_std,
        intra_period=intra_period,
    )
    torch.save(payload, ckpt_path)
    return ckpt_path


def resolve_lambda_rate(args: argparse.Namespace) -> float:
    if args.lambda_rate is not None:
        return float(args.lambda_rate)
    return float(random.uniform(args.lambda_min, args.lambda_max))


def resolve_structured_rate_surrogate(args: argparse.Namespace) -> StructuredRateSurrogate | None:
    if args.rate_surrogate in {"entropy", "entropy_factorized"}:
        if args.rate_surrogate_json is not None:
            raise ValueError("--rate-surrogate-json is only valid for structured surrogates")
        return None
    return load_named_or_json_surrogate(args.rate_surrogate, args.rate_surrogate_json)


def compute_rate_objective(
    codec_out,
    structured_rate_surrogate: StructuredRateSurrogate | None,
    anchor_codec_out=None,
    *,
    rate_mode: str = "entropy",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
    if structured_rate_surrogate is None:
        factorized_feature_dict = {
            "objective_bpp": codec_out.entropy.factorized_bpp.detach(),
            "surrogate_bpp": codec_out.entropy.factorized_bpp.detach(),
            "factorized_bpp": codec_out.entropy.factorized_bpp.detach(),
            "hybrid_bpp": codec_out.entropy.hybrid_bpp.detach(),
            "occ_ratio": codec_out.entropy.occ_ratio.detach(),
            "tail_ratio": codec_out.entropy.tail_ratio.detach(),
            "hf_tail_ratio": codec_out.entropy.hf_tail_ratio.detach(),
            "hybrid_entropy_term": codec_out.entropy.hybrid_entropy_term.detach(),
            "hybrid_occ_term": codec_out.entropy.hybrid_occ_term.detach(),
            "hybrid_tail_term": codec_out.entropy.hybrid_tail_term.detach(),
        }
        if rate_mode == "entropy_factorized":
            return codec_out.entropy.factorized_rate_loss, codec_out.entropy.factorized_bpp, factorized_feature_dict
        if rate_mode == "entropy":
            hybrid_feature_dict = dict(factorized_feature_dict)
            hybrid_feature_dict["objective_bpp"] = codec_out.entropy.hybrid_bpp.detach()
            hybrid_feature_dict["surrogate_bpp"] = codec_out.entropy.hybrid_bpp.detach()
            return codec_out.entropy.hybrid_rate_loss, codec_out.entropy.hybrid_bpp, hybrid_feature_dict
        raise ValueError(f"unsupported entropy rate mode: {rate_mode}")
    features = extract_structured_rate_features(codec_out)
    surrogate_bpp = surrogate_bpp_from_features(features, structured_rate_surrogate)
    feature_dict = features.to_dict()
    feature_dict["surrogate_bpp"] = surrogate_bpp.detach()
    if structured_rate_surrogate.objective == "absolute":
        feature_dict["objective_bpp"] = surrogate_bpp.detach()
        return surrogate_bpp.mean(), surrogate_bpp, feature_dict
    if structured_rate_surrogate.objective == "delta_anchor":
        if anchor_codec_out is None:
            raise ValueError("delta_anchor surrogate requires anchor_codec_out")
        with torch.no_grad():
            anchor_features = extract_structured_rate_features(anchor_codec_out)
            anchor_bpp = surrogate_bpp_from_features(anchor_features, structured_rate_surrogate)
        delta_bpp = surrogate_bpp - anchor_bpp.detach()
        feature_dict["anchor_bpp"] = anchor_bpp.detach()
        feature_dict["delta_bpp"] = delta_bpp.detach()
        feature_dict["objective_bpp"] = delta_bpp.detach()
        return delta_bpp.mean(), delta_bpp, feature_dict
    if structured_rate_surrogate.objective == "delta_anchor_percent_relu":
        if anchor_codec_out is None:
            raise ValueError("delta_anchor_percent_relu surrogate requires anchor_codec_out")
        with torch.no_grad():
            anchor_features = extract_structured_rate_features(anchor_codec_out)
            anchor_bpp = surrogate_bpp_from_features(anchor_features, structured_rate_surrogate)
        delta_bpp = surrogate_bpp - anchor_bpp.detach()
        delta_percent = (delta_bpp / anchor_bpp.detach().clamp_min(1e-6)) * 100.0
        objective_bpp = torch.relu(delta_percent)
        feature_dict["anchor_bpp"] = anchor_bpp.detach()
        feature_dict["delta_bpp"] = delta_bpp.detach()
        feature_dict["delta_percent"] = delta_percent.detach()
        feature_dict["objective_bpp"] = objective_bpp.detach()
        return objective_bpp.mean(), objective_bpp, feature_dict
    raise ValueError(f"unsupported surrogate objective: {structured_rate_surrogate.objective}")


def surrogate_needs_anchor(structured_rate_surrogate: StructuredRateSurrogate | None) -> bool:
    if structured_rate_surrogate is None:
        return False
    return structured_rate_surrogate.objective in {"delta_anchor", "delta_anchor_percent_relu"}


def build_train_val_indices(
    dataset_size: int,
    val_ratio: float,
    seed: int | None,
) -> tuple[list[int], list[int]]:
    if val_ratio <= 0.0:
        return list(range(dataset_size)), []
    val_count = int(dataset_size * val_ratio)
    if dataset_size > 1:
        val_count = min(max(1, val_count), dataset_size - 1)
    else:
        val_count = 0
    indices = list(range(dataset_size))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]
    return train_indices, val_indices


def run_validation(
    *,
    preprocessor: DPPPreprocessor,
    codec: VirtualCodec,
    perceptual: KonIQPerceptualModel | None,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    qps: tuple[int, ...],
    fidelity_metric: str,
    fidelity_alpha: float,
    fidelity_beta: float,
    gamma: float,
    lambda_rate: float,
    block_size: int,
    intra_period: int,
    max_batches: int,
    structured_rate_surrogate: StructuredRateSurrogate | None,
    rate_mode: str,
    perceptual_objective: str,
    perceptual_margin: float,
    deploy_quant_aware: bool,
    yuv_limited_range: bool,
    quantized_identity_weight: float,
    quantized_identity_margin_u8: float,
    hotspot_weight: float,
    hotspot_residual_weight: float,
    hotspot_qhf_weight: float,
    hotspot_motion_weight: float,
) -> dict[str, float]:
    preprocessor.eval()
    codec.eval()
    if perceptual is not None:
        perceptual.eval()
    total = 0
    sum_total = 0.0
    sum_f = 0.0
    sum_r = 0.0
    sum_p = 0.0
    sum_qid = 0.0
    sum_hotspot = 0.0
    sum_hotspot_focus = 0.0
    sum_pre_delta_abs = 0.0
    sum_quant_pre_delta_abs = 0.0
    sum_gamma_eff = 0.0
    sum_ssim_like = 0.0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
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
            qp = qps[i % len(qps)]
            use_intra = intra_period > 0 and ((i + 1) % intra_period == 0)
            if use_intra:
                codec_out = codec(pre_y, qp=qp, mode="intra", block_size=block_size)
                anchor_codec_out = (
                    codec(cur_y, qp=qp, mode="intra", block_size=block_size)
                    if surrogate_needs_anchor(structured_rate_surrogate)
                    else None
                )
            else:
                codec_out = codec(pre_y, previous=pre_prev_y, qp=qp, mode="inter", block_size=block_size)
                anchor_codec_out = (
                    codec(cur_y, previous=prev_y, qp=qp, mode="inter", block_size=block_size)
                    if surrogate_needs_anchor(structured_rate_surrogate)
                    else None
                )
            gamma_effective = float(gamma)
            loss_f = fidelity_loss(
                cur_y,
                codec_out.reconstructed,
                alpha=fidelity_alpha,
                beta=fidelity_beta,
                metric=fidelity_metric,
            )
            loss_r, rate_bpp, rate_features = compute_rate_objective(
                codec_out,
                structured_rate_surrogate,
                anchor_codec_out=anchor_codec_out,
                rate_mode=rate_mode,
            )
            quant_pre_delta_abs, loss_qid = quantized_identity_term(
                pre_y,
                cur_y,
                yuv_limited_range=yuv_limited_range,
                pre_already_quantized=deploy_quant_aware,
                weight=float(quantized_identity_weight),
                margin_u8=float(quantized_identity_margin_u8),
                device=device,
            )
            if float(hotspot_weight) > 0.0:
                if use_intra:
                    hotspot_codec_out = codec(cur_y, qp=qp, mode="intra", block_size=block_size)
                else:
                    hotspot_codec_out = codec(cur_y, previous=prev_y, qp=qp, mode="inter", block_size=block_size)
                hotspot_map = build_hotspot_map(
                    hotspot_codec_out,
                    residual_weight=float(hotspot_residual_weight),
                    qhf_weight=float(hotspot_qhf_weight),
                    motion_weight=float(hotspot_motion_weight),
                )
                hotspot_focus, loss_hotspot = hotspot_targeting_term(
                    pre_y,
                    cur_y,
                    hotspot_map,
                    weight=float(hotspot_weight),
                )
            else:
                hotspot_focus = torch.zeros((), device=device)
                loss_hotspot = torch.zeros((), device=device)
            if perceptual is not None and gamma_effective != 0.0:
                cur_rgb = batch["cur_rgb"].to(device)
                recon_rgb = replace_luma(cur_rgb, codec_out.reconstructed)
                recon_perceptual = perceptual(recon_rgb)
                with torch.no_grad():
                    src_perceptual = perceptual(cur_rgb)
                loss_p = perceptual_loss(
                    recon_perceptual.mos,
                    reference_mos=src_perceptual.mos,
                    mode=perceptual_objective,
                    margin=perceptual_margin,
                )
            else:
                loss_p = torch.zeros((), device=device)
            loss = (
                loss_f
                + gamma_effective * loss_p
                + lambda_rate * loss_r
                + float(quantized_identity_weight) * loss_qid
                + float(hotspot_weight) * loss_hotspot
            )
            batch_size = int(cur_y.shape[0])
            pre_delta_abs = (pre_y - cur_y).abs().mean()
            sum_total += float(loss.item()) * batch_size
            sum_f += float(loss_f.item()) * batch_size
            sum_r += float(loss_r.item()) * batch_size
            sum_p += float(loss_p.item()) * batch_size
            sum_qid += float(loss_qid.item()) * batch_size
            sum_hotspot += float(loss_hotspot.item()) * batch_size
            sum_hotspot_focus += float(hotspot_focus.item()) * batch_size
            sum_pre_delta_abs += float(pre_delta_abs.item()) * batch_size
            sum_quant_pre_delta_abs += float(quant_pre_delta_abs.item()) * batch_size
            sum_gamma_eff += float(gamma_effective) * batch_size
            sum_ssim_like += float((1.0 - loss_f.detach()).item()) * batch_size
            total += batch_size
    if total == 0:
        return {
            "loss_total": 0.0,
            "loss_fidelity": 0.0,
            "loss_rate": 0.0,
            "loss_perceptual": 0.0,
            "loss_quantized_identity": 0.0,
            "loss_hotspot": 0.0,
            "hotspot_focus": 0.0,
            "pre_y_abs_diff_mean": 0.0,
            "pre_y_abs_diff_u8_mean": 0.0,
            "quant_pre_y_abs_diff_mean": 0.0,
            "quant_pre_y_abs_diff_u8_mean": 0.0,
            "gamma_effective_mean": 0.0,
            "quality_proxy": 0.0,
            "samples": 0.0,
        }
    return {
        "loss_total": sum_total / total,
        "loss_fidelity": sum_f / total,
        "loss_rate": sum_r / total,
        "loss_perceptual": sum_p / total,
        "loss_quantized_identity": sum_qid / total,
        "loss_hotspot": sum_hotspot / total,
        "hotspot_focus": sum_hotspot_focus / total,
        "pre_y_abs_diff_mean": sum_pre_delta_abs / total,
        "pre_y_abs_diff_u8_mean": (sum_pre_delta_abs / total) * 255.0,
        "quant_pre_y_abs_diff_mean": sum_quant_pre_delta_abs / total,
        "quant_pre_y_abs_diff_u8_mean": (sum_quant_pre_delta_abs / total) * 255.0,
        "gamma_effective_mean": sum_gamma_eff / total,
        "quality_proxy": sum_ssim_like / total,
        "samples": float(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vimeo-root", type=Path, default=Path(r"../dataset/vimeo_triplet"))
    parser.add_argument("--dataset-type", choices=("vimeo", "raw_yuv"), default="vimeo")
    parser.add_argument("--raw-yuv-manifest", type=Path, default=None)
    parser.add_argument("--perceptual-ckpt", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dpp_step_last.pt"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-max-batches", type=int, default=0)
    parser.add_argument("--crop-sizes", type=int, nargs="+", default=[192, 256, 384, 512])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-rate", type=float, default=None)
    parser.add_argument("--lambda-min", type=float, default=0.001)
    parser.add_argument("--lambda-max", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--gamma-warmup-steps", type=int, default=0)
    parser.add_argument(
        "--perceptual-objective",
        choices=("absolute_mos", "relative_mos", "relative_mos_hinge"),
        default="relative_mos_hinge",
    )
    parser.add_argument("--perceptual-margin", type=float, default=0.0)
    parser.add_argument(
        "--rate-surrogate",
        choices=(
            "entropy",
            "entropy_factorized",
            "delta_anchored",
            "absolute_additive",
            "absolute_log1p",
            "codec_agnostic",
            "codec_agnostic_delta",
            "codec_agnostic_delta_pct",
        ),
        default="entropy",
    )
    parser.add_argument("--rate-surrogate-json", type=Path, default=None)
    parser.add_argument("--entropy-hybrid-w-entropy", type=float, default=0.043931)
    parser.add_argument("--entropy-hybrid-w-occ", type=float, default=0.38694827)
    parser.add_argument("--entropy-hybrid-w-tail", type=float, default=1.91376331)
    parser.add_argument("--entropy-hybrid-w-mag", type=float, default=0.0)
    parser.add_argument("--entropy-hybrid-w-qstep", type=float, default=0.0)
    parser.add_argument("--entropy-hybrid-bias", type=float, default=0.0)
    parser.add_argument("--entropy-hybrid-occ-threshold", type=float, default=0.5)
    parser.add_argument("--entropy-hybrid-tail-threshold", type=float, default=1.5)
    parser.add_argument("--entropy-hybrid-sigmoid-slope", type=float, default=8.0)
    parser.add_argument("--entropy-hybrid-use-hf-tail", dest="entropy_hybrid_use_hf_tail", action="store_true")
    parser.add_argument("--no-entropy-hybrid-use-hf-tail", dest="entropy_hybrid_use_hf_tail", action="store_false")
    parser.set_defaults(entropy_hybrid_use_hf_tail=True)
    parser.add_argument("--freeze-entropy", action="store_true")
    parser.add_argument("--train-block-sizes", type=int, nargs="+", default=[4, 8, 16], choices=[4, 8, 16])
    parser.add_argument("--val-block-size", type=int, default=8, choices=[4, 8, 16])
    parser.add_argument("--fidelity-metric", choices=("ms_ssim", "ssim", "mse", "vmaf", "l1"), default="ms_ssim")
    parser.add_argument("--fidelity-alpha", type=float, default=0.2)
    parser.add_argument("--fidelity-beta", type=float, default=0.8)
    parser.add_argument("--intra-period", type=int, default=100)
    parser.add_argument("--residual-mode", dest="residual_mode", action="store_true")
    parser.add_argument("--no-residual-mode", dest="residual_mode", action="store_false")
    parser.set_defaults(residual_mode=True)
    parser.add_argument("--residual-strength", type=float, default=1.0)
    parser.add_argument("--preprocessor-final-init-std", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--debug-print", action="store_true")
    parser.add_argument("--debug-window", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--deploy-quant-aware", dest="deploy_quant_aware", action="store_true")
    parser.add_argument("--no-deploy-quant-aware", dest="deploy_quant_aware", action="store_false")
    parser.set_defaults(deploy_quant_aware=True)
    parser.add_argument("--yuv-limited-range", dest="yuv_limited_range", action="store_true")
    parser.add_argument("--no-yuv-limited-range", dest="yuv_limited_range", action="store_false")
    parser.set_defaults(yuv_limited_range=True)
    parser.add_argument("--quantized-identity-weight", type=float, default=0.0)
    parser.add_argument("--quantized-identity-margin-u8", type=float, default=0.0)
    parser.add_argument("--hotspot-weight", type=float, default=0.0)
    parser.add_argument("--hotspot-residual-weight", type=float, default=1.0)
    parser.add_argument("--hotspot-qhf-weight", type=float, default=1.0)
    parser.add_argument("--hotspot-motion-weight", type=float, default=1.0)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.lr <= 0.0:
        raise ValueError("--lr must be > 0")
    if args.lambda_rate is None and args.lambda_min > args.lambda_max:
        raise ValueError("--lambda-min must be <= --lambda-max")
    if not (0.0 <= args.val_ratio < 1.0):
        raise ValueError("--val-ratio must be in [0, 1)")
    if args.gamma_warmup_steps < 0:
        raise ValueError("--gamma-warmup-steps must be >= 0")
    if len(args.train_block_sizes) == 0:
        raise ValueError("--train-block-sizes requires at least one value")
    if args.batch_size > 1 and len(args.crop_sizes) > 1:
        raise ValueError(
            "When --batch-size > 1, use a single crop size (e.g. --crop-sizes 256)."
        )

    if args.dataset_type == "vimeo":
        dataset = VimeoTripletDataset(
            args.vimeo_root,
            split="train",
            crop_sizes=tuple(int(v) for v in args.crop_sizes),
        )
    else:
        if args.raw_yuv_manifest is None:
            raise ValueError("--raw-yuv-manifest is required when --dataset-type raw_yuv")
        dataset = RawYUVCropPairDataset(
            args.raw_yuv_manifest,
            crop_sizes=tuple(int(v) for v in args.crop_sizes),
            yuv_limited_range=bool(args.yuv_limited_range),
            emit_rgb=bool(args.gamma != 0.0),
        )
    train_indices, val_indices = build_train_val_indices(len(dataset), args.val_ratio, args.seed)
    train_dataset: Dataset[dict[str, torch.Tensor]] = Subset(dataset, train_indices)
    val_dataset: Dataset[dict[str, torch.Tensor]] = Subset(dataset, val_indices)
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=32,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=32,
        drop_last=False,
    )
    if len(loader) == 0:
        raise ValueError(
            "No training batches available. Reduce --batch-size or --val-ratio."
        )

    preprocessor = DPPPreprocessor(
        residual_mode=args.residual_mode,
        residual_strength=args.residual_strength,
        final_init_std=args.preprocessor_final_init_std,
    ).to(device)
    codec_block_sizes = sorted({int(v) for v in args.train_block_sizes} | {int(args.val_block_size)})
    codec = VirtualCodec(
        block_size=int(args.val_block_size),
        block_sizes=tuple(codec_block_sizes),
    ).to(device)
    codec.entropy.configure_hybrid(
        w_entropy=float(args.entropy_hybrid_w_entropy),
        w_occ=float(args.entropy_hybrid_w_occ),
        w_tail=float(args.entropy_hybrid_w_tail),
        w_mag=float(args.entropy_hybrid_w_mag),
        w_qstep=float(args.entropy_hybrid_w_qstep),
        bias=float(args.entropy_hybrid_bias),
        occ_threshold=float(args.entropy_hybrid_occ_threshold),
        tail_threshold=float(args.entropy_hybrid_tail_threshold),
        sigmoid_slope=float(args.entropy_hybrid_sigmoid_slope),
        use_hf_tail=bool(args.entropy_hybrid_use_hf_tail),
    )
    load_init_checkpoint(args.init_checkpoint, preprocessor, codec)
    structured_rate_surrogate = resolve_structured_rate_surrogate(args)
    use_perceptual = args.gamma != 0.0
    perceptual = load_perceptual(args.perceptual_ckpt, device) if use_perceptual else None
    train_entropy = (
        structured_rate_surrogate is None
        or abs(float(structured_rate_surrogate.weights.get("coeff_bpp", 0.0))) > 0.0
    )
    if args.freeze_entropy:
        train_entropy = False
        codec.entropy.requires_grad_(False)
    optim_params = list(preprocessor.parameters())
    if train_entropy:
        optim_params += list(codec.entropy.parameters())
    optimizer = torch.optim.Adam(
        optim_params,
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=20000,
        gamma=0.1,
    )

    qps = (18, 22, 26, 30, 34, 38, 42)
    if args.log_path is None:
        log_path = args.output.parent / f"{args.output.stem}_train_log.jsonl"
    else:
        log_path = args.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = log_path.with_suffix(".config.json")
    config = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "args": _serialize_args(args),
        "device": str(device),
        "qps": list(qps),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "perceptual_enabled": bool(use_perceptual),
        "perceptual_frozen": bool(
            True if perceptual is None else all(not p.requires_grad for p in perceptual.parameters())
        ),
        "perceptual_objective": str(args.perceptual_objective),
        "perceptual_margin": float(args.perceptual_margin),
        "lr_schedule": {
            "type": "StepLR",
            "initial_lr": float(args.lr),
            "step_size": 20000,
            "gamma": 0.1,
        },
        "lambda_strategy": "fixed" if args.lambda_rate is not None else "uniform",
        "lambda_range": [float(args.lambda_min), float(args.lambda_max)],
        "gamma_target": float(args.gamma),
        "gamma_warmup_steps": int(args.gamma_warmup_steps),
        "rate_surrogate": args.rate_surrogate,
        "entropy_hybrid": {
            "w_entropy": float(args.entropy_hybrid_w_entropy),
            "w_occ": float(args.entropy_hybrid_w_occ),
            "w_tail": float(args.entropy_hybrid_w_tail),
            "w_mag": float(args.entropy_hybrid_w_mag),
            "w_qstep": float(args.entropy_hybrid_w_qstep),
            "bias": float(args.entropy_hybrid_bias),
            "occ_threshold": float(args.entropy_hybrid_occ_threshold),
            "tail_threshold": float(args.entropy_hybrid_tail_threshold),
            "sigmoid_slope": float(args.entropy_hybrid_sigmoid_slope),
            "use_hf_tail": bool(args.entropy_hybrid_use_hf_tail),
        },
        "rate_surrogate_objective": (
            str(args.rate_surrogate) if structured_rate_surrogate is None else str(structured_rate_surrogate.objective)
        ),
        "rate_surrogate_json": None if args.rate_surrogate_json is None else str(args.rate_surrogate_json),
        "rate_surrogate_params": None if structured_rate_surrogate is None else structured_rate_surrogate.to_dict(),
        "train_entropy": bool(train_entropy),
        "freeze_entropy": bool(args.freeze_entropy),
        "train_block_sizes": [int(v) for v in args.train_block_sizes],
        "val_block_size": int(args.val_block_size),
        "deploy_quant_aware": bool(args.deploy_quant_aware),
        "yuv_limited_range": bool(args.yuv_limited_range),
        "quantized_identity_weight": float(args.quantized_identity_weight),
        "quantized_identity_margin_u8": float(args.quantized_identity_margin_u8),
        "hotspot_weight": float(args.hotspot_weight),
        "hotspot_residual_weight": float(args.hotspot_residual_weight),
        "hotspot_qhf_weight": float(args.hotspot_qhf_weight),
        "hotspot_motion_weight": float(args.hotspot_motion_weight),
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_fp = log_path.open("w", encoding="utf-8")
    log_fp.write(json.dumps({"type": "config", **config}) + "\n")
    log_fp.flush()

    step = 0
    val_count = 0
    debug_window = max(1, int(args.debug_window))
    recent_total = deque(maxlen=debug_window)
    recent_f = deque(maxlen=debug_window)
    recent_r = deque(maxlen=debug_window)
    recent_p = deque(maxlen=debug_window)
    per_qp_counts: dict[int, int] = defaultdict(int)
    per_qp_bpp_sum: dict[int, float] = defaultdict(float)
    progress = tqdm(total=args.steps, desc="dpp")
    try:
        while step < args.steps:
            for batch in loader:
                cur_y = batch["cur_y"].to(device)
                prev_y = batch["prev_y"].to(device)
                pre_y = preprocessor(cur_y)
                pre_prev_y = preprocessor(prev_y)
                if args.deploy_quant_aware:
                    pre_y = quantize_luma_for_deployment(
                        pre_y,
                        yuv_limited_range=bool(args.yuv_limited_range),
                        ste=True,
                    )
                    pre_prev_y = quantize_luma_for_deployment(
                        pre_prev_y,
                        yuv_limited_range=bool(args.yuv_limited_range),
                        ste=True,
                    )
                qp = random.choice(qps)
                block_size = random.choice(args.train_block_sizes)
                use_intra = args.intra_period > 0 and ((step + 1) % args.intra_period == 0)
                if use_intra:
                    codec_out = codec(pre_y, qp=qp, mode="intra", block_size=block_size)
                    pred_mode = "intra"
                    if surrogate_needs_anchor(structured_rate_surrogate):
                        with torch.no_grad():
                            anchor_codec_out = codec(cur_y, qp=qp, mode="intra", block_size=block_size)
                    else:
                        anchor_codec_out = None
                else:
                    codec_out = codec(pre_y, previous=pre_prev_y, qp=qp, mode="inter", block_size=block_size)
                    pred_mode = "inter"
                    if surrogate_needs_anchor(structured_rate_surrogate):
                        with torch.no_grad():
                            anchor_codec_out = codec(
                                cur_y,
                                previous=prev_y,
                                qp=qp,
                                mode="inter",
                                block_size=block_size,
                            )
                    else:
                        anchor_codec_out = None
                cur_step = step + 1
                if args.gamma_warmup_steps > 0:
                    gamma_scale = min(1.0, float(cur_step) / float(args.gamma_warmup_steps))
                    gamma_effective = float(args.gamma) * gamma_scale
                else:
                    gamma_effective = float(args.gamma)
                loss_f = fidelity_loss(
                    cur_y,
                    codec_out.reconstructed,
                    alpha=args.fidelity_alpha,
                    beta=args.fidelity_beta,
                    metric=args.fidelity_metric,
                )
                loss_r, rate_bpp, rate_features = compute_rate_objective(
                    codec_out,
                    structured_rate_surrogate,
                    anchor_codec_out=anchor_codec_out,
                    rate_mode=args.rate_surrogate,
                )
                quant_pre_delta_abs, loss_qid = quantized_identity_term(
                    pre_y,
                    cur_y,
                    yuv_limited_range=bool(args.yuv_limited_range),
                    pre_already_quantized=bool(args.deploy_quant_aware),
                    weight=float(args.quantized_identity_weight),
                    margin_u8=float(args.quantized_identity_margin_u8),
                    device=device,
                )
                if float(args.hotspot_weight) > 0.0:
                    with torch.no_grad():
                        if use_intra:
                            hotspot_codec_out = codec(cur_y, qp=qp, mode="intra", block_size=block_size)
                        else:
                            hotspot_codec_out = codec(
                                cur_y,
                                previous=prev_y,
                                qp=qp,
                                mode="inter",
                                block_size=block_size,
                            )
                        hotspot_map = build_hotspot_map(
                            hotspot_codec_out,
                            residual_weight=float(args.hotspot_residual_weight),
                            qhf_weight=float(args.hotspot_qhf_weight),
                            motion_weight=float(args.hotspot_motion_weight),
                        )
                    hotspot_focus, loss_hotspot = hotspot_targeting_term(
                        pre_y,
                        cur_y,
                        hotspot_map,
                        weight=float(args.hotspot_weight),
                    )
                else:
                    hotspot_focus = torch.zeros((), device=device)
                    loss_hotspot = torch.zeros((), device=device)
                if use_perceptual and gamma_effective != 0.0:
                    cur_rgb = batch["cur_rgb"].to(device)
                    recon_rgb = replace_luma(cur_rgb, codec_out.reconstructed)
                    recon_perceptual = perceptual(recon_rgb)
                    with torch.no_grad():
                        src_perceptual = perceptual(cur_rgb)
                    perceptual_mos = recon_perceptual.mos
                    src_mos = src_perceptual.mos
                    loss_p = perceptual_loss(
                        perceptual_mos,
                        reference_mos=src_mos,
                        mode=args.perceptual_objective,
                        margin=args.perceptual_margin,
                    )
                    perceptual_mos_mean = _as_float(perceptual_mos.mean())
                    perceptual_src_mos_mean = _as_float(src_mos.mean())
                    perceptual_mos_delta_mean = _as_float((perceptual_mos - src_mos).mean())
                else:
                    loss_p = torch.zeros((), device=device)
                    perceptual_mos_mean = 0.0
                    perceptual_src_mos_mean = 0.0
                    perceptual_mos_delta_mean = 0.0
                lambda_rate = resolve_lambda_rate(args)
                loss = (
                    loss_f
                    + gamma_effective * loss_p
                    + lambda_rate * loss_r
                    + float(args.quantized_identity_weight) * loss_qid
                    + float(args.hotspot_weight) * loss_hotspot
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                step += 1
                cur_loss_total = float(loss.detach().item())
                cur_loss_f = float(loss_f.detach().item())
                cur_loss_r = float(loss_r.detach().item())
                cur_loss_p = float(loss_p.detach().item())
                cur_loss_hotspot = float(loss_hotspot.detach().item())
                cur_bpp = float(rate_bpp.detach().mean().item())
                recent_total.append(cur_loss_total)
                recent_f.append(cur_loss_f)
                recent_r.append(cur_loss_r)
                recent_p.append(cur_loss_p)
                per_qp_counts[int(qp)] += 1
                per_qp_bpp_sum[int(qp)] += cur_bpp
                progress.update(1)
                progress.set_postfix(
                    loss=cur_loss_total,
                    f=cur_loss_f,
                    r=cur_loss_r,
                    p=cur_loss_p,
                    h=cur_loss_hotspot,
                    bpp=cur_bpp,
                    bs=int(block_size),
                    qp=qp,
                    mode=pred_mode,
                    lr=float(optimizer.param_groups[0]["lr"]),
                    perceptual=use_perceptual,
                    g=gamma_effective,
                )

                if step % max(1, args.log_every) == 0:
                    probs = codec_out.motion.probs.detach()
                    probs_clamped = probs.clamp_min(1e-9)
                    mv_entropy = -(probs_clamped * probs_clamped.log2()).sum(dim=1).mean()
                    pre_delta_abs = (pre_y.detach() - cur_y.detach()).abs().mean()
                    quant_pre_delta_abs_detached = quant_pre_delta_abs.detach()
                    rate_mv_expected = (
                        rate_features["mv_expected_l1"].detach().mean()
                        if rate_features is not None and "mv_expected_l1" in rate_features
                        else torch.zeros((), device=device)
                    )
                    rate_qhf_abs = (
                        rate_features["q_hf_abs_mean"].detach().mean()
                        if rate_features is not None and "q_hf_abs_mean" in rate_features
                        else torch.zeros((), device=device)
                    )
                    rate_anchor_bpp = (
                        rate_features["anchor_bpp"].detach().mean()
                        if rate_features is not None and "anchor_bpp" in rate_features
                        else torch.zeros((), device=device)
                    )
                    rate_current_bpp = (
                        rate_features["surrogate_bpp"].detach().mean()
                        if rate_features is not None and "surrogate_bpp" in rate_features
                        else torch.zeros((), device=device)
                    )
                    rate_delta_bpp = (
                        rate_features["delta_bpp"].detach().mean()
                        if rate_features is not None and "delta_bpp" in rate_features
                        else torch.zeros((), device=device)
                    )
                    rate_delta_percent = (
                        rate_features["delta_percent"].detach().mean()
                        if rate_features is not None and "delta_percent" in rate_features
                        else torch.zeros((), device=device)
                    )
                    entropy_occ_ratio = (
                        rate_features["occ_ratio"].detach().mean()
                        if rate_features is not None and "occ_ratio" in rate_features
                        else codec_out.entropy.occ_ratio.detach().mean()
                    )
                    entropy_tail_ratio = (
                        rate_features["tail_ratio"].detach().mean()
                        if rate_features is not None and "tail_ratio" in rate_features
                        else codec_out.entropy.tail_ratio.detach().mean()
                    )
                    entropy_hf_tail_ratio = (
                        rate_features["hf_tail_ratio"].detach().mean()
                        if rate_features is not None and "hf_tail_ratio" in rate_features
                        else codec_out.entropy.hf_tail_ratio.detach().mean()
                    )
                    entropy_hybrid_entropy_term = (
                        rate_features["hybrid_entropy_term"].detach().mean()
                        if rate_features is not None and "hybrid_entropy_term" in rate_features
                        else codec_out.entropy.hybrid_entropy_term.detach().mean()
                    )
                    entropy_hybrid_occ_term = (
                        rate_features["hybrid_occ_term"].detach().mean()
                        if rate_features is not None and "hybrid_occ_term" in rate_features
                        else codec_out.entropy.hybrid_occ_term.detach().mean()
                    )
                    entropy_hybrid_tail_term = (
                        rate_features["hybrid_tail_term"].detach().mean()
                        if rate_features is not None and "hybrid_tail_term" in rate_features
                        else codec_out.entropy.hybrid_tail_term.detach().mean()
                    )
                    entropy_hybrid_mag_term = codec_out.entropy.hybrid_mag_term.detach().mean()
                    entropy_hybrid_log_qstep_term = codec_out.entropy.hybrid_log_qstep_term.detach().mean()
                    entropy_hybrid_bias_term = codec_out.entropy.hybrid_bias_term.detach().mean()
                    inter_reference_mae = (
                        (codec_out.motion.predicted.detach() - pre_prev_y.detach()).abs().mean()
                        if pred_mode == "inter"
                        else torch.zeros((), device=device)
                    )
                    record = {
                        "type": "step",
                        "step": int(step),
                        "qp": int(qp),
                        "motion_block_size": int(block_size),
                        "mode": pred_mode,
                        "lambda_rate": float(lambda_rate),
                        "rate_surrogate": args.rate_surrogate,
                        "gamma_target": float(args.gamma),
                        "gamma_effective": float(gamma_effective),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "loss_total": _as_float(loss),
                        "loss_fidelity": _as_float(loss_f),
                        "loss_rate": _as_float(loss_r),
                        "loss_perceptual": _as_float(loss_p),
                        "loss_quantized_identity": _as_float(loss_qid),
                        "loss_hotspot": _as_float(loss_hotspot),
                        "hotspot_focus": _as_float(hotspot_focus),
                        "rate_bpp_mean": float(cur_bpp),
                        "rate_objective_bpp_mean": float(cur_bpp),
                        "rate_current_bpp_mean": _as_float(rate_current_bpp),
                        "rate_anchor_bpp_mean": _as_float(rate_anchor_bpp),
                        "rate_delta_bpp_mean": _as_float(rate_delta_bpp),
                        "rate_delta_percent_mean": _as_float(rate_delta_percent),
                        "rate_feature_mv_expected_l1_mean": _as_float(rate_mv_expected),
                        "rate_feature_qhf_abs_mean": _as_float(rate_qhf_abs),
                        "perceptual_mos_mean": float(perceptual_mos_mean),
                        "perceptual_src_mos_mean": float(perceptual_src_mos_mean),
                        "perceptual_mos_delta_mean": float(perceptual_mos_delta_mean),
                        "dpp_pre_mean": _as_float(pre_y.detach().mean()),
                        "dpp_src_mean": _as_float(cur_y.detach().mean()),
                        "dpp_pre_minus_src_mean": _as_float((pre_y.detach() - cur_y.detach()).mean()),
                        "dpp_pre_minus_src_abs_mean": _as_float(pre_delta_abs),
                        "pre_y_abs_diff_mean": _as_float(pre_delta_abs),
                        "pre_y_abs_diff_u8_mean": _as_float(pre_delta_abs * 255.0),
                        "quant_pre_y_abs_diff_mean": _as_float(quant_pre_delta_abs_detached),
                        "quant_pre_y_abs_diff_u8_mean": _as_float(quant_pre_delta_abs_detached * 255.0),
                        "mv_predict_src_mae": _as_float((codec_out.motion.predicted.detach() - pre_y.detach()).abs().mean()),
                        "mv_predict_ref_mae": _as_float(inter_reference_mae),
                        "mv_residual_mae": _as_float(codec_out.motion.residual.detach().abs().mean()),
                        "mv_probs_entropy_bits": _as_float(mv_entropy),
                        "mv_probs_max_mean": _as_float(probs.max(dim=1).values.mean()),
                        "transform_qstep_mean": _as_float(codec_out.transform.qstep.detach().mean()),
                        "transform_coeff_abs_mean": _as_float(codec_out.transform.coeffs.detach().abs().mean()),
                        "transform_quant_abs_mean": _as_float(codec_out.transform.quantized_subbands.detach().abs().mean()),
                        "transform_quant_std": _as_float(codec_out.transform.quantized_subbands.detach().std(unbiased=False)),
                        "transform_recon_residual_mae": _as_float(
                            (codec_out.transform.reconstructed_residual.detach() - codec_out.motion.residual.detach())
                            .abs()
                            .mean()
                        ),
                        "transform_recon_residual_mse": _as_float(
                            (codec_out.transform.reconstructed_residual.detach() - codec_out.motion.residual.detach())
                            .square()
                            .mean()
                        ),
                        "entropy_rate_loss": _as_float(codec_out.entropy.rate_loss),
                        "entropy_bpp_mean": _as_float(codec_out.entropy.bpp.detach().mean()),
                        "entropy_bpp_min": _as_float(codec_out.entropy.bpp.detach().min()),
                        "entropy_bpp_max": _as_float(codec_out.entropy.bpp.detach().max()),
                        "entropy_factorized_rate_loss": _as_float(codec_out.entropy.factorized_rate_loss),
                        "entropy_factorized_bpp_mean": _as_float(codec_out.entropy.factorized_bpp.detach().mean()),
                        "entropy_hybrid_rate_loss": _as_float(codec_out.entropy.hybrid_rate_loss),
                        "entropy_hybrid_bpp_mean": _as_float(codec_out.entropy.hybrid_bpp.detach().mean()),
                        "entropy_occ_ratio_mean": _as_float(entropy_occ_ratio),
                        "entropy_tail_ratio_mean": _as_float(entropy_tail_ratio),
                        "entropy_hf_tail_ratio_mean": _as_float(entropy_hf_tail_ratio),
                        "entropy_hybrid_entropy_term_mean": _as_float(entropy_hybrid_entropy_term),
                        "entropy_hybrid_occ_term_mean": _as_float(entropy_hybrid_occ_term),
                        "entropy_hybrid_tail_term_mean": _as_float(entropy_hybrid_tail_term),
                        "entropy_hybrid_mag_term_mean": _as_float(entropy_hybrid_mag_term),
                        "entropy_hybrid_log_qstep_term_mean": _as_float(entropy_hybrid_log_qstep_term),
                        "entropy_hybrid_bias_term_mean": _as_float(entropy_hybrid_bias_term),
                        "entropy_norm_abs_mean": _as_float(codec_out.entropy.normalized.detach().abs().mean()),
                        "entropy_norm_std": _as_float(codec_out.entropy.normalized.detach().std(unbiased=False)),
                    }
                    log_fp.write(json.dumps(record) + "\n")
                    log_fp.flush()
                    if args.debug_print:
                        mean_total = sum(recent_total) / len(recent_total)
                        mean_f = sum(recent_f) / len(recent_f)
                        mean_r = sum(recent_r) / len(recent_r)
                        mean_p = sum(recent_p) / len(recent_p)
                        qp_stats = []
                        for q in sorted(per_qp_counts):
                            c = per_qp_counts[q]
                            qp_stats.append(
                                f"{q}:n={c},bpp={per_qp_bpp_sum[q] / c:.3f}"
                            )
                        tqdm.write(
                            "dbg step={step} mode={mode} qp={qp} "
                            "bs={bs} "
                            "gamma={gamma:.6f} "
                            "loss(t/f/r/p)={lt:.5f}/{lf:.5f}/{lr_:.5f}/{lp:.5f} "
                            "win{w}(t/f/r/p)={wt:.5f}/{wf:.5f}/{wr:.5f}/{wp:.5f} "
                            "bpp={bpp:.5f} qstep={qstep:.2f}\n"
                            "    qp_hist: {hist}".format(
                                step=step,
                                mode=pred_mode,
                                qp=qp,
                                bs=int(block_size),
                                gamma=gamma_effective,
                                lt=cur_loss_total,
                                lf=cur_loss_f,
                                lr_=cur_loss_r,
                                lp=cur_loss_p,
                                w=debug_window,
                                wt=mean_total,
                                wf=mean_f,
                                wr=mean_r,
                                wp=mean_p,
                                bpp=cur_bpp,
                                qstep=float(codec_out.transform.qstep.detach().mean().item()),
                                hist=" | ".join(qp_stats),
                            )
                        )

                should_validate = (
                    len(val_indices) > 0
                    and args.val_every > 0
                    and step % args.val_every == 0
                )
                if should_validate:
                    py_state = random.getstate()
                    torch_state = torch.get_rng_state()
                    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    if args.seed is not None:
                        val_seed = int(args.seed) + 1_000_003
                        random.seed(val_seed)
                        torch.manual_seed(val_seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(val_seed)
                    val_lambda = float(args.lambda_rate) if args.lambda_rate is not None else float(
                        0.5 * (args.lambda_min + args.lambda_max)
                    )
                    if args.gamma_warmup_steps > 0:
                        val_gamma = float(args.gamma) * min(1.0, float(step) / float(args.gamma_warmup_steps))
                    else:
                        val_gamma = float(args.gamma)
                    metrics = run_validation(
                        preprocessor=preprocessor,
                        codec=codec,
                        perceptual=perceptual,
                        loader=val_loader,
                        device=device,
                        qps=qps,
                        fidelity_metric=args.fidelity_metric,
                        fidelity_alpha=args.fidelity_alpha,
                        fidelity_beta=args.fidelity_beta,
                        gamma=val_gamma,
                        lambda_rate=val_lambda,
                        block_size=int(args.val_block_size),
                        intra_period=args.intra_period,
                        max_batches=max(0, int(args.val_max_batches)),
                        structured_rate_surrogate=structured_rate_surrogate,
                        rate_mode=args.rate_surrogate,
                        perceptual_objective=args.perceptual_objective,
                        perceptual_margin=float(args.perceptual_margin),
                        deploy_quant_aware=bool(args.deploy_quant_aware),
                        yuv_limited_range=bool(args.yuv_limited_range),
                        quantized_identity_weight=float(args.quantized_identity_weight),
                        quantized_identity_margin_u8=float(args.quantized_identity_margin_u8),
                        hotspot_weight=float(args.hotspot_weight),
                        hotspot_residual_weight=float(args.hotspot_residual_weight),
                        hotspot_qhf_weight=float(args.hotspot_qhf_weight),
                        hotspot_motion_weight=float(args.hotspot_motion_weight),
                    )
                    val_count += 1
                    val_record = {
                        "type": "val",
                        "val_id": int(val_count),
                        "step": int(step),
                        "lambda_rate": float(val_lambda),
                        "rate_surrogate": args.rate_surrogate,
                        "motion_block_size": int(args.val_block_size),
                        "gamma_target": float(args.gamma),
                        "gamma_effective": float(val_gamma),
                        "loss_total": float(metrics["loss_total"]),
                        "loss_fidelity": float(metrics["loss_fidelity"]),
                        "loss_rate": float(metrics["loss_rate"]),
                        "loss_perceptual": float(metrics["loss_perceptual"]),
                        "loss_quantized_identity": float(metrics["loss_quantized_identity"]),
                        "loss_hotspot": float(metrics["loss_hotspot"]),
                        "hotspot_focus": float(metrics["hotspot_focus"]),
                        "pre_y_abs_diff_mean": float(metrics["pre_y_abs_diff_mean"]),
                        "pre_y_abs_diff_u8_mean": float(metrics["pre_y_abs_diff_u8_mean"]),
                        "quant_pre_y_abs_diff_mean": float(metrics["quant_pre_y_abs_diff_mean"]),
                        "quant_pre_y_abs_diff_u8_mean": float(metrics["quant_pre_y_abs_diff_u8_mean"]),
                        "gamma_effective_mean": float(metrics["gamma_effective_mean"]),
                        "quality_proxy": float(metrics["quality_proxy"]),
                        "samples": int(metrics["samples"]),
                    }
                    log_fp.write(json.dumps(val_record) + "\n")
                    log_fp.flush()
                    tqdm.write(
                        "val step={step} total={total:.6f} f={f:.6f} r={r:.6f} p={p:.6f} q={q:.6f} pre_u8={pre_u8:.4f}".format(
                            step=step,
                            total=val_record["loss_total"],
                            f=val_record["loss_fidelity"],
                            r=val_record["loss_rate"],
                            p=val_record["loss_perceptual"],
                            q=val_record["quality_proxy"],
                            pre_u8=val_record["pre_y_abs_diff_u8_mean"],
                        )
                    )
                    random.setstate(py_state)
                    torch.set_rng_state(torch_state)
                    if cuda_states is not None:
                        torch.cuda.set_rng_state_all(cuda_states)
                    preprocessor.train()
                    codec.train()
                if step >= args.steps:
                    break
                if args.save_every > 0 and step % args.save_every == 0:
                    save_step_checkpoint(
                        output_base=args.output,
                        step=step,
                        codec=codec,
                        preprocessor=preprocessor,
                        residual_mode=bool(args.residual_mode),
                        residual_strength=float(args.residual_strength),
                        preprocessor_final_init_std=float(args.preprocessor_final_init_std),
                        intra_period=int(args.intra_period),
                    )
    finally:
        log_fp.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = build_checkpoint_payload(
        codec=codec,
        preprocessor=preprocessor,
        residual_mode=bool(args.residual_mode),
        residual_strength=float(args.residual_strength),
        preprocessor_final_init_std=float(args.preprocessor_final_init_std),
        intra_period=int(args.intra_period),
    )
    torch.save(checkpoint, args.output)


if __name__ == "__main__":
    main()
