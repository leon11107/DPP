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

from dpp.data.vimeo import VimeoTripletDataset
from dpp.losses import fidelity_loss, perceptual_loss
from dpp.models.perceptual import KonIQPerceptualModel
from dpp.models.preprocessor import DPPPreprocessor
from dpp.utils.color import replace_luma
from dpp.virtual_codec.codec import VirtualCodec


def _as_float(value: torch.Tensor | float) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)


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
        codec.entropy.load_state_dict(state["entropy"], strict=True)


def resolve_lambda_rate(args: argparse.Namespace) -> float:
    if args.lambda_rate is not None:
        return float(args.lambda_rate)
    return float(random.uniform(args.lambda_min, args.lambda_max))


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
    sum_pre_delta_abs = 0.0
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
            qp = qps[i % len(qps)]
            use_intra = intra_period > 0 and ((i + 1) % intra_period == 0)
            if use_intra:
                codec_out = codec(pre_y, qp=qp, mode="intra", block_size=block_size)
            else:
                codec_out = codec(pre_y, previous=pre_prev_y, qp=qp, mode="inter", block_size=block_size)
            gamma_effective = float(gamma)
            loss_f = fidelity_loss(
                cur_y,
                codec_out.reconstructed,
                alpha=fidelity_alpha,
                beta=fidelity_beta,
                metric=fidelity_metric,
            )
            loss_r = codec_out.entropy.rate_loss
            if perceptual is not None and gamma_effective != 0.0:
                cur_rgb = batch["cur_rgb"].to(device)
                recon_rgb = replace_luma(cur_rgb, codec_out.reconstructed)
                perceptual_mos = perceptual(recon_rgb).mos
                loss_p = perceptual_loss(perceptual_mos)
            else:
                loss_p = torch.zeros((), device=device)
            loss = loss_f + gamma_effective * loss_p + lambda_rate * loss_r
            batch_size = int(cur_y.shape[0])
            pre_delta_abs = (pre_y - cur_y).abs().mean()
            sum_total += float(loss.item()) * batch_size
            sum_f += float(loss_f.item()) * batch_size
            sum_r += float(loss_r.item()) * batch_size
            sum_p += float(loss_p.item()) * batch_size
            sum_pre_delta_abs += float(pre_delta_abs.item()) * batch_size
            sum_gamma_eff += float(gamma_effective) * batch_size
            sum_ssim_like += float((1.0 - loss_f.detach()).item()) * batch_size
            total += batch_size
    if total == 0:
        return {
            "loss_total": 0.0,
            "loss_fidelity": 0.0,
            "loss_rate": 0.0,
            "loss_perceptual": 0.0,
            "pre_y_abs_diff_mean": 0.0,
            "pre_y_abs_diff_u8_mean": 0.0,
            "gamma_effective_mean": 0.0,
            "quality_proxy": 0.0,
            "samples": 0.0,
        }
    return {
        "loss_total": sum_total / total,
        "loss_fidelity": sum_f / total,
        "loss_rate": sum_r / total,
        "loss_perceptual": sum_p / total,
        "pre_y_abs_diff_mean": sum_pre_delta_abs / total,
        "pre_y_abs_diff_u8_mean": (sum_pre_delta_abs / total) * 255.0,
        "gamma_effective_mean": sum_gamma_eff / total,
        "quality_proxy": sum_ssim_like / total,
        "samples": float(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vimeo-root", type=Path, default=Path(r"../dataset/vimeo_triplet"))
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
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--debug-print", action="store_true")
    parser.add_argument("--debug-window", type=int, default=50)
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

    dataset = VimeoTripletDataset(
        args.vimeo_root,
        split="train",
        crop_sizes=tuple(int(v) for v in args.crop_sizes),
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
    ).to(device)
    codec_block_sizes = sorted({int(v) for v in args.train_block_sizes} | {int(args.val_block_size)})
    codec = VirtualCodec(
        block_size=int(args.val_block_size),
        block_sizes=tuple(codec_block_sizes),
    ).to(device)
    load_init_checkpoint(args.init_checkpoint, preprocessor, codec)
    use_perceptual = args.gamma != 0.0
    perceptual = load_perceptual(args.perceptual_ckpt, device) if use_perceptual else None
    optim_params = list(preprocessor.parameters()) + list(codec.entropy.parameters())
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
        "train_block_sizes": [int(v) for v in args.train_block_sizes],
        "val_block_size": int(args.val_block_size),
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
                qp = random.choice(qps)
                block_size = random.choice(args.train_block_sizes)
                use_intra = args.intra_period > 0 and ((step + 1) % args.intra_period == 0)
                if use_intra:
                    codec_out = codec(pre_y, qp=qp, mode="intra", block_size=block_size)
                    pred_mode = "intra"
                else:
                    codec_out = codec(pre_y, previous=pre_prev_y, qp=qp, mode="inter", block_size=block_size)
                    pred_mode = "inter"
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
                loss_r = codec_out.entropy.rate_loss
                if use_perceptual and gamma_effective != 0.0:
                    cur_rgb = batch["cur_rgb"].to(device)
                    recon_rgb = replace_luma(cur_rgb, codec_out.reconstructed)
                    perceptual_mos = perceptual(recon_rgb).mos
                    loss_p = perceptual_loss(perceptual_mos)
                    perceptual_mos_mean = _as_float(perceptual_mos.mean())
                else:
                    loss_p = torch.zeros((), device=device)
                    perceptual_mos_mean = 0.0
                lambda_rate = resolve_lambda_rate(args)
                loss = loss_f + gamma_effective * loss_p + lambda_rate * loss_r
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                step += 1
                cur_loss_total = float(loss.detach().item())
                cur_loss_f = float(loss_f.detach().item())
                cur_loss_r = float(loss_r.detach().item())
                cur_loss_p = float(loss_p.detach().item())
                cur_bpp = float(codec_out.entropy.bpp.detach().mean().item())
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
                        "gamma_target": float(args.gamma),
                        "gamma_effective": float(gamma_effective),
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "loss_total": _as_float(loss),
                        "loss_fidelity": _as_float(loss_f),
                        "loss_rate": _as_float(loss_r),
                        "loss_perceptual": _as_float(loss_p),
                        "perceptual_mos_mean": float(perceptual_mos_mean),
                        "dpp_pre_mean": _as_float(pre_y.detach().mean()),
                        "dpp_src_mean": _as_float(cur_y.detach().mean()),
                        "dpp_pre_minus_src_mean": _as_float((pre_y.detach() - cur_y.detach()).mean()),
                        "dpp_pre_minus_src_abs_mean": _as_float(pre_delta_abs),
                        "pre_y_abs_diff_mean": _as_float(pre_delta_abs),
                        "pre_y_abs_diff_u8_mean": _as_float(pre_delta_abs * 255.0),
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
                    )
                    val_count += 1
                    val_record = {
                        "type": "val",
                        "val_id": int(val_count),
                        "step": int(step),
                        "lambda_rate": float(val_lambda),
                        "motion_block_size": int(args.val_block_size),
                        "gamma_target": float(args.gamma),
                        "gamma_effective": float(val_gamma),
                        "loss_total": float(metrics["loss_total"]),
                        "loss_fidelity": float(metrics["loss_fidelity"]),
                        "loss_rate": float(metrics["loss_rate"]),
                        "loss_perceptual": float(metrics["loss_perceptual"]),
                        "pre_y_abs_diff_mean": float(metrics["pre_y_abs_diff_mean"]),
                        "pre_y_abs_diff_u8_mean": float(metrics["pre_y_abs_diff_u8_mean"]),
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
    finally:
        log_fp.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "entropy": codec.entropy.state_dict(),
        "residual_mode": args.residual_mode,
        "residual_strength": args.residual_strength,
        "intra_period": args.intra_period,
        "preprocessor": preprocessor.state_dict(),
    }
    torch.save(checkpoint, args.output)


if __name__ == "__main__":
    main()
