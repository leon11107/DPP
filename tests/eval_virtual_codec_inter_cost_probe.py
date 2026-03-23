from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.motion import MotionPrediction
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_dpp_local_direction import (
    _safe_spearman,
    build_vimeo_pairs,
    generate_variant_items,
    sign_agreement,
)


@lru_cache(maxsize=None)
def _hadamard_cpu(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.kron(h, base)
    return h


def _hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _hadamard_cpu(n).to(device=device, dtype=dtype)


def _load_gray(path: Path) -> torch.Tensor:
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _config_specs() -> list[tuple[str, dict[str, object]]]:
    return [
        ("mae_default", {"cost_mode": "mae"}),
        ("mae_soft_top9", {"cost_mode": "mae", "motion_hard": False, "motion_topk": 9}),
        ("satd_default", {"cost_mode": "satd"}),
        ("satd_soft_top9", {"cost_mode": "satd", "motion_hard": False, "motion_topk": 9}),
    ]


def _stream_distance_and_predict(
    *,
    codec: VirtualCodec,
    current: torch.Tensor,
    reference: torch.Tensor,
    qp: int,
    cost_mode: str,
) -> tuple[MotionPrediction, dict[str, torch.Tensor]]:
    motion = codec.motion
    block_size = motion.block_size
    current_blocks = F.unfold(current, kernel_size=block_size, stride=block_size)
    grid_h = current.shape[-2] // block_size
    grid_w = current.shape[-1] // block_size
    offsets = motion.offsets
    offset_cost = motion.offset_cost.to(device=current.device, dtype=current.dtype)
    num_candidates = int(offsets.shape[0])
    num_blocks = int(current_blocks.shape[-1])
    b = int(current.shape[0])
    if b != 1:
        raise ValueError("probe currently expects batch_size=1")

    pad = motion.search_radius
    ref = F.pad(reference, (pad, pad, pad, pad), mode="replicate")
    distances = torch.empty((b, num_candidates, num_blocks), device=current.device, dtype=current.dtype)
    if cost_mode == "satd":
        H = _hadamard(block_size, device=current.device, dtype=current.dtype)
    else:
        H = None

    for idx, (dy, dx) in enumerate(offsets.tolist()):
        y0 = pad + int(dy)
        x0 = pad + int(dx)
        shifted = ref[:, :, y0 : y0 + current.shape[-2], x0 : x0 + current.shape[-1]]
        cand = F.unfold(shifted, kernel_size=block_size, stride=block_size)
        diff = current_blocks - cand
        if cost_mode == "mae":
            dist = diff.abs().mean(dim=1)
        elif cost_mode == "satd":
            diff_blocks = diff.transpose(1, 2).reshape(b, num_blocks, block_size, block_size)
            coeff = H @ diff_blocks @ H.t()
            dist = coeff.abs().mean(dim=(2, 3))
        else:
            raise ValueError(f"unsupported cost_mode={cost_mode}")
        distances[:, idx, :] = dist

    distances = distances + motion.motion_bias * offset_cost.view(1, -1, 1)
    distances = motion._apply_spatial_consistency(
        distances=distances,
        current_blocks=current_blocks,
        grid_h=grid_h,
        grid_w=grid_w,
    )
    probs = motion._topk_probs(distances, topk=motion.topk)
    if motion.hard:
        hard_idx = probs.argmax(dim=1, keepdim=True)
        hard = torch.zeros_like(probs).scatter_(1, hard_idx, 1.0)
        soft_topk = motion.topk if motion.topk > 0 else motion.adaptive_soft_topk
        soft_probs = motion._topk_probs(distances, topk=soft_topk)
        gate = motion._low_texture_gate(current_blocks=current_blocks, grid_h=grid_h, grid_w=grid_w)
        hard_st = hard + probs - probs.detach()
        weights = (1.0 - gate) * hard_st + gate * soft_probs
    else:
        weights = probs

    predicted_blocks = torch.zeros_like(current_blocks)
    for idx, (dy, dx) in enumerate(offsets.tolist()):
        y0 = pad + int(dy)
        x0 = pad + int(dx)
        shifted = ref[:, :, y0 : y0 + current.shape[-2], x0 : x0 + current.shape[-1]]
        cand = F.unfold(shifted, kernel_size=block_size, stride=block_size)
        predicted_blocks = predicted_blocks + weights[:, idx, :].unsqueeze(1) * cand
    predicted = F.fold(
        predicted_blocks,
        output_size=current.shape[-2:],
        kernel_size=block_size,
        stride=block_size,
    )
    residual = current - predicted
    motion_out = MotionPrediction(predicted=predicted, residual=residual, probs=probs, offsets=offsets)
    stats = {
        "distances": distances,
        "weights": weights,
    }
    return motion_out, stats


def _collect_stats(
    *,
    codec: VirtualCodec,
    items: list,
    qp: int,
    batch_size: int,
    device: torch.device,
    cost_mode: str,
) -> dict[int, dict[str, float]]:
    cur = torch.stack([_load_gray(item.image_path) for item in items], dim=0)
    ref = torch.stack([_load_gray(item.reference_path) for item in items], dim=0)
    loader = DataLoader(TensorDataset(cur, ref), batch_size=batch_size, shuffle=False, num_workers=0)
    rows: dict[int, dict[str, float]] = {}
    offset = 0
    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for batch, refs in loader:
            batch = batch.to(device)
            refs = refs.to(device)
            if batch.shape[0] != 1:
                raise ValueError("use batch_size=1 for inter cost probe")
            motion_out, aux = _stream_distance_and_predict(
                codec=codec,
                current=batch,
                reference=refs,
                qp=qp,
                cost_mode=cost_mode,
            )
            transform = codec.transform(motion_out.residual, qp=qp)
            entropy = codec.entropy(transform.quantized_subbands)
            probs = motion_out.probs.detach()
            offsets = motion_out.offsets.to(device=probs.device, dtype=probs.dtype)
            max_prob = probs.max(dim=1).values.mean(dim=1)
            entropy_prob = -(probs.clamp_min(1e-9) * probs.clamp_min(1e-9).log()).sum(dim=1).mean(dim=1)
            eff_support = entropy_prob.exp()
            top2 = probs.topk(k=min(2, probs.shape[1]), dim=1).values
            if top2.shape[1] >= 2:
                top1_margin = (top2[:, 0] - top2[:, 1]).mean(dim=1)
            else:
                top1_margin = top2[:, 0].mean(dim=1)
            support_1e3 = (probs > 1e-3).float().sum(dim=1).mean(dim=1)
            exp_offsets = (probs.unsqueeze(-1) * offsets.view(1, offsets.shape[0], 1, 2)).sum(dim=1)
            mv_expected_l1 = exp_offsets.abs().sum(dim=-1).mean(dim=1)
            best_idx = probs.argmax(dim=1)
            best_offsets = offsets[best_idx]
            zero_mv_frac = (best_offsets.abs().sum(dim=-1) == 0).float().mean(dim=1)
            qhf_abs_mean = transform.quantized_subbands[:, 1:, :, :].abs().mean(dim=(1, 2, 3))
            residual_abs_mean = motion_out.residual.abs().mean(dim=(1, 2, 3))

            for i in range(batch.shape[0]):
                item = items[offset + i]
                rows[int(item.index)] = {
                    "coeff_bpp": float(entropy.bpp[i].cpu().item()),
                    "q_hf_abs_mean": float(qhf_abs_mean[i].cpu().item()),
                    "residual_abs_mean": float(residual_abs_mean[i].cpu().item()),
                    "mean_max_prob": float(max_prob[i].cpu().item()),
                    "mean_entropy": float(entropy_prob[i].cpu().item()),
                    "effective_support": float(eff_support[i].cpu().item()),
                    "top1_margin": float(top1_margin[i].cpu().item()),
                    "support_gt_1e3": float(support_1e3[i].cpu().item()),
                    "mv_expected_l1": float(mv_expected_l1[i].cpu().item()),
                    "zero_mv_frac": float(zero_mv_frac[i].cpu().item()),
                }
            offset += batch.shape[0]
    return rows


def _summary(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    sign = sign_agreement(xs, ys)
    return {
        "rho": _safe_spearman(xs, ys),
        "sign_agreement": float(sign["agreement"]),
        "sign_count": int(sign["count"]),
        "mean_feature": float(np.mean(xs)),
        "mean_target": float(np.mean(ys)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare MAE vs SATD inter matching cost around a real open-book checkpoint."
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_inter_cost_probe"))
    parser.add_argument("--output-prefix", type=str, default="inter_cost_probe")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=8)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    if args.max_pairs > 0:
        pairs = pairs[: int(args.max_pairs)]
    log(f"using pairs: {len(pairs)}")

    strengths = [float(v) for v in args.strengths]
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=strengths,
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    x264_by_strength: dict[float, dict[int, float]] = {}
    for strength, items in variant_items.items():
        log(f"x264 encode strength={strength:g}")
        inter_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_inter_s{strength:g}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        x264_by_strength[strength] = {
            int(item.index): float(
                inter_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }

    config_results: list[dict[str, object]] = []
    csv_rows: list[dict[str, object]] = []
    feature_keys = (
        "coeff_bpp",
        "q_hf_abs_mean",
        "residual_abs_mean",
        "mean_max_prob",
        "mean_entropy",
        "effective_support",
        "top1_margin",
        "mv_expected_l1",
        "zero_mv_frac",
    )
    for name, cfg in _config_specs():
        log(f"probe config={name}")
        cost_mode = str(cfg.get("cost_mode", "mae"))
        codec = VirtualCodec(
            block_size=args.block_size,
            block_sizes=(args.block_size,),
            motion_hard=bool(cfg.get("motion_hard", True)),
            motion_topk=int(cfg.get("motion_topk", 0)),
        ).to(device).eval()
        _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

        stats_by_strength: dict[float, dict[int, dict[str, float]]] = {}
        for strength, items in variant_items.items():
            stats_by_strength[strength] = _collect_stats(
                codec=codec,
                items=items,
                qp=args.qp,
                batch_size=args.batch_size,
                device=device,
                cost_mode=cost_mode,
            )

        base_strength = strengths[0]
        base_stats = stats_by_strength[base_strength]
        idxs = sorted(base_stats.keys())
        identity = {
            key: float(np.mean([base_stats[idx][key] for idx in idxs])) for key in feature_keys
        }

        deltas: dict[str, dict[str, float | None]] = {}
        for strength in strengths[1:]:
            target = [x264_by_strength[strength][idx] - x264_by_strength[base_strength][idx] for idx in idxs]
            for key in feature_keys:
                xs = [stats_by_strength[strength][idx][key] - base_stats[idx][key] for idx in idxs]
                row = _summary(xs, target)
                row["mean_abs_diff"] = float(np.mean(list(diff_by_strength[strength].values())))
                deltas[f"s{strength:g}_{key}"] = row
                csv_rows.append({"config": name, "strength": float(strength), "feature": key, **row})

        aggregate = {}
        for key in feature_keys:
            rhos = [
                deltas[f"s{strength:g}_{key}"]["rho"]
                for strength in strengths[1:]
                if deltas[f"s{strength:g}_{key}"]["rho"] is not None
            ]
            aggregate[key] = {"mean_strength_rho": None if not rhos else float(np.mean(rhos))}

        config_results.append(
            {
                "name": name,
                "params": cfg,
                "identity": identity,
                "aggregate": aggregate,
                "per_strength": deltas,
            }
        )
        log(
            f"config={name} coeff={identity['coeff_bpp']:.4f} qhf={identity['q_hf_abs_mean']:.4f} "
            f"maxp={identity['mean_max_prob']:.4f} eff={identity['effective_support']:.2f} "
            f"rho_coeff={aggregate['coeff_bpp']['mean_strength_rho']} "
            f"rho_qhf={aggregate['q_hf_abs_mean']['mean_strength_rho']}"
        )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": strengths,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "block_size": int(args.block_size),
            "max_pairs": int(args.max_pairs),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "configs": config_results,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
