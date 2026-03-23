from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _load_image_tensor,
    _resolve_ffprobe,
    compute_x264_bytes,
    prepare_abc_images,
)
from dpp.virtual_codec.codec import VirtualCodec


def _safe_spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2:
        return None
    rho, _ = spearmanr(xs, ys)
    rho = float(rho)
    if np.isnan(rho):
        return None
    return rho


def collect_mode_stats(
    *,
    codec: VirtualCodec,
    items: list,
    qp: int,
    batch_size: int,
    device: torch.device,
    mode: str,
) -> list[dict[str, object]]:
    cur = torch.stack([_load_image_tensor(item.image_path) for item in items], dim=0)
    ref = torch.stack([_load_image_tensor(item.reference_path) for item in items], dim=0)
    loader = DataLoader(TensorDataset(cur, ref), batch_size=batch_size, shuffle=False, num_workers=0)
    rows: list[dict[str, object]] = []
    offset = 0
    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for batch, refs in loader:
            batch = batch.to(device)
            refs = refs.to(device)
            previous = refs if mode == "inter" else None
            out = codec(batch, previous=previous, qp=qp, mode=mode)
            q_abs = out.transform.quantized_subbands.detach().abs()
            residual_abs_mean = out.motion.residual.detach().abs().mean(dim=(1, 2, 3))
            q_zero_ratio = (q_abs < 0.5).float().mean(dim=(1, 2, 3))
            q_hf_abs_mean = q_abs[:, 1:].mean(dim=(1, 2, 3))
            bpp = out.entropy.bpp.detach()

            probs = out.motion.probs.detach()
            offsets = out.motion.offsets.detach().to(probs.device).float()
            offset_cost = offsets.abs().sum(dim=1)
            argmax_idx = probs.argmax(dim=1)
            mv_cost_argmax = offset_cost[argmax_idx].float().mean(dim=1)

            batch_size_actual = batch.shape[0]
            for i in range(batch_size_actual):
                item = items[offset + i]
                rows.append(
                    {
                        "index": int(item.index),
                        "group": item.group,
                        "virtual_bpp": float(bpp[i].cpu().item()),
                        "mv_l1_argmax_mean": float(mv_cost_argmax[i].cpu().item()),
                        "residual_abs_mean": float(residual_abs_mean[i].cpu().item()),
                        "q_zero_ratio": float(q_zero_ratio[i].cpu().item()),
                        "q_hf_abs_mean": float(q_hf_abs_mean[i].cpu().item()),
                    }
                )
            offset += batch_size_actual
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe a hybrid Virtual Codec rate proxy: coeff entropy + alpha * MV proxy."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_hybrid_rate"))
    parser.add_argument("--output-prefix", type=str, default="hybrid_rate")
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--num-per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blur-radius", type=float, default=1.5)
    parser.add_argument("--noise-sigma", type=float, default=0.08)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--x264-preset", type=str, default="veryslow")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    )
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.work_dir / "prepared"
    x264_intra_dir = args.work_dir / "x264_intra"
    x264_inter_dir = args.work_dir / "x264_inter"
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    groups = ("A_clear", "B_blur", "C_noise")

    log("prepare A/B/C images")
    items = prepare_abc_images(
        source_dir=args.source_dir,
        out_dir=prepared_dir,
        num_per_group=args.num_per_group,
        blur_radius=args.blur_radius,
        noise_sigma=args.noise_sigma,
        seed=args.seed,
        resize=None,
        vc_mode="inter",
        log=log,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    intra_x264_bytes = compute_x264_bytes(
        items=items,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        crf=args.crf,
        preset=args.x264_preset,
        workers=max(1, int(args.workers)),
        bitstream_dir=x264_intra_dir,
        keep_bitstreams=False,
        vc_mode="intra",
        log=log,
    )
    inter_x264_bytes = compute_x264_bytes(
        items=items,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        crf=args.crf,
        preset=args.x264_preset,
        workers=max(1, int(args.workers)),
        bitstream_dir=x264_inter_dir,
        keep_bitstreams=False,
        vc_mode="inter",
        log=log,
    )
    x264_intra_bpp = {
        int(item.index): float(intra_x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1]))
        for item in items
    }
    x264_inter_bpp = {
        int(item.index): float(inter_x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1]))
        for item in items
    }
    x264_group_deltas = {
        group: float(
            np.mean([x264_inter_bpp[int(item.index)] - x264_intra_bpp[int(item.index)] for item in items if item.group == group])
        )
        for group in groups
    }

    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)
    intra_rows = collect_mode_stats(
        codec=codec,
        items=items,
        qp=args.qp,
        batch_size=args.batch_size,
        device=device,
        mode="intra",
    )
    inter_rows = collect_mode_stats(
        codec=codec,
        items=items,
        qp=args.qp,
        batch_size=args.batch_size,
        device=device,
        mode="inter",
    )
    intra_by_idx = {int(row["index"]): row for row in intra_rows}
    inter_by_idx = {int(row["index"]): row for row in inter_rows}

    results: list[dict[str, object]] = []
    log(f"start alpha sweep: {len(args.alphas)} values")
    for alpha in args.alphas:
        row: dict[str, object] = {"alpha": float(alpha)}
        hybrid_inter = []
        hybrid_intra = []
        x264_inter = []
        for item in items:
            irow = intra_by_idx[int(item.index)]
            prow = inter_by_idx[int(item.index)]
            hybrid_intra_bpp = float(irow["virtual_bpp"]) + float(alpha) * float(irow["mv_l1_argmax_mean"])
            hybrid_inter_bpp = float(prow["virtual_bpp"]) + float(alpha) * float(prow["mv_l1_argmax_mean"])
            hybrid_intra.append(hybrid_intra_bpp)
            hybrid_inter.append(hybrid_inter_bpp)
            x264_inter.append(x264_inter_bpp[int(item.index)])

        row["rho_hybrid_inter_vs_x264"] = _safe_spearman(hybrid_inter, x264_inter)
        row["rho_coeff_only_inter_vs_x264"] = _safe_spearman(
            [float(inter_by_idx[int(item.index)]["virtual_bpp"]) for item in items],
            x264_inter,
        )
        for group in groups:
            vals = [
                h_p - h_i
                for item, h_p, h_i in zip(items, hybrid_inter, hybrid_intra)
                if item.group == group
            ]
            row[f"{group}_delta_bpp"] = float(np.mean(vals))
            row[f"{group}_frac_inter_lower_bpp"] = float(np.mean([float(v < 0.0) for v in vals]))
            row[f"{group}_x264_delta_bpp"] = float(x264_group_deltas[group])
        rho_penalty = 0.0 if row["rho_hybrid_inter_vs_x264"] is None else float(1.0 - float(row["rho_hybrid_inter_vs_x264"]))
        row["heuristic_score"] = (
            4.0 * abs(float(row["B_blur_delta_bpp"]) - float(row["B_blur_x264_delta_bpp"]))
            + 1.0 * abs(float(row["A_clear_delta_bpp"]) - float(row["A_clear_x264_delta_bpp"]))
            + 1.0 * abs(float(row["C_noise_delta_bpp"]) - float(row["C_noise_x264_delta_bpp"]))
            + rho_penalty
        )
        results.append(row)
        log(
            f"alpha={float(alpha):.4f} rho={row['rho_hybrid_inter_vs_x264']} "
            f"B_blur_dbpp={float(row['B_blur_delta_bpp']):+.4f}"
        )

    results.sort(
        key=lambda row: (
            float(row["heuristic_score"]),
            -1.0 if row["rho_hybrid_inter_vs_x264"] is None else -float(row["rho_hybrid_inter_vs_x264"]),
        )
    )
    best = results[0]

    summary = {
        "settings": {
            "source_dir": str(args.source_dir),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "resume_entropy": str(args.resume_entropy),
            "num_per_group": int(args.num_per_group),
            "seed": int(args.seed),
            "blur_radius": float(args.blur_radius),
            "noise_sigma": float(args.noise_sigma),
            "qp": int(args.qp),
            "crf": int(args.crf),
            "x264_preset": args.x264_preset,
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
            "alphas": [float(a) for a in args.alphas],
        },
        "x264_group_deltas": x264_group_deltas,
        "best": best,
        "results": results,
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    log(
        f"done. best_alpha={float(best['alpha']):.4f} "
        f"rho={best['rho_hybrid_inter_vs_x264']} "
        f"B_blur_dbpp={float(best['B_blur_delta_bpp']):+.4f}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
