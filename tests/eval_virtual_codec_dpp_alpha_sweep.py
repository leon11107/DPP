from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from dpp.virtual_codec.codec import VirtualCodec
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
    collect_vc_stats,
    generate_variant_items,
    sign_agreement,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep hybrid alpha for local DPP-rate direction without rerunning DPP training."
    )
    parser.add_argument("--source-list", type=Path, default=Path("artifacts/vimeo50_source_list.txt"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_dpp_alpha_sweep"))
    parser.add_argument("--output-prefix", type=str, default="dpp_alpha")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    log(f"loaded vimeo pairs: {len(pairs)}")
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=[float(s) for s in args.strengths],
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    x264_bpp_by_strength: dict[float, dict[int, float]] = {}
    vc_rows_by_strength: dict[float, dict[int, dict[str, float]]] = {}
    for strength, items in variant_items.items():
        log(f"x264 encode strength={strength:g}")
        x264_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_s{strength:g}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        x264_bpp_by_strength[strength] = {
            int(item.index): float(
                x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        vc_rows = collect_vc_stats(
            codec=codec,
            items=items,
            qp=args.qp,
            batch_size=args.batch_size,
            device=device,
        )
        vc_rows_by_strength[strength] = {int(row["index"]): row for row in vc_rows}

    base_strength = float(args.strengths[0])
    base_x264 = x264_bpp_by_strength[base_strength]
    base_vc = vc_rows_by_strength[base_strength]
    indices = sorted(base_x264.keys())

    results: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for alpha in [float(a) for a in args.alphas]:
        for strength in [float(s) for s in args.strengths[1:]]:
            cur_x264 = x264_bpp_by_strength[strength]
            cur_vc = vc_rows_by_strength[strength]
            x264_delta = [float(cur_x264[idx] - base_x264[idx]) for idx in indices]
            coeff_delta = [float(cur_vc[idx]["coeff_bpp"] - base_vc[idx]["coeff_bpp"]) for idx in indices]
            hybrid_delta = [
                float(
                    (cur_vc[idx]["coeff_bpp"] + alpha * cur_vc[idx]["mv_cost"])
                    - (base_vc[idx]["coeff_bpp"] + alpha * base_vc[idx]["mv_cost"])
                )
                for idx in indices
            ]
            dpp_abs = [float(diff_by_strength[strength][idx]) for idx in indices]
            coeff_sign = sign_agreement(coeff_delta, x264_delta)
            hybrid_sign = sign_agreement(hybrid_delta, x264_delta)
            row = {
                "alpha": float(alpha),
                "strength": float(strength),
                "mean_dpp_abs_diff": float(np.mean(dpp_abs)),
                "mean_x264_delta_bpp": float(np.mean(x264_delta)),
                "mean_coeff_delta_bpp": float(np.mean(coeff_delta)),
                "mean_hybrid_delta_bpp": float(np.mean(hybrid_delta)),
                "rho_coeff_delta_vs_x264": _safe_spearman(coeff_delta, x264_delta),
                "rho_hybrid_delta_vs_x264": _safe_spearman(hybrid_delta, x264_delta),
                "coeff_sign_agreement": float(coeff_sign["agreement"]),
                "coeff_sign_count": int(coeff_sign["count"]),
                "hybrid_sign_agreement": float(hybrid_sign["agreement"]),
                "hybrid_sign_count": int(hybrid_sign["count"]),
            }
            results.append(row)
            for idx, x_d, c_d, h_d in zip(indices, x264_delta, coeff_delta, hybrid_delta):
                detail_rows.append(
                    {
                        "alpha": float(alpha),
                        "strength": float(strength),
                        "index": int(idx),
                        "x264_delta_bpp": float(x_d),
                        "coeff_delta_bpp": float(c_d),
                        "hybrid_delta_bpp": float(h_d),
                    }
                )
            log(
                f"alpha={alpha:.4f} strength={strength:g} "
                f"rho_hybrid={row['rho_hybrid_delta_vs_x264']} "
                f"mean_hybrid_delta={row['mean_hybrid_delta_bpp']:+.6f}"
            )

    best_by_strength: dict[str, dict[str, object]] = {}
    for strength in [float(s) for s in args.strengths[1:]]:
        subset = [row for row in results if float(row["strength"]) == strength]
        subset.sort(
            key=lambda row: (
                abs(float(row["mean_hybrid_delta_bpp"]) - float(row["mean_x264_delta_bpp"]))
                + (1.0 if row["rho_hybrid_delta_vs_x264"] is None else 1.0 - float(row["rho_hybrid_delta_vs_x264"])),
                -999.0 if row["rho_hybrid_delta_vs_x264"] is None else -float(row["rho_hybrid_delta_vs_x264"]),
            )
        )
        best_by_strength[f"{strength:g}"] = subset[0]

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": [float(s) for s in args.strengths],
            "alphas": [float(a) for a in args.alphas],
            "qp": int(args.qp),
            "crf": int(args.crf),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "best_by_strength": best_by_strength,
        "results": results,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    detail_path = args.work_dir / f"{args.output_prefix}.detail.csv"
    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
