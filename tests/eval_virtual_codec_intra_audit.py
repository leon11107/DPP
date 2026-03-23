from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_decision_proxy import _collect_mode_bs_stats
from eval_virtual_codec_dpp_local_direction import (
    build_vimeo_pairs,
    generate_variant_items,
    _safe_spearman,
    sign_agreement,
)


def _valid_intra_offset_stats(block_size: int, search_radius: int = 12) -> dict[str, object]:
    codec = VirtualCodec(block_size=8, block_sizes=(8, block_size) if block_size != 8 else (8,))
    predictor = codec.motion_predictors[str(block_size)]
    offsets = predictor.intra_offsets
    dy = offsets[:, 0]
    dx = offsets[:, 1]
    valid = ((dy < 0) | ((dy == 0) & (dx < 0)))
    return {
        "block_size": int(block_size),
        "search_radius": int(search_radius),
        "num_offsets": int(offsets.shape[0]),
        "num_valid": int(valid.sum().item()),
        "offsets": offsets.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit VirtualCodec intra path. Designed to expose the pathological bs=16 "
            "intra branch and compare x264 mode gap with VC-predicted mode gap."
        )
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_intra_audit"))
    parser.add_argument("--output-prefix", type=str, default="intra_audit")
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    block_sizes = [int(bs) for bs in args.block_sizes]
    offset_stats = [_valid_intra_offset_stats(bs) for bs in block_sizes]
    for row in offset_stats:
        log(
            f"intra_offsets bs={row['block_size']} total={row['num_offsets']} valid={row['num_valid']}"
        )

    pairs = build_vimeo_pairs(args.source_list)
    variant_items, _ = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=[0.0],
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )
    items = variant_items[0.0]

    log("x264 encode inter/intra for identity baseline")
    inter_bytes = compute_x264_bytes(
        items=items,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        crf=args.crf,
        preset="veryslow",
        workers=max(1, int(args.workers)),
        bitstream_dir=args.work_dir / "x264_inter",
        keep_bitstreams=False,
        vc_mode="inter",
        log=log,
    )
    intra_bytes = compute_x264_bytes(
        items=items,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        crf=args.crf,
        preset="veryslow",
        workers=max(1, int(args.workers)),
        bitstream_dir=args.work_dir / "x264_intra",
        keep_bitstreams=False,
        vc_mode="intra",
        log=log,
    )
    x264_gap: dict[int, float] = {}
    for item in items:
        width, height = _encoded_frame_shape(item.image_path)
        denom = width * height
        x264_gap[int(item.index)] = float(intra_bytes[int(item.index)] * 8.0 / denom - inter_bytes[int(item.index)] * 8.0 / denom)

    codec = VirtualCodec(block_size=8, block_sizes=tuple(sorted(set(block_sizes)))).to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)
    per_mode_bs: dict[str, dict[int, dict[int, dict[str, float]]]] = {"inter": {}, "intra": {}}
    for mode in ("inter", "intra"):
        for bs in block_sizes:
            log(f"collect vc stats mode={mode} bs={bs}")
            per_mode_bs[mode][bs] = _collect_mode_bs_stats(
                codec=codec,
                items=items,
                qp=args.qp,
                device=device,
                mode=mode,
                block_size=bs,
            )

    intra_branch_rows: list[dict[str, object]] = []
    for bs in block_sizes:
        rows = list(per_mode_bs["intra"][bs].values())
        intra_branch_rows.append(
            {
                "block_size": int(bs),
                "residual_abs_mean_mean": float(np.mean([row["residual_abs_mean"] for row in rows])),
                "residual_abs_mean_min": float(np.min([row["residual_abs_mean"] for row in rows])),
                "residual_abs_mean_max": float(np.max([row["residual_abs_mean"] for row in rows])),
                "coeff_bpp_mean": float(np.mean([row["coeff_bpp"] for row in rows])),
                "coeff_bpp_min": float(np.min([row["coeff_bpp"] for row in rows])),
                "coeff_bpp_max": float(np.max([row["coeff_bpp"] for row in rows])),
            }
        )
        log(
            f"intra bs={bs} res_mean={intra_branch_rows[-1]['residual_abs_mean_mean']:.6f} "
            f"bpp_mean={intra_branch_rows[-1]['coeff_bpp_mean']:.6f}"
        )

    mode_gap_rows: list[dict[str, object]] = []
    index_list = sorted(x264_gap.keys())
    allowed_sets = []
    allowed_sets.append(tuple(block_sizes))
    no16 = tuple(bs for bs in block_sizes if bs != 16)
    if len(no16) > 0 and no16 not in allowed_sets:
        allowed_sets.append(no16)
    if 8 in block_sizes and (8,) not in allowed_sets:
        allowed_sets.append((8,))
    for allowed in allowed_sets:
        if len(allowed) == 0:
            continue
        pred_gap = []
        target_gap = [x264_gap[idx] for idx in index_list]
        for idx in index_list:
            inter = min(per_mode_bs["inter"][bs][idx]["coeff_bpp"] for bs in allowed)
            intra = min(per_mode_bs["intra"][bs][idx]["coeff_bpp"] for bs in allowed)
            pred_gap.append(float(intra - inter))
        sign = sign_agreement(pred_gap, target_gap)
        row = {
            "allowed_block_sizes": ",".join(str(v) for v in allowed),
            "mean_pred_gap": float(np.mean(pred_gap)),
            "mean_x264_gap": float(np.mean(target_gap)),
            "rho_pred_vs_x264": _safe_spearman(pred_gap, target_gap),
            "sign_agreement": float(sign["agreement"]),
            "sign_count": int(sign["count"]),
        }
        mode_gap_rows.append(row)
        log(
            f"mode_gap allowed={row['allowed_block_sizes']} rho={row['rho_pred_vs_x264']} "
            f"sign={row['sign_agreement']}"
        )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "block_sizes": block_sizes,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
        },
        "intra_offset_stats": offset_stats,
        "intra_branch_stats": intra_branch_rows,
        "mode_gap_compare": mode_gap_rows,
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.mode_gap.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mode_gap_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mode_gap_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
