from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import _build_logger, _load_codec_from_checkpoint
from eval_virtual_codec_dpp_local_direction import _safe_spearman, build_vimeo_pairs
from eval_virtual_codec_external_motion_injection import (
    _codec_stats_for_residual,
    _encode_inter_worker,
    _extract_x264_motion_vectors,
    _load_gray_tensor,
    _mean_abs_gap,
    _mean_abs_log_gap,
    _motion_vectors_to_grid,
    _predict_from_block_field_bilinear,
)
from eval_virtual_codec_inter_cost_probe import _stream_distance_and_predict
from eval_x264_vc_motion_alignment import _angular_error_map, _epe_map, _vector_corr


def _field_from_weights(weights: torch.Tensor, offsets: torch.Tensor, grid_h: int, grid_w: int) -> np.ndarray:
    exp_offsets = (weights.unsqueeze(-1) * offsets.view(1, offsets.shape[0], 1, 2)).sum(dim=1)
    return exp_offsets[0].reshape(grid_h, grid_w, 2).detach().cpu().numpy().astype(np.float32)


def _field_metrics(vc_field: np.ndarray, x264_field: np.ndarray) -> dict[str, float | None]:
    epe = _epe_map(vc_field, x264_field)
    ang, valid = _angular_error_map(vc_field, x264_field)
    return {
        "field_rho": _vector_corr(vc_field, x264_field),
        "field_mae": float(np.mean(np.abs(vc_field - x264_field))),
        "epe_mean": float(np.mean(epe)),
        "angular_deg_mean": None if not np.any(valid) else float(np.degrees(np.nanmean(ang))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MAE/SATD and integer/subpel predictor combinations against x264.")
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_satd_subpel_probe"))
    parser.add_argument("--output-prefix", type=str, default="satd_subpel_probe")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--quality-mode", type=str, choices=["crf", "qp"], default="qp")
    parser.add_argument("--quality-value", type=int, default=18)
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    bit_dir = args.work_dir / "bitstreams"
    bit_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    if args.max_pairs > 0:
        pairs = pairs[: int(args.max_pairs)]
    log(f"pairs={len(pairs)} quality={args.quality_mode}{args.quality_value} qp={args.qp} block={args.block_size}")

    bitstreams: dict[int, Path] = {}
    x264_bpp: dict[int, float] = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {
            ex.submit(
                _encode_inter_worker,
                idx=i,
                cur_path=str(cur),
                ref_path=str(prev),
                ffmpeg_bin=args.ffmpeg_bin,
                quality_mode=args.quality_mode,
                quality_value=int(args.quality_value),
                preset=args.preset,
                out_dir=str(bit_dir),
            ): i
            for i, (prev, cur) in enumerate(pairs)
        }
        done = 0
        for fut in as_completed(futs):
            idx, out_path, _size_i, size_p = fut.result()
            bitstreams[idx] = Path(out_path)
            prev, cur = pairs[idx]
            from PIL import Image

            w, h = Image.open(cur).size
            x264_bpp[idx] = float(size_p * 8.0 / (w * h))
            done += 1
            if done == 1 or done % 10 == 0 or done == len(futs):
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (len(futs) - done)
                log(f"encode {done}/{len(futs)} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    codec = VirtualCodec(block_size=args.block_size, block_sizes=(args.block_size,)).to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)
    log(f"vc search_radius={int(codec.motion.search_radius)}")

    configs = [
        ("mae_integer", {"cost_mode": "mae", "predictor": "integer"}),
        ("mae_subpel", {"cost_mode": "mae", "predictor": "subpel"}),
        ("satd_integer", {"cost_mode": "satd", "predictor": "integer"}),
        ("satd_subpel", {"cost_mode": "satd", "predictor": "subpel"}),
    ]
    rows: list[dict[str, object]] = []
    by_config: dict[str, list[dict[str, object]]] = {name: [] for name, _ in configs}

    for idx, (prev_path, cur_path) in enumerate(pairs):
        prev = _load_gray_tensor(prev_path, device=device)
        cur = _load_gray_tensor(cur_path, device=device)
        width, height, mvs = _extract_x264_motion_vectors(bitstreams[idx])
        x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
        grid_h, grid_w = x264_field.shape[:2]

        for name, cfg in configs:
            with torch.no_grad():
                motion_out, aux = _stream_distance_and_predict(
                    codec=codec,
                    current=cur,
                    reference=prev,
                    qp=args.qp,
                    cost_mode=str(cfg["cost_mode"]),
                )
                weights = aux["weights"]
                offsets = motion_out.offsets.to(device=weights.device, dtype=weights.dtype)
                exp_field = _field_from_weights(weights, offsets, grid_h=grid_h, grid_w=grid_w)
                if cfg["predictor"] == "integer":
                    predicted = motion_out.predicted
                elif cfg["predictor"] == "subpel":
                    predicted = _predict_from_block_field_bilinear(prev, exp_field, block=args.block_size)
                else:
                    raise ValueError(f"unsupported predictor={cfg['predictor']}")
                stats = _codec_stats_for_residual(codec, predicted=predicted, current=cur, qp=args.qp)
                fm = _field_metrics(exp_field, x264_field)
            row = {
                "config": name,
                "index": idx,
                "x264_bpp": x264_bpp[idx],
                "coeff_bpp": stats["coeff_bpp"],
                "residual_abs_mean": stats["residual_abs_mean"],
                "q_hf_abs_mean": stats["q_hf_abs_mean"],
                "coeff_abs_mean": stats["coeff_abs_mean"],
                "field_rho": fm["field_rho"],
                "field_mae": fm["field_mae"],
                "epe_mean": fm["epe_mean"],
                "angular_deg_mean": fm["angular_deg_mean"],
            }
            rows.append(row)
            by_config[name].append(row)

    summary = {"settings": {
        "source_list": str(args.source_list),
        "resume_entropy": str(args.resume_entropy),
        "work_dir": str(args.work_dir),
        "output_prefix": args.output_prefix,
        "quality_mode": args.quality_mode,
        "quality_value": int(args.quality_value),
        "preset": args.preset,
        "qp": int(args.qp),
        "block_size": int(args.block_size),
        "workers": int(args.workers),
        "max_pairs": int(args.max_pairs),
    }, "configs": {}}

    for name, cfg_rows in by_config.items():
        x_vals = [float(r["x264_bpp"]) for r in cfg_rows]
        bpp_vals = [float(r["coeff_bpp"]) for r in cfg_rows]
        summary["configs"][name] = {
            "x264_bpp_mean": float(np.mean(x_vals)),
            "coeff_bpp_mean": float(np.mean(bpp_vals)),
            "rho_bpp_vs_x264": _safe_spearman(bpp_vals, x_vals),
            "mean_abs_gap": _mean_abs_gap(bpp_vals, x_vals),
            "mean_abs_log_gap": _mean_abs_log_gap(bpp_vals, x_vals),
            "residual_abs_mean": float(np.mean([float(r["residual_abs_mean"]) for r in cfg_rows])),
            "q_hf_abs_mean": float(np.mean([float(r["q_hf_abs_mean"]) for r in cfg_rows])),
            "coeff_abs_mean": float(np.mean([float(r["coeff_abs_mean"]) for r in cfg_rows])),
            "field_rho_mean": float(np.mean([float(r["field_rho"]) for r in cfg_rows if r["field_rho"] is not None])),
            "field_mae_mean": float(np.mean([float(r["field_mae"]) for r in cfg_rows])),
            "epe_mean": float(np.mean([float(r["epe_mean"]) for r in cfg_rows])),
            "angular_deg_mean": float(np.mean([float(r["angular_deg_mean"]) for r in cfg_rows if r["angular_deg_mean"] is not None])),
        }
        log(
            f"{name} field_rho={summary['configs'][name]['field_rho_mean']:.4f} "
            f"field_mae={summary['configs'][name]['field_mae_mean']:.4f} "
            f"rho_bpp={summary['configs'][name]['rho_bpp_vs_x264']}"
        )

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
