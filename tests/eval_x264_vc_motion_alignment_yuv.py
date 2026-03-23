from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_entropy_x264mv_calibration import (
    _choose_pair_indices,
    _encode_pair_from_yuv_worker,
    _frame_count,
    _load_y_tensor_from_frame_bytes,
    _parse_fps_from_name,
    _read_frame_bytes,
)
from eval_virtual_codec_correlation import _build_logger
from eval_x264_vc_motion_alignment import (
    _angular_error_map,
    _config_specs,
    _epe_map,
    _extract_x264_motion_vectors,
    _field_stats,
    _motion_vectors_to_grid,
    _safe_spearman,
    _vc_motion_fields,
)


@dataclass(slots=True)
class PairSpec:
    sequence: str
    yuv_path: Path
    fps: int
    ref_idx: int
    cur_idx: int
    qp: int


def _default_yuvs() -> list[str]:
    return [
        "crowd_run_1080p50.yuv",
        "blue_sky_1080p25.yuv",
        "ducks_take_off_1080p50.yuv",
        "old_town_cross_1080p50.yuv",
        "riverbed_1080p25.yuv",
        "rush_hour_1080p25.yuv",
    ]


def _build_specs(
    *,
    ori_dir: Path,
    width: int,
    height: int,
    yuvs: list[str],
    qps: list[int],
    pairs_per_seq: int,
) -> list[PairSpec]:
    specs: list[PairSpec] = []
    for name in yuvs:
        yuv = ori_dir / name
        if not yuv.exists():
            raise FileNotFoundError(yuv)
        fps = _parse_fps_from_name(yuv)
        num_frames = _frame_count(yuv, width, height)
        indices = _choose_pair_indices(num_frames, pairs_per_seq, start=max(1, num_frames // 5), end=num_frames - 1)
        for idx in indices:
            for qp in qps:
                specs.append(PairSpec(name, yuv, fps, idx - 1, idx, qp))
    return specs


def _select_configs(names: list[str] | None) -> list[tuple[str, dict[str, object]]]:
    configs = _config_specs()
    if not names:
        selected = {"current_default", "l1_integer", "satd_integer", "satd_subpel"}
        return [cfg for cfg in configs if cfg[0] in selected]
    wanted = set(names)
    out = [cfg for cfg in configs if cfg[0] in wanted]
    missing = sorted(wanted - {name for name, _ in out})
    if missing:
        raise ValueError(f"unknown config(s): {missing}")
    return out


def _mean_or_none(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return None
    return float(np.mean(clean))


def main() -> None:
    parser = argparse.ArgumentParser(description="YUV-native x264 vs VC motion alignment sweep across multiple sequences and QPs.")
    parser.add_argument("--ori-dir", type=Path, default=Path("ori"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--yuvs", nargs="*", default=_default_yuvs())
    parser.add_argument("--qps", nargs="+", type=int, default=[18, 26, 34, 42])
    parser.add_argument("--pairs-per-seq", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--configs", nargs="*", default=None)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--ffprobe-bin", type=str, default="ffprobe")
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/x264_vc_motion_alignment_yuv"))
    parser.add_argument("--output-prefix", type=str, default="motion_align_yuv")
    parser.add_argument("--yuv-limited-range", action="store_true", default=True)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    bit_dir = args.work_dir / "bitstreams"
    bit_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    specs = _build_specs(
        ori_dir=args.ori_dir,
        width=int(args.width),
        height=int(args.height),
        yuvs=list(args.yuvs),
        qps=list(args.qps),
        pairs_per_seq=int(args.pairs_per_seq),
    )
    configs = _select_configs(list(args.configs) if args.configs else None)
    log(f"samples={len(specs)} sequences={len(args.yuvs)} qps={list(args.qps)} configs={[name for name, _ in configs]}")

    jobs = []
    for spec in specs:
        jobs.append(
            dict(
                yuv_path=str(spec.yuv_path),
                width=int(args.width),
                height=int(args.height),
                fps=int(spec.fps),
                ref_idx=int(spec.ref_idx),
                cur_idx=int(spec.cur_idx),
                ffmpeg_bin=str(args.ffmpeg_bin),
                ffprobe_bin=str(args.ffprobe_bin),
                qp=int(spec.qp),
                preset=str(args.preset),
                out_dir=str(bit_dir),
            )
        )

    start = time.perf_counter()
    bitstreams: dict[tuple[str, int, int, int], Path] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {ex.submit(_encode_pair_from_yuv_worker, **job): job for job in jobs}
        done = 0
        for fut in as_completed(futs):
            yuv_path, bitstream, ref_idx, cur_idx, _ = fut.result()
            bitstreams[(Path(yuv_path).name, ref_idx, cur_idx, futs[fut]["qp"])] = Path(bitstream)
            done += 1
            if done == 1 or done % 20 == 0 or done == len(futs):
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (len(futs) - done)
                log(f"encode {done}/{len(futs)} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    rows: list[dict[str, object]] = []
    summary_configs: list[dict[str, object]] = []
    for name, cfg in configs:
        log(f"config={name}")
        codec = VirtualCodec(block_size=args.block_size, block_sizes=(args.block_size,), **cfg).to(device).eval()
        pair_rows: list[dict[str, object]] = []
        for idx, spec in enumerate(specs, start=1):
            ref_bytes = _read_frame_bytes(spec.yuv_path, spec.ref_idx, args.width, args.height)
            cur_bytes = _read_frame_bytes(spec.yuv_path, spec.cur_idx, args.width, args.height)
            prev = _load_y_tensor_from_frame_bytes(
                ref_bytes, args.width, args.height, limited_range=bool(args.yuv_limited_range)
            ).to(device)
            cur = _load_y_tensor_from_frame_bytes(
                cur_bytes, args.width, args.height, limited_range=bool(args.yuv_limited_range)
            ).to(device)
            width, height, mvs = _extract_x264_motion_vectors(
                bitstreams[(spec.sequence, spec.ref_idx, spec.cur_idx, spec.qp)]
            )
            x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
            exp_field, best_field, info = _vc_motion_fields(codec, cur, prev)
            xstats = _field_stats(x264_field)
            estats = _field_stats(exp_field)
            bstats = _field_stats(best_field)
            epe_exp = _epe_map(exp_field, x264_field)
            epe_best = _epe_map(best_field, x264_field)
            ang_exp, ang_exp_valid = _angular_error_map(exp_field, x264_field)
            ang_best, ang_best_valid = _angular_error_map(best_field, x264_field)
            row = {
                "config": name,
                "sequence": spec.sequence,
                "qp": int(spec.qp),
                "ref_idx": int(spec.ref_idx),
                "cur_idx": int(spec.cur_idx),
                "x264_mv_l1_mean": xstats["mv_l1_mean"],
                "x264_zero_frac": xstats["zero_frac"],
                "x264_roughness": xstats["roughness"],
                "vc_exp_mv_l1_mean": estats["mv_l1_mean"],
                "vc_exp_zero_frac": estats["zero_frac"],
                "vc_exp_roughness": estats["roughness"],
                "vc_best_mv_l1_mean": bstats["mv_l1_mean"],
                "vc_best_zero_frac": bstats["zero_frac"],
                "vc_best_roughness": bstats["roughness"],
                "field_mae_exp": float(np.mean(np.abs(exp_field - x264_field))),
                "field_mae_best": float(np.mean(np.abs(best_field - x264_field))),
                "field_rho_exp": _safe_spearman(exp_field.reshape(-1).tolist(), x264_field.reshape(-1).tolist()),
                "field_rho_best": _safe_spearman(best_field.reshape(-1).tolist(), x264_field.reshape(-1).tolist()),
                "epe_exp_mean": float(np.mean(epe_exp)),
                "epe_best_mean": float(np.mean(epe_best)),
                "angular_exp_deg_mean": None if not np.any(ang_exp_valid) else float(np.degrees(np.nanmean(ang_exp))),
                "angular_best_deg_mean": None if not np.any(ang_best_valid) else float(np.degrees(np.nanmean(ang_best))),
                "mean_max_prob": info["mean_max_prob"],
                "mean_entropy": info["mean_entropy"],
                "effective_support": info["effective_support"],
            }
            pair_rows.append(row)
            rows.append(row)
            if idx == 1 or idx % 40 == 0 or idx == len(specs):
                log(f"config={name} sample {idx}/{len(specs)}")

        def _vals(key: str) -> list[float]:
            return [float(r[key]) for r in pair_rows]

        summary = {
            "name": name,
            "params": cfg,
            "x264_mv_l1_mean": float(np.mean(_vals("x264_mv_l1_mean"))),
            "x264_zero_frac": float(np.mean(_vals("x264_zero_frac"))),
            "x264_roughness": float(np.mean(_vals("x264_roughness"))),
            "vc_exp_mv_l1_mean": float(np.mean(_vals("vc_exp_mv_l1_mean"))),
            "vc_exp_zero_frac": float(np.mean(_vals("vc_exp_zero_frac"))),
            "vc_exp_roughness": float(np.mean(_vals("vc_exp_roughness"))),
            "field_mae_exp_mean": float(np.mean(_vals("field_mae_exp"))),
            "field_rho_exp_mean": _mean_or_none([r["field_rho_exp"] for r in pair_rows]),
            "epe_exp_mean": float(np.mean(_vals("epe_exp_mean"))),
            "angular_exp_deg_mean": _mean_or_none([r["angular_exp_deg_mean"] for r in pair_rows]),
            "rho_mv_l1_exp_vs_x264": _safe_spearman(_vals("vc_exp_mv_l1_mean"), _vals("x264_mv_l1_mean")),
            "rho_zero_exp_vs_x264": _safe_spearman(_vals("vc_exp_zero_frac"), _vals("x264_zero_frac")),
            "rho_rough_exp_vs_x264": _safe_spearman(_vals("vc_exp_roughness"), _vals("x264_roughness")),
            "mean_max_prob": float(np.mean(_vals("mean_max_prob"))),
            "effective_support": float(np.mean(_vals("effective_support"))),
        }

        by_seq_qp: dict[str, dict[str, dict[str, float | None | int]]] = {}
        for seq in sorted({str(r["sequence"]) for r in pair_rows}):
            seq_rows = [r for r in pair_rows if str(r["sequence"]) == seq]
            by_seq_qp[seq] = {}
            for qp in sorted({int(r["qp"]) for r in seq_rows}):
                qp_rows = [r for r in seq_rows if int(r["qp"]) == qp]
                by_seq_qp[seq][str(qp)] = {
                    "count": len(qp_rows),
                    "field_rho_exp_mean": _mean_or_none([r["field_rho_exp"] for r in qp_rows]),
                    "field_mae_exp_mean": float(np.mean([float(r["field_mae_exp"]) for r in qp_rows])),
                    "epe_exp_mean": float(np.mean([float(r["epe_exp_mean"]) for r in qp_rows])),
                    "angular_exp_deg_mean": _mean_or_none([r["angular_exp_deg_mean"] for r in qp_rows]),
                    "x264_zero_frac": float(np.mean([float(r["x264_zero_frac"]) for r in qp_rows])),
                    "vc_exp_zero_frac": float(np.mean([float(r["vc_exp_zero_frac"]) for r in qp_rows])),
                    "zero_gap": abs(
                        float(np.mean([float(r["vc_exp_zero_frac"]) for r in qp_rows]))
                        - float(np.mean([float(r["x264_zero_frac"]) for r in qp_rows]))
                    ),
                    "x264_roughness": float(np.mean([float(r["x264_roughness"]) for r in qp_rows])),
                    "vc_exp_roughness": float(np.mean([float(r["vc_exp_roughness"]) for r in qp_rows])),
                    "roughness_gap": abs(
                        float(np.mean([float(r["vc_exp_roughness"]) for r in qp_rows]))
                        - float(np.mean([float(r["x264_roughness"]) for r in qp_rows]))
                    ),
                    "rho_mv_l1_exp_vs_x264": _safe_spearman(
                        [float(r["vc_exp_mv_l1_mean"]) for r in qp_rows],
                        [float(r["x264_mv_l1_mean"]) for r in qp_rows],
                    ),
                    "rho_zero_exp_vs_x264": _safe_spearman(
                        [float(r["vc_exp_zero_frac"]) for r in qp_rows],
                        [float(r["x264_zero_frac"]) for r in qp_rows],
                    ),
                    "rho_rough_exp_vs_x264": _safe_spearman(
                        [float(r["vc_exp_roughness"]) for r in qp_rows],
                        [float(r["x264_roughness"]) for r in qp_rows],
                    ),
                }
        summary["by_sequence_qp"] = by_seq_qp
        summary_configs.append(summary)

    summary_obj = {
        "settings": {
            "ori_dir": str(args.ori_dir),
            "yuvs": list(args.yuvs),
            "qps": [int(v) for v in args.qps],
            "pairs_per_seq": int(args.pairs_per_seq),
            "block_size": int(args.block_size),
            "configs": [name for name, _ in configs],
        },
        "configs": summary_configs,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary_obj, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.records.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary_obj, indent=2))


if __name__ == "__main__":
    main()
