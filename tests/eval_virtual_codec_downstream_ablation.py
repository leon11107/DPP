from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import subprocess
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
    _extract_x264_motion_bundle,
    _extract_x264_motion_vectors,
    _load_gray_tensor,
    _motion_vectors_to_grid,
    _predict_from_block_field_bilinear,
)


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _encode_inter_worker(
    *,
    idx: int,
    cur_path: str,
    ref_path: str,
    ffmpeg_bin: str,
    quality_mode: str,
    quality_value: int,
    preset: str,
    out_dir: str,
    refs: int = 1,
    weightp: int = 0,
    no_deblock: bool = False,
) -> tuple[int, str, int]:
    out_path = Path(out_dir) / f"{idx:06d}.h264"
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ref_path,
        "-i",
        cur_path,
        "-filter_complex",
        (
            "[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[ref];"
            "[1:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[cur];"
            "[ref][cur]concat=n=2:v=1:a=0[v]"
        ),
        "-map",
        "[v]",
        "-frames:v",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        f"-{quality_mode}",
        str(quality_value),
        "-g",
        "999",
        "-keyint_min",
        "999",
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-refs",
        str(int(refs)),
        "-x264-params",
        ":".join(
            [
                "mixed-refs=0",
                f"weightp={int(weightp)}",
                *(["no-deblock=1"] if no_deblock else []),
            ]
        ),
        "-f",
        "h264",
        str(out_path),
    ]
    _run(cmd)
    probe = subprocess.run(
        [
            "ffprobe",
            "-hide_banner",
            "-loglevel",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_size",
            "-of",
            "csv=p=0",
            str(out_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    sizes = [int(line.strip().split(",")[0]) for line in probe.stdout.splitlines() if line.strip()]
    if len(sizes) < 2:
        raise RuntimeError(f"expected 2 frame sizes in {out_path}, got {sizes}")
    return idx, str(out_path), sizes[1]


def _feature_dict(transform, entropy, residual: torch.Tensor) -> dict[str, float]:
    q = transform.quantized_subbands
    q_abs = q.abs()
    hf = q[:, 1:, :, :]
    hf_abs = hf.abs()
    return {
        "entropy_bpp": float(entropy.bpp.mean().detach().cpu().item()),
        "residual_abs_mean": float(residual.abs().mean().detach().cpu().item()),
        "coeff_abs_mean": float(q_abs.mean().detach().cpu().item()),
        "lf_abs_mean": float(q_abs[:, :1].mean().detach().cpu().item()),
        "q_hf_abs_mean": float(hf_abs.mean().detach().cpu().item()),
        "q_nonzero_ratio": float((q_abs > 0).float().mean().detach().cpu().item()),
        "q_hf_nonzero_ratio": float((hf_abs > 0).float().mean().detach().cpu().item()),
        "q_ge2_ratio": float((q_abs >= 2).float().mean().detach().cpu().item()),
        "q_hf_ge2_ratio": float((hf_abs >= 2).float().mean().detach().cpu().item()),
    }


def _fit_log_linear_loocv(rows: list[dict[str, float]], feature_names: tuple[str, ...], target_name: str = "x264_bpp") -> dict[str, float | list[str]]:
    eps = 1e-9
    y = np.array([float(r[target_name]) for r in rows], dtype=np.float64)
    X = np.stack(
        [np.log(np.clip(np.array([float(r[name]) for r in rows], dtype=np.float64), eps, None)) for name in feature_names],
        axis=1,
    )
    preds = np.zeros_like(y)
    n = len(rows)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xt = X[mask]
        yt = np.log(np.clip(y[mask], eps, None))
        A = np.concatenate([np.ones((Xt.shape[0], 1), dtype=np.float64), Xt], axis=1)
        coef, *_ = np.linalg.lstsq(A, yt, rcond=None)
        xi = np.concatenate([[1.0], X[i]])
        preds[i] = float(np.exp(xi @ coef))
    mean_abs_gap = float(np.mean(np.abs(preds - y)))
    mean_abs_log_gap = float(np.mean(np.abs(np.log(np.clip(preds, eps, None)) - np.log(np.clip(y, eps, None)))))
    rho = _safe_spearman(preds.tolist(), y.tolist())
    return {
        "features": list(feature_names),
        "rho": rho,
        "mean_abs_gap": mean_abs_gap,
        "mean_abs_log_gap": mean_abs_log_gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate downstream transform/entropy features under x264-MV + subpel injection.")
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_downstream_ablation"))
    parser.add_argument("--output-prefix", type=str, default="downstream_ablation")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--quality-mode", type=str, choices=["crf", "qp"], default="qp")
    parser.add_argument("--quality-value", type=int, default=18)
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--refs", type=int, default=1)
    parser.add_argument("--weightp", type=int, default=0)
    parser.add_argument("--no-deblock", action="store_true")
    parser.add_argument("--use-decoded-ref", action="store_true")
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
                refs=int(args.refs),
                weightp=int(args.weightp),
                no_deblock=bool(args.no_deblock),
            ): i
            for i, (prev, cur) in enumerate(pairs)
        }
        done = 0
        for fut in as_completed(futs):
            idx, out_path, size_p = fut.result()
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
    search_radius = int(codec.motion.search_radius)
    log(f"vc search_radius={search_radius}")

    rows: list[dict[str, float]] = []
    for idx, (prev_path, cur_path) in enumerate(pairs):
        prev = _load_gray_tensor(prev_path, device=device)
        cur = _load_gray_tensor(cur_path, device=device)
        width, height, mvs, prev_decoded_y, _cur_decoded_y = _extract_x264_motion_bundle(bitstreams[idx])
        x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
        x264_field = np.clip(x264_field, -float(search_radius), float(search_radius)).astype(np.float32)
        if args.use_decoded_ref:
            prev_ref = (
                torch.from_numpy(prev_decoded_y.astype(np.float32) / 255.0)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device=device)
            )
        else:
            prev_ref = prev
        with torch.no_grad():
            predicted = _predict_from_block_field_bilinear(prev_ref, x264_field, block=args.block_size)
            residual = cur - predicted
            transform = codec.transform(residual, qp=args.qp)
            entropy = codec.entropy(transform.quantized_subbands)
        row = {"index": float(idx), "x264_bpp": float(x264_bpp[idx])}
        row.update(_feature_dict(transform=transform, entropy=entropy, residual=residual))
        rows.append(row)

    feature_names = [k for k in rows[0].keys() if k not in {"index", "x264_bpp"}]
    single_feature = []
    for name in feature_names:
        vals = [float(r[name]) for r in rows]
        single_feature.append(
            {
                "feature": name,
                "rho": _safe_spearman(vals, [float(r["x264_bpp"]) for r in rows]),
                "mean_feature": float(np.mean(vals)),
            }
        )
    single_feature = sorted(single_feature, key=lambda r: (-(abs(float(r["rho"])) if r["rho"] is not None else -1), r["feature"]))

    fit_candidates = []
    candidate_features = [
        "entropy_bpp",
        "residual_abs_mean",
        "coeff_abs_mean",
        "q_hf_abs_mean",
        "q_nonzero_ratio",
        "q_hf_nonzero_ratio",
        "q_ge2_ratio",
        "q_hf_ge2_ratio",
    ]
    for n in (1, 2):
        for combo in itertools.combinations(candidate_features, n):
            fit_candidates.append(_fit_log_linear_loocv(rows, combo))
    fit_candidates = sorted(
        fit_candidates,
        key=lambda r: (
            r["mean_abs_log_gap"],
            -(abs(float(r["rho"])) if r["rho"] is not None else -1),
            tuple(r["features"]),
        ),
    )

    summary = {
        "settings": {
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
            "search_radius": search_radius,
            "refs": int(args.refs),
            "weightp": int(args.weightp),
            "no_deblock": bool(args.no_deblock),
            "use_decoded_ref": bool(args.use_decoded_ref),
        },
        "single_feature_rank": single_feature,
        "top_loocv_fits": fit_candidates[:10],
    }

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
