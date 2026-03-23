from __future__ import annotations

import argparse
import csv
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
from eval_virtual_codec_dpp_local_direction import build_vimeo_pairs
from eval_virtual_codec_external_motion_injection import (
    _encode_inter_worker,
    _extract_x264_motion_bundle,
    _load_gray_tensor,
    _motion_vectors_to_grid,
    _predict_from_block_field_bilinear,
)


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _safe_psnr(ref: torch.Tensor, pred: torch.Tensor, eps: float = 1e-12) -> float:
    mse = float(torch.mean((ref - pred) ** 2).detach().cpu().item())
    return float(-10.0 * math.log10(max(mse, eps)))


def _quant_stats(q_subbands: torch.Tensor) -> dict[str, float]:
    q_abs = q_subbands.abs()
    hf_abs = q_abs[:, 1:, :, :]
    return {
        "q_nonzero_ratio": float((q_abs > 0).float().mean().cpu().item()),
        "q_ge2_ratio": float((q_abs >= 2).float().mean().cpu().item()),
        "q_hf_nonzero_ratio": float((hf_abs > 0).float().mean().cpu().item()),
        "q_hf_ge2_ratio": float((hf_abs >= 2).float().mean().cpu().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare VC transform/quant/dequant reconstruction against x264 decoded reconstruction under x264 MV injection.")
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/transform_vs_x264_recon"))
    parser.add_argument("--output-prefix", type=str, default="transform_vs_x264_recon")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--quality-mode", type=str, choices=["crf", "qp"], default="qp")
    parser.add_argument("--quality-value", type=int, default=18)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-pairs", type=int, default=10)
    parser.add_argument("--refs", type=int, default=1)
    parser.add_argument("--weightp", type=int, default=0)
    parser.add_argument("--no-deblock", action="store_true")
    parser.add_argument("--transform-qscale-qp-min", type=int, default=18)
    parser.add_argument("--transform-qscale-qp-max", type=int, default=42)
    parser.add_argument("--transform-global-deadzone-beta", type=float, default=0.0)
    parser.add_argument("--transform-band-qscale-strength", type=float, default=0.0)
    parser.add_argument("--transform-band-qscale-qp-slope", type=float, default=0.0)
    parser.add_argument("--transform-deadzone-base", type=float, default=0.0)
    parser.add_argument("--transform-deadzone-band-strength", type=float, default=0.0)
    parser.add_argument("--transform-deadzone-qp-slope", type=float, default=0.0)
    parser.add_argument("--transform-qp-reference", type=int, default=18)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    transform_qp = int(args.qp)
    if "--qp" not in sys.argv and args.quality_mode == "qp":
        transform_qp = int(args.quality_value)

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    bit_dir = args.work_dir / "bitstreams"
    bit_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    if args.max_pairs > 0:
        pairs = pairs[: int(args.max_pairs)]
    log(
        f"pairs={len(pairs)} quality={args.quality_mode}{args.quality_value} "
        f"qp={transform_qp} block={args.block_size} refs={args.refs} "
        f"weightp={args.weightp} no_deblock={args.no_deblock}"
    )

    start = time.perf_counter()
    bitstreams: dict[int, Path] = {}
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
            idx, out_path, _size_i, _size_p = fut.result()
            bitstreams[idx] = Path(out_path)
            done += 1
            if done == 1 or done % 10 == 0 or done == len(futs):
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (len(futs) - done)
                log(f"encode {done}/{len(futs)} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    codec = VirtualCodec(
        block_size=args.block_size,
        block_sizes=(args.block_size,),
        transform_qscale_qp_min=int(args.transform_qscale_qp_min),
        transform_qscale_qp_max=int(args.transform_qscale_qp_max),
        transform_global_deadzone_beta=float(args.transform_global_deadzone_beta),
        transform_band_qscale_strength=float(args.transform_band_qscale_strength),
        transform_band_qscale_qp_slope=float(args.transform_band_qscale_qp_slope),
        transform_deadzone_base=float(args.transform_deadzone_base),
        transform_deadzone_band_strength=float(args.transform_deadzone_band_strength),
        transform_deadzone_qp_slope=float(args.transform_deadzone_qp_slope),
        transform_qp_reference=int(args.transform_qp_reference),
    ).to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda _msg: None)
    search_radius = int(codec.motion.search_radius)

    rows: list[dict[str, float]] = []
    for idx, (prev_path, cur_path) in enumerate(pairs):
        cur_orig = _load_gray_tensor(cur_path, device=device)
        width, height, mvs, prev_decoded_y, cur_decoded_y = _extract_x264_motion_bundle(bitstreams[idx])
        x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
        x264_field = np.clip(x264_field, -float(search_radius), float(search_radius)).astype(np.float32)
        prev_decoded = (
            torch.from_numpy(prev_decoded_y.astype(np.float32) / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device)
        )
        cur_decoded = (
            torch.from_numpy(cur_decoded_y.astype(np.float32) / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device=device)
        )

        with torch.no_grad():
            predictor = _predict_from_block_field_bilinear(prev_decoded, x264_field, block=args.block_size)
            residual_orig = cur_orig - predictor
            transform = codec.transform(residual_orig, qp=transform_qp)
            vc_recon = torch.clamp(predictor + transform.reconstructed_residual, 0.0, 1.0)
            x264_recon_residual = cur_decoded - predictor
            vc_recon_residual = transform.reconstructed_residual
            x264_transform = codec.transform(x264_recon_residual, qp=transform_qp)
            vc_qstats = _quant_stats(transform.quantized_subbands)
            x264_qstats = _quant_stats(x264_transform.quantized_subbands)

        row = {
            "index": float(idx),
            "predictor_mae_to_x264_recon": float(torch.mean(torch.abs(predictor - cur_decoded)).cpu().item()),
            "predictor_psnr_to_x264_recon": _safe_psnr(cur_decoded, predictor),
            "vc_recon_mae_to_x264_recon": float(torch.mean(torch.abs(vc_recon - cur_decoded)).cpu().item()),
            "vc_recon_psnr_to_x264_recon": _safe_psnr(cur_decoded, vc_recon),
            "vc_recon_residual_mae_to_x264_recon_residual": float(torch.mean(torch.abs(vc_recon_residual - x264_recon_residual)).cpu().item()),
            "vc_recon_residual_psnr_to_x264_recon_residual": _safe_psnr(x264_recon_residual, vc_recon_residual),
            "orig_to_x264_recon_mae": float(torch.mean(torch.abs(cur_orig - cur_decoded)).cpu().item()),
            "orig_to_x264_recon_psnr": _safe_psnr(cur_decoded, cur_orig),
            "orig_residual_abs_mean": float(torch.mean(torch.abs(residual_orig)).cpu().item()),
            "x264_recon_residual_abs_mean": float(torch.mean(torch.abs(x264_recon_residual)).cpu().item()),
            "vc_recon_residual_abs_mean": float(torch.mean(torch.abs(vc_recon_residual)).cpu().item()),
            "coeff_abs_mean": float(transform.quantized_subbands.abs().mean().cpu().item()),
            "q_hf_abs_mean": float(transform.quantized_subbands[:, 1:, :, :].abs().mean().cpu().item()),
        }
        for key, value in vc_qstats.items():
            row[f"vc_{key}"] = value
        for key, value in x264_qstats.items():
            row[f"x264_{key}"] = value
            row[f"{key}_abs_gap"] = abs(vc_qstats[key] - value)
        rows.append(row)

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "quality_mode": args.quality_mode,
            "quality_value": int(args.quality_value),
            "qp": int(transform_qp),
            "preset": args.preset,
            "block_size": int(args.block_size),
            "workers": int(args.workers),
            "max_pairs": int(args.max_pairs),
            "refs": int(args.refs),
            "weightp": int(args.weightp),
            "no_deblock": bool(args.no_deblock),
            "search_radius": int(search_radius),
            "transform_qscale_qp_min": int(args.transform_qscale_qp_min),
            "transform_qscale_qp_max": int(args.transform_qscale_qp_max),
            "transform_global_deadzone_beta": float(args.transform_global_deadzone_beta),
            "transform_band_qscale_strength": float(args.transform_band_qscale_strength),
            "transform_band_qscale_qp_slope": float(args.transform_band_qscale_qp_slope),
            "transform_deadzone_base": float(args.transform_deadzone_base),
            "transform_deadzone_band_strength": float(args.transform_deadzone_band_strength),
            "transform_deadzone_qp_slope": float(args.transform_deadzone_qp_slope),
            "transform_qp_reference": int(args.transform_qp_reference),
        },
        "summary": {
            "predictor_mae_to_x264_recon_mean": _safe_mean([float(r["predictor_mae_to_x264_recon"]) for r in rows]),
            "predictor_psnr_to_x264_recon_mean": _safe_mean([float(r["predictor_psnr_to_x264_recon"]) for r in rows]),
            "vc_recon_mae_to_x264_recon_mean": _safe_mean([float(r["vc_recon_mae_to_x264_recon"]) for r in rows]),
            "vc_recon_psnr_to_x264_recon_mean": _safe_mean([float(r["vc_recon_psnr_to_x264_recon"]) for r in rows]),
            "vc_recon_residual_mae_to_x264_recon_residual_mean": _safe_mean([float(r["vc_recon_residual_mae_to_x264_recon_residual"]) for r in rows]),
            "vc_recon_residual_psnr_to_x264_recon_residual_mean": _safe_mean([float(r["vc_recon_residual_psnr_to_x264_recon_residual"]) for r in rows]),
            "orig_to_x264_recon_mae_mean": _safe_mean([float(r["orig_to_x264_recon_mae"]) for r in rows]),
            "orig_to_x264_recon_psnr_mean": _safe_mean([float(r["orig_to_x264_recon_psnr"]) for r in rows]),
            "orig_residual_abs_mean": _safe_mean([float(r["orig_residual_abs_mean"]) for r in rows]),
            "x264_recon_residual_abs_mean": _safe_mean([float(r["x264_recon_residual_abs_mean"]) for r in rows]),
            "vc_recon_residual_abs_mean": _safe_mean([float(r["vc_recon_residual_abs_mean"]) for r in rows]),
            "coeff_abs_mean": _safe_mean([float(r["coeff_abs_mean"]) for r in rows]),
            "q_hf_abs_mean": _safe_mean([float(r["q_hf_abs_mean"]) for r in rows]),
            "vc_q_nonzero_ratio_mean": _safe_mean([float(r["vc_q_nonzero_ratio"]) for r in rows]),
            "vc_q_ge2_ratio_mean": _safe_mean([float(r["vc_q_ge2_ratio"]) for r in rows]),
            "vc_q_hf_nonzero_ratio_mean": _safe_mean([float(r["vc_q_hf_nonzero_ratio"]) for r in rows]),
            "vc_q_hf_ge2_ratio_mean": _safe_mean([float(r["vc_q_hf_ge2_ratio"]) for r in rows]),
            "x264_q_nonzero_ratio_mean": _safe_mean([float(r["x264_q_nonzero_ratio"]) for r in rows]),
            "x264_q_ge2_ratio_mean": _safe_mean([float(r["x264_q_ge2_ratio"]) for r in rows]),
            "x264_q_hf_nonzero_ratio_mean": _safe_mean([float(r["x264_q_hf_nonzero_ratio"]) for r in rows]),
            "x264_q_hf_ge2_ratio_mean": _safe_mean([float(r["x264_q_hf_ge2_ratio"]) for r in rows]),
            "q_nonzero_ratio_abs_gap_mean": _safe_mean([float(r["q_nonzero_ratio_abs_gap"]) for r in rows]),
            "q_ge2_ratio_abs_gap_mean": _safe_mean([float(r["q_ge2_ratio_abs_gap"]) for r in rows]),
            "q_hf_nonzero_ratio_abs_gap_mean": _safe_mean([float(r["q_hf_nonzero_ratio_abs_gap"]) for r in rows]),
            "q_hf_ge2_ratio_abs_gap_mean": _safe_mean([float(r["q_hf_ge2_ratio_abs_gap"]) for r in rows]),
        },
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
