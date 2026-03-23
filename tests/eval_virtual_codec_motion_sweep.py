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


def default_motion_configs() -> list[tuple[str, dict[str, object]]]:
    return [
        ("base", dict(search_radius=12, motion_bias=0.0, motion_topk=0, motion_hard=True, motion_temperature=8.0)),
        ("soft_top9", dict(search_radius=12, motion_bias=0.0, motion_topk=9, motion_hard=False, motion_temperature=8.0)),
        ("soft_bias005_top9", dict(search_radius=12, motion_bias=0.05, motion_topk=9, motion_hard=False, motion_temperature=8.0)),
        ("soft_bias010_top9", dict(search_radius=12, motion_bias=0.10, motion_topk=9, motion_hard=False, motion_temperature=8.0)),
        ("soft_bias015_top9", dict(search_radius=12, motion_bias=0.15, motion_topk=9, motion_hard=False, motion_temperature=8.0)),
        ("soft_bias020_top9", dict(search_radius=12, motion_bias=0.20, motion_topk=9, motion_hard=False, motion_temperature=8.0)),
        ("soft_bias015_top25", dict(search_radius=12, motion_bias=0.15, motion_topk=25, motion_hard=False, motion_temperature=8.0)),
        ("soft_bias015_temp4", dict(search_radius=12, motion_bias=0.15, motion_topk=9, motion_hard=False, motion_temperature=4.0)),
        ("soft_bias015_temp12", dict(search_radius=12, motion_bias=0.15, motion_topk=9, motion_hard=False, motion_temperature=12.0)),
        ("hard_bias005", dict(search_radius=12, motion_bias=0.05, motion_topk=0, motion_hard=True, motion_temperature=8.0)),
        ("hard_bias010", dict(search_radius=12, motion_bias=0.10, motion_topk=0, motion_hard=True, motion_temperature=8.0)),
        ("hard_bias015", dict(search_radius=12, motion_bias=0.15, motion_topk=0, motion_hard=True, motion_temperature=8.0)),
    ]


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
            q_zero_ratio = (q_abs < 0.5).float().mean(dim=(1, 2, 3))
            q_hf_abs_mean = q_abs[:, 1:].mean(dim=(1, 2, 3))
            residual_abs_mean = out.motion.residual.detach().abs().mean(dim=(1, 2, 3))
            bpp = out.entropy.bpp.detach()
            for i in range(batch.shape[0]):
                item = items[offset + i]
                rows.append(
                    {
                        "index": int(item.index),
                        "group": item.group,
                        "virtual_bpp": float(bpp[i].cpu().item()),
                        "q_zero_ratio": float(q_zero_ratio[i].cpu().item()),
                        "q_hf_abs_mean": float(q_hf_abs_mean[i].cpu().item()),
                        "residual_abs_mean": float(residual_abs_mean[i].cpu().item()),
                    }
                )
            offset += batch.shape[0]
    return rows


def group_mean(rows: list[dict[str, object]], key: str, group: str) -> float:
    vals = [float(row[key]) for row in rows if str(row["group"]) == group]
    return float(np.mean(vals))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep Virtual Codec motion hyperparameters without changing entropy/transform/motion code."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_motion_sweep"))
    parser.add_argument("--output-prefix", type=str, default="motion_sweep")
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--num-per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blur-radius", type=float, default=1.5)
    parser.add_argument("--noise-sigma", type=float, default=0.08)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--x264-preset", type=str, default="medium")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.work_dir / "prepared"
    x264_intra_dir = args.work_dir / "x264_intra"
    x264_inter_dir = args.work_dir / "x264_inter"
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)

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
    groups = ("A_clear", "B_blur", "C_noise")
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

    results: list[dict[str, object]] = []
    configs = default_motion_configs()
    log(f"start motion sweep: {len(configs)} configs")
    for name, cfg in configs:
        codec = VirtualCodec(**cfg).to(device).eval()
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
        delta_rows = []
        for item in items:
            irow = intra_by_idx[int(item.index)]
            prow = inter_by_idx[int(item.index)]
            delta_rows.append(
                {
                    "group": item.group,
                    "delta_bpp": float(prow["virtual_bpp"]) - float(irow["virtual_bpp"]),
                    "delta_qzero": float(prow["q_zero_ratio"]) - float(irow["q_zero_ratio"]),
                    "delta_qhf": float(prow["q_hf_abs_mean"]) - float(irow["q_hf_abs_mean"]),
                    "delta_res": float(prow["residual_abs_mean"]) - float(irow["residual_abs_mean"]),
                    "inter_lower_bpp": float(float(prow["virtual_bpp"]) < float(irow["virtual_bpp"])),
                }
            )

        result: dict[str, object] = {"name": name, "params": cfg}
        result["overall_rho_inter_vs_x264"] = _safe_spearman(
            [float(row["virtual_bpp"]) for row in inter_rows],
            [x264_inter_bpp[int(row["index"])] for row in inter_rows],
        )
        for group in groups:
            result[f"{group}_delta_bpp"] = float(np.mean([float(row["delta_bpp"]) for row in delta_rows if row["group"] == group]))
            result[f"{group}_delta_qzero"] = float(np.mean([float(row["delta_qzero"]) for row in delta_rows if row["group"] == group]))
            result[f"{group}_delta_qhf"] = float(np.mean([float(row["delta_qhf"]) for row in delta_rows if row["group"] == group]))
            result[f"{group}_delta_res"] = float(np.mean([float(row["delta_res"]) for row in delta_rows if row["group"] == group]))
            result[f"{group}_frac_inter_lower_bpp"] = float(
                np.mean([float(row["inter_lower_bpp"]) for row in delta_rows if row["group"] == group])
            )
            result[f"{group}_inter_bpp_mean"] = group_mean(inter_rows, "virtual_bpp", group)
            result[f"{group}_intra_bpp_mean"] = group_mean(intra_rows, "virtual_bpp", group)
        # lower is better: prioritize fixing B_blur, then keep A/C negative and rho high
        rho_penalty = 0.0 if result["overall_rho_inter_vs_x264"] is None else float(1.0 - result["overall_rho_inter_vs_x264"])
        result["heuristic_score"] = (
            4.0 * max(0.0, float(result["B_blur_delta_bpp"]))
            + 1.0 * max(0.0, float(result["A_clear_delta_bpp"]))
            + 1.0 * max(0.0, float(result["C_noise_delta_bpp"]))
            + 0.25 * max(0.0, float(result["B_blur_delta_qhf"]))
            + 0.5 * max(0.0, -float(result["B_blur_delta_qzero"]))
            + rho_penalty
        )
        results.append(result)
        log(
            f"config={name} score={float(result['heuristic_score']):.4f} "
            f"rho={result['overall_rho_inter_vs_x264']} "
            f"B_blur_dbpp={float(result['B_blur_delta_bpp']):+.4f}"
        )

    results.sort(
        key=lambda row: (
            float(row["heuristic_score"]),
            float(row["B_blur_delta_bpp"]),
            -1.0 if row["overall_rho_inter_vs_x264"] is None else -float(row["overall_rho_inter_vs_x264"]),
        )
    )

    outputs = {
        "summary_json": str(args.work_dir / f"{args.output_prefix}.summary.json"),
        "results_csv": str(args.work_dir / f"{args.output_prefix}.results.csv"),
    }
    summary = {
        "settings": {
            "source_dir": str(args.source_dir),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "resume_entropy": str(args.resume_entropy),
            "num_per_group": args.num_per_group,
            "seed": args.seed,
            "blur_radius": args.blur_radius,
            "noise_sigma": args.noise_sigma,
            "qp": args.qp,
            "crf": args.crf,
            "x264_preset": args.x264_preset,
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": args.batch_size,
        },
        "x264_group_delta_bpp_inter_minus_intra": x264_group_deltas,
        "results": results,
        "outputs": outputs,
    }
    Path(outputs["summary_json"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with Path(outputs["results_csv"]).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    best = results[0]
    log(
        "done. "
        f"best={best['name']} score={float(best['heuristic_score']):.4f} "
        f"rho={best['overall_rho_inter_vs_x264']} "
        f"B_blur_dbpp={float(best['B_blur_delta_bpp']):+.4f}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
