from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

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


def _safe_spearman(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    if len(xs) < 2 or len(ys) < 2:
        return {"rho": None, "p_value": None}
    rho, p_value = spearmanr(xs, ys)
    rho_f = float(rho)
    p_value_f = float(p_value)
    if np.isnan(rho_f) or np.isnan(p_value_f):
        return {"rho": None, "p_value": None}
    return {"rho": rho_f, "p_value": p_value_f}


def _mean(records: list[dict[str, object]], key: str, group: str | None = None) -> float:
    vals = [
        float(record[key])
        for record in records
        if group is None or str(record["group"]) == group
    ]
    return float(np.mean(vals)) if vals else float("nan")


def _mode_summary(records: list[dict[str, object]], x264_bpp_by_index: dict[int, float]) -> dict[str, object]:
    groups = ("A_clear", "B_blur", "C_noise")
    enriched = []
    for record in records:
        row = dict(record)
        row["x264_bpp"] = float(x264_bpp_by_index[int(record["index"])])
        enriched.append(row)

    overall = _safe_spearman(
        [float(record["virtual_bpp"]) for record in enriched],
        [float(record["x264_bpp"]) for record in enriched],
    )
    per_group = {
        group: _safe_spearman(
            [float(record["virtual_bpp"]) for record in enriched if str(record["group"]) == group],
            [float(record["x264_bpp"]) for record in enriched if str(record["group"]) == group],
        )
        for group in groups
    }
    stat_keys = (
        "virtual_bpp",
        "x264_bpp",
        "baseline_abs_mean",
        "baseline_mse",
        "residual_abs_mean",
        "residual_mse",
        "prediction_gain_abs",
        "prediction_gain_mse",
        "q_zero_ratio",
        "q_nonzero_ratio",
        "q_abs_mean",
        "q_abs_std",
        "q_ge_1_ratio",
        "q_ge_2_ratio",
        "q_ge_4_ratio",
        "entropy_norm_abs_mean",
        "entropy_norm_std",
    )
    group_means = {
        group: {key: _mean(enriched, key, group) for key in stat_keys}
        for group in groups
    }
    corr_keys = (
        "baseline_abs_mean",
        "residual_abs_mean",
        "prediction_gain_abs",
        "q_zero_ratio",
        "q_abs_mean",
        "q_ge_1_ratio",
        "q_ge_2_ratio",
        "entropy_norm_abs_mean",
    )
    stat_vs_x264 = {
        key: _safe_spearman(
            [float(record[key]) for record in enriched],
            [float(record["x264_bpp"]) for record in enriched],
        )
        for key in corr_keys
    }
    return {
        "overall_spearman_virtual_bpp_vs_x264_bpp": overall,
        "group_spearman_virtual_bpp_vs_x264_bpp": per_group,
        "group_means": group_means,
        "stat_spearman_vs_x264_bpp": stat_vs_x264,
        "records": enriched,
    }


def compute_mode_diagnostics(
    *,
    codec: VirtualCodec,
    items: list,
    qp: int,
    batch_size: int,
    device: torch.device,
    mode: str,
    log: Callable[[str], None],
) -> list[dict[str, object]]:
    tensors = torch.stack([_load_image_tensor(item.image_path) for item in items], dim=0)
    refs = torch.stack([_load_image_tensor(item.reference_path) for item in items], dim=0)
    dataset = TensorDataset(tensors, refs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    records: list[dict[str, object]] = []
    offset = 0
    total = len(items)
    done = 0
    log(f"start vc diagnostics: total={total}, mode={mode}, qp={qp}, batch_size={batch_size}")

    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for batch, refs_batch in loader:
            batch = batch.to(device)
            refs_batch = refs_batch.to(device)
            previous = refs_batch if mode == "inter" else None
            codec_out = codec(current=batch, previous=previous, qp=qp, mode=mode)

            residual = codec_out.motion.residual.detach()
            quant = codec_out.transform.quantized_subbands.detach()
            norm = codec_out.entropy.normalized.detach()
            if mode == "inter":
                baseline = batch - refs_batch
            else:
                baseline = batch

            residual_abs_mean = residual.abs().mean(dim=(1, 2, 3))
            residual_mse = residual.square().mean(dim=(1, 2, 3))
            baseline_abs_mean = baseline.abs().mean(dim=(1, 2, 3))
            baseline_mse = baseline.square().mean(dim=(1, 2, 3))
            q_abs = quant.abs()
            q_zero_ratio = (q_abs < 0.5).float().mean(dim=(1, 2, 3))
            q_nonzero_ratio = 1.0 - q_zero_ratio
            q_abs_mean = q_abs.mean(dim=(1, 2, 3))
            q_abs_std = q_abs.std(dim=(1, 2, 3), unbiased=False)
            q_ge_1_ratio = (q_abs >= 1.0).float().mean(dim=(1, 2, 3))
            q_ge_2_ratio = (q_abs >= 2.0).float().mean(dim=(1, 2, 3))
            q_ge_4_ratio = (q_abs >= 4.0).float().mean(dim=(1, 2, 3))
            prediction_gain_abs = 1.0 - residual_abs_mean / baseline_abs_mean.clamp_min(1e-9)
            prediction_gain_mse = 1.0 - residual_mse / baseline_mse.clamp_min(1e-9)
            entropy_norm_abs_mean = norm.abs().mean(dim=(1, 2, 3))
            entropy_norm_std = norm.std(dim=(1, 2, 3), unbiased=False)
            bpp = codec_out.entropy.bpp.detach()

            batch_size_actual = batch.shape[0]
            for i in range(batch_size_actual):
                item = items[offset + i]
                encoded_width, encoded_height = _encoded_frame_shape(item.image_path)
                records.append(
                    {
                        "index": int(item.index),
                        "group": item.group,
                        "mode": mode,
                        "source_path": item.source_path,
                        "image_path": str(item.image_path),
                        "reference_path": str(item.reference_path),
                        "encoded_width": int(encoded_width),
                        "encoded_height": int(encoded_height),
                        "virtual_bpp": float(bpp[i].cpu().item()),
                        "baseline_abs_mean": float(baseline_abs_mean[i].cpu().item()),
                        "baseline_mse": float(baseline_mse[i].cpu().item()),
                        "residual_abs_mean": float(residual_abs_mean[i].cpu().item()),
                        "residual_mse": float(residual_mse[i].cpu().item()),
                        "prediction_gain_abs": float(prediction_gain_abs[i].cpu().item()),
                        "prediction_gain_mse": float(prediction_gain_mse[i].cpu().item()),
                        "q_zero_ratio": float(q_zero_ratio[i].cpu().item()),
                        "q_nonzero_ratio": float(q_nonzero_ratio[i].cpu().item()),
                        "q_abs_mean": float(q_abs_mean[i].cpu().item()),
                        "q_abs_std": float(q_abs_std[i].cpu().item()),
                        "q_ge_1_ratio": float(q_ge_1_ratio[i].cpu().item()),
                        "q_ge_2_ratio": float(q_ge_2_ratio[i].cpu().item()),
                        "q_ge_4_ratio": float(q_ge_4_ratio[i].cpu().item()),
                        "entropy_norm_abs_mean": float(entropy_norm_abs_mean[i].cpu().item()),
                        "entropy_norm_std": float(entropy_norm_std[i].cpu().item()),
                    }
                )
            offset += batch_size_actual
            done += batch_size_actual
            if done == batch_size_actual or done % 10 == 0 or done == total:
                log(f"vc diagnostics progress mode={mode} {done}/{total}")
    return records


def build_cross_mode_summary(
    intra_records: list[dict[str, object]],
    inter_records: list[dict[str, object]],
) -> dict[str, object]:
    intra_by_idx = {int(record["index"]): record for record in intra_records}
    inter_by_idx = {int(record["index"]): record for record in inter_records}
    groups = ("A_clear", "B_blur", "C_noise")
    paired: list[dict[str, object]] = []
    for idx, inter in inter_by_idx.items():
        intra = intra_by_idx[idx]
        paired.append(
            {
                "index": idx,
                "group": str(inter["group"]),
                "delta_virtual_bpp_inter_minus_intra": float(inter["virtual_bpp"]) - float(intra["virtual_bpp"]),
                "delta_residual_abs_inter_minus_intra": float(inter["residual_abs_mean"]) - float(intra["residual_abs_mean"]),
                "delta_q_zero_ratio_inter_minus_intra": float(inter["q_zero_ratio"]) - float(intra["q_zero_ratio"]),
                "inter_lower_bpp": bool(float(inter["virtual_bpp"]) < float(intra["virtual_bpp"])),
                "inter_lower_residual": bool(float(inter["residual_abs_mean"]) < float(intra["residual_abs_mean"])),
                "inter_higher_zero_ratio": bool(float(inter["q_zero_ratio"]) > float(intra["q_zero_ratio"])),
            }
        )

    def _paired_mean(group: str, key: str) -> float:
        vals = [float(record[key]) for record in paired if str(record["group"]) == group]
        return float(np.mean(vals)) if vals else float("nan")

    def _paired_frac(group: str, key: str) -> float:
        vals = [float(bool(record[key])) for record in paired if str(record["group"]) == group]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "group_mean_delta_virtual_bpp_inter_minus_intra": {
            group: _paired_mean(group, "delta_virtual_bpp_inter_minus_intra") for group in groups
        },
        "group_mean_delta_residual_abs_inter_minus_intra": {
            group: _paired_mean(group, "delta_residual_abs_inter_minus_intra") for group in groups
        },
        "group_mean_delta_q_zero_ratio_inter_minus_intra": {
            group: _paired_mean(group, "delta_q_zero_ratio_inter_minus_intra") for group in groups
        },
        "group_fraction_inter_lower_bpp": {group: _paired_frac(group, "inter_lower_bpp") for group in groups},
        "group_fraction_inter_lower_residual": {
            group: _paired_frac(group, "inter_lower_residual") for group in groups
        },
        "group_fraction_inter_higher_zero_ratio": {
            group: _paired_frac(group, "inter_higher_zero_ratio") for group in groups
        },
        "paired_records": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Theory-oriented diagnostics for Virtual Codec vs x264 alignment. "
            "Measures residual energy, quantized sparsity, and inter-vs-intra gains."
        )
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_diagnostics"))
    parser.add_argument("--output-prefix", type=str, default="vc_diag")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume-entropy", type=Path, default=None)
    parser.add_argument("--num-per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"))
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
    intra_bitstream_dir = args.work_dir / "bitstreams_intra"
    inter_bitstream_dir = args.work_dir / "bitstreams_inter"
    resize = tuple(args.resize) if args.resize is not None else None
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)

    log("prepare A/B/C images")
    items = prepare_abc_images(
        source_dir=args.source_dir,
        out_dir=prepared_dir,
        num_per_group=args.num_per_group,
        blur_radius=args.blur_radius,
        noise_sigma=args.noise_sigma,
        seed=args.seed,
        resize=resize,
        vc_mode="inter",
        log=log,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = VirtualCodec().to(device)
    log(f"device={device}")
    if args.checkpoint is not None:
        _load_codec_from_checkpoint(codec, args.checkpoint, log)
    if args.resume_entropy is not None:
        _load_codec_from_checkpoint(codec, args.resume_entropy, log)

    intra_records = compute_mode_diagnostics(
        codec=codec,
        items=items,
        qp=args.qp,
        batch_size=args.batch_size,
        device=device,
        mode="intra",
        log=log,
    )
    inter_records = compute_mode_diagnostics(
        codec=codec,
        items=items,
        qp=args.qp,
        batch_size=args.batch_size,
        device=device,
        mode="inter",
        log=log,
    )

    intra_x264_bytes = compute_x264_bytes(
        items=items,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        crf=args.crf,
        preset=args.x264_preset,
        workers=max(1, int(args.workers)),
        bitstream_dir=intra_bitstream_dir,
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
        bitstream_dir=inter_bitstream_dir,
        keep_bitstreams=False,
        vc_mode="inter",
        log=log,
    )
    intra_x264_bpp = {
        int(item.index): float(intra_x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1]))
        for item in items
    }
    inter_x264_bpp = {
        int(item.index): float(inter_x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1]))
        for item in items
    }

    intra_summary = _mode_summary(intra_records, intra_x264_bpp)
    inter_summary = _mode_summary(inter_records, inter_x264_bpp)
    cross_summary = build_cross_mode_summary(intra_records, inter_records)

    outputs = {
        "summary_json": str(args.work_dir / f"{args.output_prefix}.summary.json"),
        "intra_records_csv": str(args.work_dir / f"{args.output_prefix}.intra.records.csv"),
        "inter_records_csv": str(args.work_dir / f"{args.output_prefix}.inter.records.csv"),
        "paired_records_csv": str(args.work_dir / f"{args.output_prefix}.paired.records.csv"),
    }
    summary = {
        "settings": {
            "source_dir": str(args.source_dir),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
            "resume_entropy": None if args.resume_entropy is None else str(args.resume_entropy),
            "num_per_group": args.num_per_group,
            "seed": args.seed,
            "resize": list(resize) if resize is not None else None,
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
        "intra": {k: v for k, v in intra_summary.items() if k != "records"},
        "inter": {k: v for k, v in inter_summary.items() if k != "records"},
        "cross_mode": {k: v for k, v in cross_summary.items() if k != "paired_records"},
        "outputs": outputs,
    }

    summary_path = Path(outputs["summary_json"])
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(Path(outputs["intra_records_csv"]), intra_summary["records"])  # type: ignore[arg-type]
    _write_csv(Path(outputs["inter_records_csv"]), inter_summary["records"])  # type: ignore[arg-type]
    _write_csv(Path(outputs["paired_records_csv"]), cross_summary["paired_records"])  # type: ignore[arg-type]

    log(
        "done. "
        f"inter_rho={summary['inter']['overall_spearman_virtual_bpp_vs_x264_bpp']['rho']}, "
        f"intra_rho={summary['intra']['overall_spearman_virtual_bpp_vs_x264_bpp']['rho']}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
