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

from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_decision_proxy import _collect_mode_bs_stats
from eval_virtual_codec_dpp_local_direction import (
    _safe_spearman,
    build_vimeo_pairs,
    generate_variant_items,
    sign_agreement,
)
from dpp.virtual_codec.codec import VirtualCodec


def _partition_density(row: dict[str, float]) -> float:
    actual_block_size = float(row.get("actual_block_size", 8.0))
    return (8.0 / max(actual_block_size, 1.0)) ** 2


def _branch_cost(row: dict[str, float], formula: str, partition_penalty: float) -> float:
    if formula == "coeff_only":
        base = float(row["coeff_bpp"])
        return float(base + partition_penalty * _partition_density(row))
    if formula == "codec_agnostic":
        base = float(
            0.03929403852168153 * row["mv_expected_l1"] + 0.07100603455403329 * row["q_hf_abs_mean"]
        )
        return float(base + partition_penalty * _partition_density(row))
    if formula == "coeff_plus_codec_agnostic":
        base = float(
            row["coeff_bpp"]
            + 0.03929403852168153 * row["mv_expected_l1"]
            + 0.07100603455403329 * row["q_hf_abs_mean"]
        )
        return float(base + partition_penalty * _partition_density(row))
    raise ValueError(f"unknown formula: {formula}")


def _softmin(values: list[float], tau: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if tau <= 1e-8:
        return float(np.min(arr))
    scaled = -arr / float(tau)
    m = float(np.max(scaled))
    return float(-tau * (m + np.log(np.exp(scaled - m).sum())))


def _summary_row(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    sign = sign_agreement(xs, ys)
    return {
        "rho": _safe_spearman(xs, ys),
        "sign_agreement": float(sign["agreement"]),
        "sign_count": int(sign["count"]),
        "mean_pred": float(np.mean(xs)),
        "mean_target": float(np.mean(ys)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a competitive branch surrogate where {inter,intra} x block_size branches "
            "compete via softmin, as a proxy for x264 RD mode decision geometry."
        )
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_competitive_surrogate"))
    parser.add_argument("--output-prefix", type=str, default="competitive_surrogate")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--inter-block-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--intra-block-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0])
    parser.add_argument(
        "--formulas",
        type=str,
        nargs="+",
        default=["coeff_only", "codec_agnostic", "coeff_plus_codec_agnostic"],
    )
    parser.add_argument(
        "--partition-penalties",
        type=float,
        nargs="+",
        default=[0.0],
    )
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

    strengths = [float(s) for s in args.strengths]
    block_sizes = [int(bs) for bs in args.block_sizes]
    inter_block_sizes = [int(bs) for bs in (args.inter_block_sizes or block_sizes)]
    intra_block_sizes = [int(bs) for bs in (args.intra_block_sizes or block_sizes)]
    taus = [float(t) for t in args.taus]
    formulas = list(args.formulas)
    partition_penalties = [float(v) for v in args.partition_penalties]

    pairs = build_vimeo_pairs(args.source_list)
    log(f"loaded pairs: {len(pairs)}")
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=strengths,
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    codec = VirtualCodec(
        block_size=8,
        block_sizes=tuple(sorted(set(block_sizes + inter_block_sizes + intra_block_sizes))),
    ).to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    x264_inter_by_strength: dict[float, dict[int, float]] = {}
    x264_intra_by_strength: dict[float, dict[int, float]] = {}
    vc_by_strength: dict[float, dict[str, dict[int, dict[int, dict[str, float]]]]] = {}

    for strength, items in variant_items.items():
        log(f"x264 encode inter strength={strength:g}")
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
        log(f"x264 encode intra strength={strength:g}")
        intra_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_intra_s{strength:g}",
            keep_bitstreams=False,
            vc_mode="intra",
            log=log,
        )
        x264_inter_by_strength[strength] = {
            int(item.index): float(
                inter_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        x264_intra_by_strength[strength] = {
            int(item.index): float(
                intra_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        per_mode_bs: dict[str, dict[int, dict[int, dict[str, float]]]] = {"inter": {}, "intra": {}}
        for mode in ("inter", "intra"):
            for bs in block_sizes:
                log(f"collect vc stats strength={strength:g} mode={mode} bs={bs}")
                per_mode_bs[mode][bs] = _collect_mode_bs_stats(
                    codec=codec,
                    items=items,
                    qp=args.qp,
                    device=device,
                    mode=mode,
                    block_size=bs,
                )
        vc_by_strength[strength] = per_mode_bs

    base_strength = strengths[0]
    indices = sorted(x264_inter_by_strength[base_strength].keys())
    x264_mode_gap = [
        float(x264_intra_by_strength[base_strength][idx] - x264_inter_by_strength[base_strength][idx])
        for idx in indices
    ]

    rows: list[dict[str, object]] = []
    for formula in formulas:
        for partition_penalty in partition_penalties:
            for tau in taus:
                identity_pred_gap: list[float] = []
                base_inter_costs: dict[int, float] = {}
                base_all_costs: dict[int, float] = {}
                for idx in indices:
                    inter_vals = [
                        _branch_cost(
                            vc_by_strength[base_strength]["inter"][bs][idx],
                            formula,
                            partition_penalty,
                        )
                        for bs in inter_block_sizes
                    ]
                    intra_vals = [
                        _branch_cost(
                            vc_by_strength[base_strength]["intra"][bs][idx],
                            formula,
                            partition_penalty,
                        )
                        for bs in intra_block_sizes
                    ]
                    inter_soft = _softmin(inter_vals, tau)
                    intra_soft = _softmin(intra_vals, tau)
                    base_inter_costs[idx] = inter_soft
                    base_all_costs[idx] = _softmin(inter_vals + intra_vals, tau)
                    identity_pred_gap.append(float(intra_soft - inter_soft))
                identity_summary = _summary_row(identity_pred_gap, x264_mode_gap)
                rows.append(
                    {
                        "analysis": "identity_mode_gap",
                        "formula": formula,
                        "partition_penalty": float(partition_penalty),
                        "tau": float(tau),
                        **identity_summary,
                    }
                )
                log(
                    f"identity formula={formula} part_pen={partition_penalty:g} tau={tau:g} "
                    f"rho={identity_summary['rho']} sign={identity_summary['sign_agreement']}"
                )

                inter_rhos: list[float] = []
                all_rhos: list[float] = []
                for strength in strengths[1:]:
                    target = [
                        float(x264_inter_by_strength[strength][idx] - x264_inter_by_strength[base_strength][idx])
                        for idx in indices
                    ]
                    pred_inter = []
                    pred_all = []
                    for idx in indices:
                        inter_vals = [
                            _branch_cost(
                                vc_by_strength[strength]["inter"][bs][idx],
                                formula,
                                partition_penalty,
                            )
                            for bs in inter_block_sizes
                        ]
                        intra_vals = [
                            _branch_cost(
                                vc_by_strength[strength]["intra"][bs][idx],
                                formula,
                                partition_penalty,
                            )
                            for bs in intra_block_sizes
                        ]
                        pred_inter.append(float(_softmin(inter_vals, tau) - base_inter_costs[idx]))
                        pred_all.append(float(_softmin(inter_vals + intra_vals, tau) - base_all_costs[idx]))
                    inter_summary = _summary_row(pred_inter, target)
                    all_summary = _summary_row(pred_all, target)
                    if inter_summary["rho"] is not None:
                        inter_rhos.append(float(inter_summary["rho"]))
                    if all_summary["rho"] is not None:
                        all_rhos.append(float(all_summary["rho"]))
                    rows.append(
                        {
                            "analysis": "local_inter_delta",
                            "variant": "inter_softmin",
                            "strength": float(strength),
                            "formula": formula,
                            "partition_penalty": float(partition_penalty),
                            "tau": float(tau),
                            "mean_abs_diff": float(np.mean(list(diff_by_strength[strength].values()))),
                            **inter_summary,
                        }
                    )
                    rows.append(
                        {
                            "analysis": "local_inter_delta",
                            "variant": "all_branch_softmin",
                            "strength": float(strength),
                            "formula": formula,
                            "partition_penalty": float(partition_penalty),
                            "tau": float(tau),
                            "mean_abs_diff": float(np.mean(list(diff_by_strength[strength].values()))),
                            **all_summary,
                        }
                    )
                    log(
                        f"local formula={formula} part_pen={partition_penalty:g} tau={tau:g} strength={strength:g} "
                        f"inter_rho={inter_summary['rho']} all_rho={all_summary['rho']}"
                    )
                rows.append(
                    {
                        "analysis": "aggregate",
                        "variant": "inter_softmin",
                        "formula": formula,
                        "partition_penalty": float(partition_penalty),
                        "tau": float(tau),
                        "mean_local_delta_rho": float(np.mean(inter_rhos)) if inter_rhos else None,
                    }
                )
                rows.append(
                    {
                        "analysis": "aggregate",
                        "variant": "all_branch_softmin",
                        "formula": formula,
                        "partition_penalty": float(partition_penalty),
                        "tau": float(tau),
                        "mean_local_delta_rho": float(np.mean(all_rhos)) if all_rhos else None,
                    }
                )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": strengths,
            "block_sizes": block_sizes,
            "inter_block_sizes": inter_block_sizes,
            "intra_block_sizes": intra_block_sizes,
            "taus": taus,
            "formulas": formulas,
            "partition_penalties": partition_penalties,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
        },
        "rows": rows,
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        fieldnames = sorted({k for row in rows for k in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
