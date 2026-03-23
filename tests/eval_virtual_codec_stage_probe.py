from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.rate_surrogate import extract_structured_rate_features
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _load_image_tensor,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_dpp_local_direction import (
    PairItem,
    _safe_spearman,
    build_vimeo_pairs,
    generate_variant_items,
    sign_agreement,
)


FEATURE_GROUPS = {
    "motion": ("mv_expected_l1", "residual_abs_mean"),
    "transform": ("q_hf_abs_mean", "q_nz_soft_ratio", "q_ge2_soft_ratio"),
    "entropy": ("coeff_bpp",),
}


def collect_stage_rows(
    *,
    codec: VirtualCodec,
    items: list[PairItem],
    qp: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, float]]:
    cur = torch.stack([_load_image_tensor(item.image_path) for item in items], dim=0)
    ref = torch.stack([_load_image_tensor(item.reference_path) for item in items], dim=0)
    loader = DataLoader(TensorDataset(cur, ref), batch_size=batch_size, shuffle=False, num_workers=0)
    rows: list[dict[str, float]] = []
    offset = 0
    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for batch, refs in loader:
            batch = batch.to(device)
            refs = refs.to(device)
            out = codec(current=batch, previous=refs, qp=qp, mode="inter")
            feats = extract_structured_rate_features(out).to_dict()
            batch_actual = batch.shape[0]
            for i in range(batch_actual):
                rows.append(
                    {
                        "index": float(items[offset + i].index),
                        "coeff_bpp": float(feats["coeff_bpp"][i].cpu().item()),
                        "mv_expected_l1": float(feats["mv_expected_l1"][i].cpu().item()),
                        "q_hf_abs_mean": float(feats["q_hf_abs_mean"][i].cpu().item()),
                        "q_nz_soft_ratio": float(feats["q_nz_soft_ratio"][i].cpu().item()),
                        "q_ge2_soft_ratio": float(feats["q_ge2_soft_ratio"][i].cpu().item()),
                        "residual_abs_mean": float(feats["residual_abs_mean"][i].cpu().item()),
                    }
                )
            offset += batch_actual
    return rows


def _feature_delta_summary(
    *,
    feature_name: str,
    base_rows: dict[int, dict[str, float]],
    cur_rows: dict[int, dict[str, float]],
    base_x264: dict[int, float],
    cur_x264: dict[int, float],
) -> dict[str, float | None]:
    indices = sorted(base_x264.keys())
    x264_delta = [float(cur_x264[idx] - base_x264[idx]) for idx in indices]
    feature_delta = [float(cur_rows[idx][feature_name] - base_rows[idx][feature_name]) for idx in indices]
    sign = sign_agreement(feature_delta, x264_delta)
    return {
        "mean_x264_delta_bpp": float(np.mean(x264_delta)),
        "mean_feature_delta": float(np.mean(feature_delta)),
        "rho_delta_vs_x264": _safe_spearman(feature_delta, x264_delta),
        "sign_agreement": float(sign["agreement"]),
        "sign_count": int(sign["count"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Probe where Virtual Codec local-rate mismatch appears by splitting motion, "
            "transform, and entropy features around a real DPP checkpoint."
        )
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="DPP checkpoint with preprocessor.")
    parser.add_argument("--resume-entropy", type=Path, required=True, help="Virtual codec entropy checkpoint.")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_stage_probe"))
    parser.add_argument("--output-prefix", type=str, default="stage_probe")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    log(f"loaded pairs: {len(pairs)}")
    strengths = [float(s) for s in args.strengths]
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=strengths,
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    x264_bpp_by_strength: dict[float, dict[int, float]] = {}
    rows_by_strength: dict[float, dict[int, dict[str, float]]] = {}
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
        rows = collect_stage_rows(
            codec=codec,
            items=items,
            qp=args.qp,
            batch_size=args.batch_size,
            device=device,
        )
        rows_by_strength[strength] = {int(row["index"]): row for row in rows}

    base_strength = strengths[0]
    base_x264 = x264_bpp_by_strength[base_strength]
    base_rows = rows_by_strength[base_strength]

    results: list[dict[str, object]] = []
    grouped: dict[str, dict[str, list[float]]] = {
        stage: {name: [] for name in FEATURE_GROUPS[stage]} for stage in FEATURE_GROUPS
    }

    for strength in strengths[1:]:
        cur_x264 = x264_bpp_by_strength[strength]
        cur_rows = rows_by_strength[strength]
        mean_abs = float(np.mean(list(diff_by_strength[strength].values())))
        for stage, feature_names in FEATURE_GROUPS.items():
            for feature_name in feature_names:
                summary = _feature_delta_summary(
                    feature_name=feature_name,
                    base_rows=base_rows,
                    cur_rows=cur_rows,
                    base_x264=base_x264,
                    cur_x264=cur_x264,
                )
                rho = summary["rho_delta_vs_x264"]
                if rho is not None:
                    grouped[stage][feature_name].append(float(rho))
                results.append(
                    {
                        "strength": float(strength),
                        "mean_dpp_abs_diff": mean_abs,
                        "stage": stage,
                        "feature": feature_name,
                        **summary,
                    }
                )
                log(
                    f"strength={strength:g} stage={stage} feature={feature_name} "
                    f"rho={rho} sign={summary['sign_agreement']}"
                )

    aggregate = {
        stage: {
            feature_name: {
                "mean_strength_rho": (
                    float(np.mean(rhos)) if len(rhos) > 0 else None
                )
            }
            for feature_name, rhos in feature_map.items()
        }
        for stage, feature_map in grouped.items()
    }

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": strengths,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "aggregate": aggregate,
        "results": results,
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
