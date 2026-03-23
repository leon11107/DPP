from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.rate_surrogate import (
    DEFAULT_FEATURE_SCALES,
    FEATURE_NAMES,
    StructuredRateSurrogate,
    extract_structured_rate_features,
    fit_structured_rate_surrogate,
    surrogate_bpp_from_record,
)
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
    generate_variant_items as generate_dpp_variants,
    sign_agreement,
)
from eval_virtual_codec_local_perturbations import (
    generate_variant_items as generate_handcrafted_variants,
)


def collect_feature_rows(
    *,
    codec: VirtualCodec,
    items: list[PairItem],
    qp: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, float | int | str]]:
    cur = torch.stack([_load_image_tensor(item.image_path) for item in items], dim=0)
    ref = torch.stack([_load_image_tensor(item.reference_path) for item in items], dim=0)
    loader = DataLoader(TensorDataset(cur, ref), batch_size=batch_size, shuffle=False, num_workers=0)
    rows: list[dict[str, float | int | str]] = []
    offset = 0
    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for batch, refs in loader:
            batch = batch.to(device)
            refs = refs.to(device)
            out = codec(current=batch, previous=refs, qp=qp, mode="inter")
            feats = extract_structured_rate_features(out)
            feat_dict = feats.to_dict()
            batch_size_actual = batch.shape[0]
            for i in range(batch_size_actual):
                item = items[offset + i]
                row: dict[str, float | int | str] = {
                    "index": int(item.index),
                    "group": str(item.group),
                    "coeff_only_bpp": float(out.entropy.bpp[i].cpu().item()),
                    "hybrid_0p1_bpp": float(
                        out.entropy.bpp[i].cpu().item() + 0.1 * feat_dict["mv_expected_l1"][i].cpu().item()
                    ),
                }
                for name in FEATURE_NAMES:
                    row[name] = float(feat_dict[name][i].cpu().item())
                rows.append(row)
            offset += batch_size_actual
    return rows


def _absolute_design(rows: list[dict[str, float | int | str]], scales: dict[str, float]) -> np.ndarray:
    cols = []
    for name in FEATURE_NAMES:
        vals = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        cols.append(np.clip(vals, a_min=0.0, a_max=None) * float(scales[name]))
    return np.stack(cols, axis=1)


def fit_delta_anchored_surrogate(
    *,
    rows_by_variant: dict[str, dict[int, dict[str, float | int | str]]],
    x264_bpp_by_variant: dict[str, dict[int, float]],
    fit_indices: list[int],
    scales: dict[str, float] | None = None,
) -> StructuredRateSurrogate:
    used_scales = {
        name: float((DEFAULT_FEATURE_SCALES if scales is None else scales)[name]) for name in FEATURE_NAMES
    }
    base_rows = rows_by_variant["identity"]
    base_x = x264_bpp_by_variant["identity"]

    delta_features: list[list[float]] = []
    delta_targets: list[float] = []
    absolute_rows: list[dict[str, float | int | str]] = []
    absolute_targets: list[float] = []

    for variant, rows in rows_by_variant.items():
        for idx in fit_indices:
            row = rows[idx]
            absolute_rows.append(row)
            absolute_targets.append(float(x264_bpp_by_variant[variant][idx]))
            if variant == "identity":
                continue
            base_row = base_rows[idx]
            delta_features.append(
                [
                    (float(row[name]) - float(base_row[name])) * used_scales[name]
                    for name in FEATURE_NAMES
                ]
            )
            delta_targets.append(float(x264_bpp_by_variant[variant][idx] - base_x[idx]))

    x_delta = np.asarray(delta_features, dtype=np.float64)
    y_delta = np.asarray(delta_targets, dtype=np.float64)
    weights, _ = nnls(x_delta, y_delta)

    x_abs = _absolute_design(absolute_rows, used_scales)
    y_abs = np.asarray(absolute_targets, dtype=np.float64)
    bias = float(np.mean(y_abs - x_abs @ weights))
    bias = max(0.0, bias)
    return StructuredRateSurrogate(
        bias=bias,
        weights={name: float(weights[i]) for i, name in enumerate(FEATURE_NAMES)},
        scales=used_scales,
        transform="additive_nnls",
    )


def _evaluate_absolute(
    *,
    rows_by_variant: dict[str, dict[int, dict[str, float | int | str]]],
    x264_bpp_by_variant: dict[str, dict[int, float]],
    eval_indices: list[int],
    models: dict[str, StructuredRateSurrogate | None],
) -> dict[str, object]:
    results: dict[str, object] = {}
    for model_name, surrogate in models.items():
        pred: list[float] = []
        target: list[float] = []
        for variant, rows in rows_by_variant.items():
            for idx in eval_indices:
                row = rows[idx]
                if surrogate is None:
                    if model_name == "coeff_only":
                        pred.append(float(row["coeff_only_bpp"]))
                    elif model_name == "hybrid_0p1":
                        pred.append(float(row["hybrid_0p1_bpp"]))
                    else:
                        raise ValueError(f"unknown baseline model: {model_name}")
                else:
                    pred.append(surrogate_bpp_from_record(row, surrogate))
                target.append(float(x264_bpp_by_variant[variant][idx]))
        results[model_name] = {"rho_abs_vs_x264": _safe_spearman(pred, target)}
    return results


def _evaluate_local_direction(
    *,
    rows_by_variant: dict[str, dict[int, dict[str, float | int | str]]],
    x264_bpp_by_variant: dict[str, dict[int, float]],
    eval_indices: list[int],
    models: dict[str, StructuredRateSurrogate | None],
) -> dict[str, object]:
    base_rows = rows_by_variant["identity"]
    base_x264 = x264_bpp_by_variant["identity"]
    out: dict[str, object] = {}
    for model_name, surrogate in models.items():
        per_variant: dict[str, object] = {}
        rho_vals: list[float] = []
        sign_vals: list[float] = []
        for variant, rows in rows_by_variant.items():
            if variant == "identity":
                continue
            x_delta = [float(x264_bpp_by_variant[variant][idx] - base_x264[idx]) for idx in eval_indices]
            if surrogate is None:
                if model_name == "coeff_only":
                    pred_delta = [float(rows[idx]["coeff_only_bpp"]) - float(base_rows[idx]["coeff_only_bpp"]) for idx in eval_indices]
                elif model_name == "hybrid_0p1":
                    pred_delta = [float(rows[idx]["hybrid_0p1_bpp"]) - float(base_rows[idx]["hybrid_0p1_bpp"]) for idx in eval_indices]
                else:
                    raise ValueError(f"unknown baseline model: {model_name}")
            else:
                pred_delta = [
                    surrogate_bpp_from_record(rows[idx], surrogate) - surrogate_bpp_from_record(base_rows[idx], surrogate)
                    for idx in eval_indices
                ]
            rho = _safe_spearman(pred_delta, x_delta)
            sign = sign_agreement(pred_delta, x_delta)
            per_variant[variant] = {
                "mean_x264_delta_bpp": float(np.mean(x_delta)),
                "mean_pred_delta_bpp": float(np.mean(pred_delta)),
                "rho_delta_vs_x264": rho,
                "sign_agreement": float(sign["agreement"]),
                "sign_count": int(sign["count"]),
            }
            if rho is not None:
                rho_vals.append(float(rho))
            if sign["count"] > 0:
                sign_vals.append(float(sign["agreement"]))
        out[model_name] = {
            "per_variant": per_variant,
            "mean_variant_rho": float(np.mean(rho_vals)) if rho_vals else None,
            "mean_variant_sign_agreement": float(np.mean(sign_vals)) if sign_vals else None,
        }
    return out


def _evaluate_dpp_checkpoint(
    *,
    checkpoint: Path,
    codec: VirtualCodec,
    resume_entropy: Path,
    pairs: list[tuple[Path, Path]],
    qp: int,
    crf: int,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    workers: int,
    batch_size: int,
    device: torch.device,
    work_dir: Path,
    output_prefix: str,
    models: dict[str, StructuredRateSurrogate | None],
    log,
) -> dict[str, object]:
    variant_items, _ = generate_dpp_variants(
        pairs=pairs,
        checkpoint=checkpoint,
        strengths=[0.0, 0.5, 1.0, 2.0],
        out_dir=work_dir / "variants",
        device=device,
        log=log,
    )
    x264_bpp_by_strength: dict[str, dict[int, float]] = {}
    rows_by_strength: dict[str, dict[int, dict[str, float | int | str]]] = {}
    for strength, items in variant_items.items():
        s_key = f"{float(strength):g}"
        x264_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=crf,
            preset="veryslow",
            workers=max(1, int(workers)),
            bitstream_dir=work_dir / f"x264_s{s_key}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        x264_bpp_by_strength[s_key] = {
            int(item.index): float(
                x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        rows = collect_feature_rows(
            codec=codec,
            items=items,
            qp=qp,
            batch_size=batch_size,
            device=device,
        )
        rows_by_strength[s_key] = {int(row["index"]): row for row in rows}

    base_key = "0"
    base_x = x264_bpp_by_strength[base_key]
    base_rows = rows_by_strength[base_key]
    indices = sorted(base_x.keys())
    model_summary: dict[str, object] = {}
    for model_name, surrogate in models.items():
        per_strength: dict[str, object] = {}
        rho_vals: list[float] = []
        sign_vals: list[float] = []
        for s_key in ("0.5", "1", "2"):
            cur_x = x264_bpp_by_strength[s_key]
            cur_rows = rows_by_strength[s_key]
            x_delta = [float(cur_x[idx] - base_x[idx]) for idx in indices]
            if surrogate is None:
                if model_name == "coeff_only":
                    pred_delta = [float(cur_rows[idx]["coeff_only_bpp"]) - float(base_rows[idx]["coeff_only_bpp"]) for idx in indices]
                elif model_name == "hybrid_0p1":
                    pred_delta = [float(cur_rows[idx]["hybrid_0p1_bpp"]) - float(base_rows[idx]["hybrid_0p1_bpp"]) for idx in indices]
                else:
                    raise ValueError(f"unknown baseline model: {model_name}")
            else:
                pred_delta = [
                    surrogate_bpp_from_record(cur_rows[idx], surrogate) - surrogate_bpp_from_record(base_rows[idx], surrogate)
                    for idx in indices
                ]
            rho = _safe_spearman(pred_delta, x_delta)
            sign = sign_agreement(pred_delta, x_delta)
            per_strength[s_key] = {
                "mean_x264_delta_bpp": float(np.mean(x_delta)),
                "mean_pred_delta_bpp": float(np.mean(pred_delta)),
                "rho_delta_vs_x264": rho,
                "sign_agreement": float(sign["agreement"]),
                "sign_count": int(sign["count"]),
            }
            if rho is not None:
                rho_vals.append(float(rho))
            if sign["count"] > 0:
                sign_vals.append(float(sign["agreement"]))
        model_summary[model_name] = {
            "per_strength": per_strength,
            "mean_strength_rho": float(np.mean(rho_vals)) if rho_vals else None,
            "mean_strength_sign_agreement": float(np.mean(sign_vals)) if sign_vals else None,
        }
    return model_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and validate a structured VirtualCodec rate surrogate with theory-grounded "
            "coeff/mv/sparsity/activity components."
        )
    )
    parser.add_argument("--source-list", type=Path, default=Path("artifacts/vimeo50_source_list.txt"))
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--dpp-checkpoints", type=Path, nargs="*", default=[])
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_structured_rate"))
    parser.add_argument("--output-prefix", type=str, default="structured_rate")
    parser.add_argument("--fit-parity", type=str, choices=("even", "odd"), default="even")
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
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
    handcrafted_items, _ = generate_handcrafted_variants(
        pairs=pairs,
        out_dir=args.work_dir / "handcrafted_variants",
        variant_names=None,
        log=log,
    )

    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    handcrafted_x264: dict[str, dict[int, float]] = {}
    handcrafted_rows: dict[str, dict[int, dict[str, float | int | str]]] = {}
    for variant, items in handcrafted_items.items():
        log(f"x264 encode handcrafted variant={variant}")
        x264_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_{variant}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        handcrafted_x264[variant] = {
            int(item.index): float(
                x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        rows = collect_feature_rows(
            codec=codec,
            items=items,
            qp=args.qp,
            batch_size=args.batch_size,
            device=device,
        )
        handcrafted_rows[variant] = {int(row["index"]): row for row in rows}

    all_indices = sorted(handcrafted_rows["identity"].keys())
    fit_indices = [idx for idx in all_indices if idx % 2 == (0 if args.fit_parity == "even" else 1)]
    eval_indices = [idx for idx in all_indices if idx not in fit_indices]
    log(f"fit_indices={len(fit_indices)} eval_indices={len(eval_indices)} fit_parity={args.fit_parity}")

    fit_records = [
        handcrafted_rows[variant][idx]
        for variant in handcrafted_rows
        for idx in fit_indices
    ]
    fit_targets = [
        handcrafted_x264[variant][idx]
        for variant in handcrafted_rows
        for idx in fit_indices
    ]

    surrogates = {
        "delta_anchored_additive": fit_delta_anchored_surrogate(
            rows_by_variant=handcrafted_rows,
            x264_bpp_by_variant=handcrafted_x264,
            fit_indices=fit_indices,
        ),
        "absolute_additive": fit_structured_rate_surrogate(
            fit_records,
            fit_targets,
            transform="additive_nnls",
        ),
        "absolute_log1p": fit_structured_rate_surrogate(
            fit_records,
            fit_targets,
            transform="log1p_nnls",
        ),
    }
    model_map: dict[str, StructuredRateSurrogate | None] = {
        "coeff_only": None,
        "hybrid_0p1": None,
        **surrogates,
    }

    handcrafted_abs = _evaluate_absolute(
        rows_by_variant=handcrafted_rows,
        x264_bpp_by_variant=handcrafted_x264,
        eval_indices=eval_indices,
        models=model_map,
    )
    handcrafted_local = _evaluate_local_direction(
        rows_by_variant=handcrafted_rows,
        x264_bpp_by_variant=handcrafted_x264,
        eval_indices=eval_indices,
        models=model_map,
    )

    dpp_eval: dict[str, object] = {}
    for ckpt in args.dpp_checkpoints:
        ckpt_name = ckpt.stem
        log(f"evaluate dpp checkpoint={ckpt_name}")
        dpp_eval[ckpt_name] = _evaluate_dpp_checkpoint(
            checkpoint=ckpt,
            codec=codec,
            resume_entropy=args.resume_entropy,
            pairs=pairs,
            qp=args.qp,
            crf=args.crf,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            workers=args.workers,
            batch_size=args.batch_size,
            device=device,
            work_dir=args.work_dir / ckpt_name,
            output_prefix=ckpt_name,
            models=model_map,
            log=log,
        )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "resume_entropy": str(args.resume_entropy),
            "dpp_checkpoints": [str(p) for p in args.dpp_checkpoints],
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "fit_parity": args.fit_parity,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "surrogates": {name: surrogate.to_dict() for name, surrogate in surrogates.items()},
        "handcrafted_absolute": handcrafted_abs,
        "handcrafted_local": handcrafted_local,
        "dpp_local": dpp_eval,
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    csv_rows: list[dict[str, object]] = []
    for model_name, metrics in handcrafted_local.items():
        for variant, row in metrics["per_variant"].items():
            csv_rows.append(
                {
                    "domain": "handcrafted_local",
                    "model": model_name,
                    "item": variant,
                    "mean_x264_delta_bpp": row["mean_x264_delta_bpp"],
                    "mean_pred_delta_bpp": row["mean_pred_delta_bpp"],
                    "rho_delta_vs_x264": row["rho_delta_vs_x264"],
                    "sign_agreement": row["sign_agreement"],
                }
            )
    for ckpt_name, ckpt_summary in dpp_eval.items():
        for model_name, metrics in ckpt_summary.items():
            for strength, row in metrics["per_strength"].items():
                csv_rows.append(
                    {
                        "domain": f"dpp_local:{ckpt_name}",
                        "model": model_name,
                        "item": strength,
                        "mean_x264_delta_bpp": row["mean_x264_delta_bpp"],
                        "mean_pred_delta_bpp": row["mean_pred_delta_bpp"],
                        "rho_delta_vs_x264": row["rho_delta_vs_x264"],
                        "sign_agreement": row["sign_agreement"],
                    }
                )
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
