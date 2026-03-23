from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_dpp_local_direction import (
    PairItem,
    _safe_spearman,
    build_vimeo_pairs,
    collect_vc_stats,
    sign_agreement,
)


def _load_gray_array(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _save_gray_array(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(out, mode="L").save(path)


def _gaussian_blur(arr: np.ndarray, radius: float) -> np.ndarray:
    img = Image.fromarray(np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8), mode="L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0


def _variant_specs() -> list[dict[str, object]]:
    def blur_blend(arr: np.ndarray, amount: float) -> np.ndarray:
        blur = _gaussian_blur(arr, radius=1.0)
        return np.clip((1.0 - amount) * arr + amount * blur, 0.0, 1.0)

    def unsharp(arr: np.ndarray, amount: float) -> np.ndarray:
        blur = _gaussian_blur(arr, radius=1.0)
        return np.clip(arr + amount * (arr - blur), 0.0, 1.0)

    def contrast(arr: np.ndarray, amount: float) -> np.ndarray:
        return np.clip(0.5 + (arr - 0.5) * (1.0 + amount), 0.0, 1.0)

    return [
        {"name": "identity", "fn": lambda arr: arr},
        {"name": "blur_0p4", "fn": lambda arr: blur_blend(arr, 0.4)},
        {"name": "blur_0p8", "fn": lambda arr: blur_blend(arr, 0.8)},
        {"name": "unsharp_0p2", "fn": lambda arr: unsharp(arr, 0.2)},
        {"name": "unsharp_0p4", "fn": lambda arr: unsharp(arr, 0.4)},
        {"name": "contrast_0p04", "fn": lambda arr: contrast(arr, 0.04)},
        {"name": "contrast_0p08", "fn": lambda arr: contrast(arr, 0.08)},
    ]


def generate_variant_items(
    *,
    pairs: list[tuple[Path, Path]],
    out_dir: Path,
    variant_names: set[str] | None,
    log,
) -> tuple[dict[str, list[PairItem]], dict[str, dict[int, float]]]:
    variant_items: dict[str, list[PairItem]] = {}
    diff_by_variant: dict[str, dict[int, float]] = {}
    for spec in _variant_specs():
        name = str(spec["name"])
        if variant_names is not None and name not in variant_names:
            continue
        fn = spec["fn"]
        items: list[PairItem] = []
        diffs: dict[int, float] = {}
        variant_dir = out_dir / name
        log(f"generate handcrafted variant={name}")
        for idx, (prev_path, cur_path) in enumerate(pairs):
            prev = _load_gray_array(prev_path)
            cur = _load_gray_array(cur_path)
            prev_out = fn(prev)
            cur_out = fn(cur)
            prev_png = variant_dir / f"{idx:04d}_ref.png"
            cur_png = variant_dir / f"{idx:04d}_cur.png"
            _save_gray_array(prev_out, prev_png)
            _save_gray_array(cur_out, cur_png)
            diff = float(np.mean(np.abs(prev_out - prev)) + np.mean(np.abs(cur_out - cur))) / 2.0
            diffs[idx] = diff
            items.append(PairItem(index=idx, group="vimeo", image_path=cur_png, reference_path=prev_png))
        variant_items[name] = items
        diff_by_variant[name] = diffs
    return variant_items, diff_by_variant


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe local x264 vs VirtualCodec direction on handcrafted perturbations around identity."
    )
    parser.add_argument("--source-list", type=Path, default=Path("artifacts/vimeo50_source_list.txt"))
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_local_perturbations"))
    parser.add_argument("--output-prefix", type=str, default="local_perturb")
    parser.add_argument("--variants", type=str, nargs="*", default=None)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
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
    selected = None if args.variants is None else set(args.variants)
    variant_items, diff_by_variant = generate_variant_items(
        pairs=pairs,
        out_dir=args.work_dir / "variants",
        variant_names=selected,
        log=log,
    )
    if "identity" not in variant_items:
        raise ValueError("identity variant must be included")

    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    x264_bpp_by_variant: dict[str, dict[int, float]] = {}
    vc_rows_by_variant: dict[str, dict[int, dict[str, float]]] = {}
    for name, items in variant_items.items():
        log(f"x264 encode variant={name}")
        x264_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_{name}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        x264_bpp_by_variant[name] = {
            int(item.index): float(
                x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        vc_rows = collect_vc_stats(
            codec=codec,
            items=items,
            qp=args.qp,
            batch_size=args.batch_size,
            device=device,
        )
        vc_rows_by_variant[name] = {int(row["index"]): row for row in vc_rows}

    base_x264 = x264_bpp_by_variant["identity"]
    base_vc = vc_rows_by_variant["identity"]
    results: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for name in variant_items:
        if name == "identity":
            continue
        cur_x264 = x264_bpp_by_variant[name]
        cur_vc = vc_rows_by_variant[name]
        indices = sorted(base_x264.keys())
        x264_delta = [float(cur_x264[idx] - base_x264[idx]) for idx in indices]
        coeff_delta = [float(cur_vc[idx]["coeff_bpp"] - base_vc[idx]["coeff_bpp"]) for idx in indices]
        hybrid_delta = [
            float(
                (cur_vc[idx]["coeff_bpp"] + args.alpha * cur_vc[idx]["mv_cost"])
                - (base_vc[idx]["coeff_bpp"] + args.alpha * base_vc[idx]["mv_cost"])
            )
            for idx in indices
        ]
        abs_diff = [float(diff_by_variant[name][idx]) for idx in indices]
        coeff_sign = sign_agreement(coeff_delta, x264_delta)
        hybrid_sign = sign_agreement(hybrid_delta, x264_delta)
        row = {
            "variant": name,
            "mean_abs_diff": float(np.mean(abs_diff)),
            "mean_x264_delta_bpp": float(np.mean(x264_delta)),
            "mean_coeff_delta_bpp": float(np.mean(coeff_delta)),
            "mean_hybrid_delta_bpp": float(np.mean(hybrid_delta)),
            "rho_coeff_delta_vs_x264": _safe_spearman(coeff_delta, x264_delta),
            "rho_hybrid_delta_vs_x264": _safe_spearman(hybrid_delta, x264_delta),
            "coeff_sign_agreement": float(coeff_sign["agreement"]),
            "coeff_sign_count": int(coeff_sign["count"]),
            "hybrid_sign_agreement": float(hybrid_sign["agreement"]),
            "hybrid_sign_count": int(hybrid_sign["count"]),
        }
        results.append(row)
        for idx, x_d, c_d, h_d, a_d in zip(indices, x264_delta, coeff_delta, hybrid_delta, abs_diff):
            detail_rows.append(
                {
                    "variant": name,
                    "index": int(idx),
                    "abs_diff": float(a_d),
                    "x264_delta_bpp": float(x_d),
                    "coeff_delta_bpp": float(c_d),
                    "hybrid_delta_bpp": float(h_d),
                }
            )
        log(
            f"variant={name} abs={row['mean_abs_diff']:.6f} "
            f"rho_coeff={row['rho_coeff_delta_vs_x264']} "
            f"rho_hybrid={row['rho_hybrid_delta_vs_x264']}"
        )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "variants": list(variant_items.keys()),
            "qp": int(args.qp),
            "crf": int(args.crf),
            "alpha": float(args.alpha),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "results": results,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    detail_path = args.work_dir / f"{args.output_prefix}.detail.csv"
    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
