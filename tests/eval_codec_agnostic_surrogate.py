from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.rate_surrogate import (
    DEFAULT_CODEC_AGNOSTIC_SURROGATE,
    DEFAULT_DELTA_ANCHORED_SURROGATE,
    DEFAULT_FEATURE_SCALES,
    FEATURE_NAMES,
    StructuredRateSurrogate,
    extract_structured_rate_features,
    surrogate_bpp_from_record,
)
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _load_image_tensor,
    _resolve_ffprobe,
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


CODECS = ("x264", "x265", "av1")


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\nstderr:\n{result.stderr.strip()}")


def _run_capture(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\nstderr:\n{result.stderr.strip()}")
    return result.stdout


def _make_encode_cmd(
    *,
    codec_name: str,
    ffmpeg_bin: str,
    image_path: str,
    reference_path: str,
    out_path: str,
    vc_mode: str,
    crf: int,
) -> tuple[list[str], str]:
    if codec_name == "x264":
        bitstream_ext = ".h264"
        if vc_mode == "inter":
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                reference_path,
                "-i",
                image_path,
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
                "veryslow",
                "-crf",
                str(crf),
                "-g",
                "999",
                "-keyint_min",
                "999",
                "-sc_threshold",
                "0",
                "-bf",
                "0",
                "-f",
                "h264",
                out_path,
            ]
        else:
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                image_path,
                "-frames:v",
                "1",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryslow",
                "-crf",
                str(crf),
                "-f",
                "h264",
                out_path,
            ]
        return cmd, bitstream_ext

    if codec_name == "x265":
        bitstream_ext = ".hevc"
        if vc_mode == "inter":
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                reference_path,
                "-i",
                image_path,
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
                "libx265",
                "-preset",
                "slow",
                "-crf",
                str(crf),
                "-x265-params",
                "keyint=999:min-keyint=999:scenecut=0:bframes=0",
                "-f",
                "hevc",
                out_path,
            ]
        else:
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                image_path,
                "-frames:v",
                "1",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                "-c:v",
                "libx265",
                "-preset",
                "slow",
                "-crf",
                str(crf),
                "-f",
                "hevc",
                out_path,
            ]
        return cmd, bitstream_ext

    if codec_name == "av1":
        bitstream_ext = ".ivf"
        if vc_mode == "inter":
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                reference_path,
                "-i",
                image_path,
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
                "libaom-av1",
                "-cpu-used",
                "4",
                "-crf",
                str(crf),
                "-b:v",
                "0",
                "-g",
                "999",
                "-lag-in-frames",
                "0",
                "-auto-alt-ref",
                "0",
                "-f",
                "ivf",
                out_path,
            ]
        else:
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                image_path,
                "-frames:v",
                "1",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                "-c:v",
                "libaom-av1",
                "-cpu-used",
                "4",
                "-crf",
                str(crf),
                "-b:v",
                "0",
                "-lag-in-frames",
                "0",
                "-auto-alt-ref",
                "0",
                "-f",
                "ivf",
                out_path,
            ]
        return cmd, bitstream_ext

    raise ValueError(f"unsupported codec_name: {codec_name}")


def _probe_bytes_worker(
    *,
    idx: int,
    codec_name: str,
    image_path: str,
    reference_path: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    bitstream_dir: str,
    vc_mode: str,
) -> tuple[int, int]:
    suffix = {"x264": ".h264", "x265": ".hevc", "av1": ".ivf"}[codec_name]
    out_path = str(Path(bitstream_dir) / f"{idx:06d}{suffix}")
    cmd, _ = _make_encode_cmd(
        codec_name=codec_name,
        ffmpeg_bin=ffmpeg_bin,
        image_path=image_path,
        reference_path=reference_path,
        out_path=out_path,
        vc_mode=vc_mode,
        crf=crf,
    )
    _run(cmd)
    if vc_mode == "inter":
        probe_cmd = [
            ffprobe_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_packets",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=size",
            "-of",
            "csv=p=0",
            out_path,
        ]
        packet_lines = [line.strip() for line in _run_capture(probe_cmd).splitlines() if line.strip()]
        if len(packet_lines) < 2:
            raise RuntimeError(f"expected >=2 packets for inter encode of {out_path}, got {len(packet_lines)}")
        return idx, int(packet_lines[-1])
    return idx, int(Path(out_path).stat().st_size)


def compute_codec_bytes(
    *,
    codec_name: str,
    items: list[PairItem],
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    workers: int,
    bitstream_dir: Path,
    keep_bitstreams: bool,
    vc_mode: str,
    log,
) -> dict[int, int]:
    bitstream_dir.mkdir(parents=True, exist_ok=True)
    total = len(items)
    done = 0
    results: dict[int, int] = {}
    log(f"start {codec_name} encoding: total={total}, crf={crf}, workers={workers}, mode={vc_mode}")
    if workers <= 1:
        for item in items:
            idx, num_bytes = _probe_bytes_worker(
                idx=int(item.index),
                codec_name=codec_name,
                image_path=str(item.image_path),
                reference_path=str(item.reference_path),
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                crf=crf,
                bitstream_dir=str(bitstream_dir),
                vc_mode=vc_mode,
            )
            results[idx] = num_bytes
            done += 1
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [
                ex.submit(
                    _probe_bytes_worker,
                    idx=int(item.index),
                    codec_name=codec_name,
                    image_path=str(item.image_path),
                    reference_path=str(item.reference_path),
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    crf=crf,
                    bitstream_dir=str(bitstream_dir),
                    vc_mode=vc_mode,
                )
                for item in items
            ]
            for fut in as_completed(futures):
                idx, num_bytes = fut.result()
                results[idx] = num_bytes
                done += 1
    if not keep_bitstreams:
        for p in bitstream_dir.iterdir():
            if p.is_file():
                p.unlink()
    return results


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
            bs = batch.shape[0]
            for i in range(bs):
                item = items[offset + i]
                row: dict[str, float | int | str] = {
                    "index": int(item.index),
                    "group": str(item.group),
                }
                for name in FEATURE_NAMES:
                    row[name] = float(feat_dict[name][i].cpu().item())
                rows.append(row)
            offset += bs
    return rows


def fit_multi_codec_delta_surrogate(
    *,
    rows_by_variant: dict[str, dict[int, dict[str, float | int | str]]],
    codec_target_by_variant: dict[str, dict[str, dict[int, float]]],
    fit_indices: list[int],
) -> StructuredRateSurrogate:
    base_rows = rows_by_variant["identity"]
    delta_features: list[list[float]] = []
    delta_targets: list[float] = []
    scales = dict(DEFAULT_FEATURE_SCALES)
    for codec_name in CODECS:
        base_targets = codec_target_by_variant[codec_name]["identity"]
        for variant, rows in rows_by_variant.items():
            if variant == "identity":
                continue
            cur_targets = codec_target_by_variant[codec_name][variant]
            for idx in fit_indices:
                delta_features.append(
                    [
                        (float(rows[idx][name]) - float(base_rows[idx][name])) * scales[name]
                        for name in FEATURE_NAMES
                    ]
                )
                delta_targets.append(float(cur_targets[idx] - base_targets[idx]))
    from scipy.optimize import nnls

    x = np.asarray(delta_features, dtype=np.float64)
    y = np.asarray(delta_targets, dtype=np.float64)
    weights, _ = nnls(x, y)
    return StructuredRateSurrogate(
        bias=0.0,
        weights={name: float(weights[i]) for i, name in enumerate(FEATURE_NAMES)},
        scales=scales,
        transform="additive_nnls",
    )


def _predict_row_bpp(
    row: dict[str, float | int | str],
    *,
    model_name: str,
    surrogate: StructuredRateSurrogate | None,
) -> float:
    if surrogate is None:
        coeff_bpp = float(row["coeff_bpp"])
        if model_name == "coeff_only":
            return coeff_bpp
        if model_name == "hybrid_0p1":
            return coeff_bpp + 0.1 * float(row["mv_expected_l1"])
        raise ValueError(f"unknown baseline model: {model_name}")
    return surrogate_bpp_from_record(row, surrogate)


def evaluate_local_direction(
    *,
    rows_by_variant: dict[str, dict[int, dict[str, float | int | str]]],
    codec_target_by_variant: dict[str, dict[str, dict[int, float]]],
    eval_indices: list[int],
    models: dict[str, StructuredRateSurrogate | None],
) -> dict[str, object]:
    base_rows = rows_by_variant["identity"]
    out: dict[str, object] = {}
    for codec_name in CODECS:
        base_targets = codec_target_by_variant[codec_name]["identity"]
        codec_results: dict[str, object] = {}
        for model_name, surrogate in models.items():
            per_variant: dict[str, object] = {}
            rho_vals: list[float] = []
            sign_vals: list[float] = []
            for variant, rows in rows_by_variant.items():
                if variant == "identity":
                    continue
                cur_targets = codec_target_by_variant[codec_name][variant]
                x_delta = [float(cur_targets[idx] - base_targets[idx]) for idx in eval_indices]
                pred_delta = [
                    _predict_row_bpp(rows[idx], model_name=model_name, surrogate=surrogate)
                    - _predict_row_bpp(base_rows[idx], model_name=model_name, surrogate=surrogate)
                    for idx in eval_indices
                ]
                rho = _safe_spearman(pred_delta, x_delta)
                sign = sign_agreement(pred_delta, x_delta)
                per_variant[variant] = {
                    "mean_codec_delta_bpp": float(np.mean(x_delta)),
                    "mean_pred_delta_bpp": float(np.mean(pred_delta)),
                    "rho_delta_vs_codec": rho,
                    "sign_agreement": float(sign["agreement"]),
                    "sign_count": int(sign["count"]),
                }
                if rho is not None:
                    rho_vals.append(float(rho))
                if sign["count"] > 0:
                    sign_vals.append(float(sign["agreement"]))
            codec_results[model_name] = {
                "per_variant": per_variant,
                "mean_variant_rho": float(np.mean(rho_vals)) if rho_vals else None,
                "mean_variant_sign_agreement": float(np.mean(sign_vals)) if sign_vals else None,
            }
        out[codec_name] = codec_results
    return out


def _bpp_from_bytes(items: list[PairItem], bytes_map: dict[int, int]) -> dict[int, float]:
    out: dict[int, float] = {}
    for item in items:
        width, height = _encoded_frame_shape(item.image_path)
        out[int(item.index)] = float(bytes_map[int(item.index)] * 8.0 / (width * height))
    return out


def _evaluate_dpp_checkpoint(
    *,
    checkpoint: Path,
    codec: VirtualCodec,
    codec_crfs: dict[str, int],
    ffmpeg_bin: str,
    ffprobe_bin: str,
    qp: int,
    workers: int,
    batch_size: int,
    device: torch.device,
    pairs: list[tuple[Path, Path]],
    work_dir: Path,
    models: dict[str, StructuredRateSurrogate | None],
    log,
) -> dict[str, object]:
    strengths = [0.0, 0.5, 1.0, 2.0]
    variant_items, diff_by_strength = generate_dpp_variants(
        pairs=pairs,
        checkpoint=checkpoint,
        strengths=strengths,
        out_dir=work_dir / "variants",
        device=device,
        log=log,
    )
    rows_by_strength: dict[str, dict[int, dict[str, float | int | str]]] = {}
    for strength, items in variant_items.items():
        s_key = f"{float(strength):g}"
        rows = collect_feature_rows(codec=codec, items=items, qp=qp, batch_size=batch_size, device=device)
        rows_by_strength[s_key] = {int(row["index"]): row for row in rows}

    codec_target_by_strength: dict[str, dict[str, dict[int, float]]] = {name: {} for name in CODECS}
    for codec_name in CODECS:
        for strength, items in variant_items.items():
            s_key = f"{float(strength):g}"
            bytes_map = compute_codec_bytes(
                codec_name=codec_name,
                items=items,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                crf=codec_crfs[codec_name],
                workers=max(1, int(workers)),
                bitstream_dir=work_dir / f"{codec_name}_s{s_key}",
                keep_bitstreams=False,
                vc_mode="inter",
                log=log,
            )
            codec_target_by_strength[codec_name][s_key] = _bpp_from_bytes(items, bytes_map)

    base_rows = rows_by_strength["0"]
    indices = sorted(base_rows.keys())
    summary: dict[str, object] = {
        "mean_dpp_abs_diff": {
            f"{float(strength):g}": float(np.mean(list(diff_by_strength[float(strength)].values())))
            for strength in strengths
        }
    }
    for codec_name in CODECS:
        base_targets = codec_target_by_strength[codec_name]["0"]
        codec_results: dict[str, object] = {}
        for model_name, surrogate in models.items():
            per_strength: dict[str, object] = {}
            rho_vals: list[float] = []
            sign_vals: list[float] = []
            for s_key in ("0.5", "1", "2"):
                cur_targets = codec_target_by_strength[codec_name][s_key]
                cur_rows = rows_by_strength[s_key]
                x_delta = [float(cur_targets[idx] - base_targets[idx]) for idx in indices]
                pred_delta = [
                    _predict_row_bpp(cur_rows[idx], model_name=model_name, surrogate=surrogate)
                    - _predict_row_bpp(base_rows[idx], model_name=model_name, surrogate=surrogate)
                    for idx in indices
                ]
                rho = _safe_spearman(pred_delta, x_delta)
                sign = sign_agreement(pred_delta, x_delta)
                per_strength[s_key] = {
                    "mean_codec_delta_bpp": float(np.mean(x_delta)),
                    "mean_pred_delta_bpp": float(np.mean(pred_delta)),
                    "rho_delta_vs_codec": rho,
                    "sign_agreement": float(sign["agreement"]),
                    "sign_count": int(sign["count"]),
                }
                if rho is not None:
                    rho_vals.append(float(rho))
                if sign["count"] > 0:
                    sign_vals.append(float(sign["agreement"]))
            codec_results[model_name] = {
                "per_strength": per_strength,
                "mean_strength_rho": float(np.mean(rho_vals)) if rho_vals else None,
                "mean_strength_sign_agreement": float(np.mean(sign_vals)) if sign_vals else None,
            }
        summary[codec_name] = codec_results
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a codec-agnostic local-direction surrogate over x264/x265/AV1 handcrafted perturbations."
    )
    parser.add_argument("--source-list", type=Path, default=Path("artifacts/vimeo50_source_list.txt"))
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--dpp-checkpoints", type=Path, nargs="*", default=[])
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/codec_agnostic_surrogate"))
    parser.add_argument("--output-prefix", type=str, default="codec_agnostic")
    parser.add_argument("--fit-parity", choices=("even", "odd"), default="even")
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf-x264", type=int, default=18)
    parser.add_argument("--crf-x265", type=int, default=22)
    parser.add_argument("--crf-av1", type=int, default=32)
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
    handcrafted_items, _ = generate_handcrafted_variants(
        pairs=pairs,
        out_dir=args.work_dir / "variants",
        variant_names=None,
        log=log,
    )

    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)
    rows_by_variant: dict[str, dict[int, dict[str, float | int | str]]] = {}
    for variant, items in handcrafted_items.items():
        rows = collect_feature_rows(codec=codec, items=items, qp=args.qp, batch_size=args.batch_size, device=device)
        rows_by_variant[variant] = {int(row["index"]): row for row in rows}

    codec_crfs = {"x264": int(args.crf_x264), "x265": int(args.crf_x265), "av1": int(args.crf_av1)}
    codec_target_by_variant: dict[str, dict[str, dict[int, float]]] = {name: {} for name in CODECS}
    for codec_name in CODECS:
        for variant, items in handcrafted_items.items():
            bit_dir = args.work_dir / f"{codec_name}_{variant}"
            bytes_map = compute_codec_bytes(
                codec_name=codec_name,
                items=items,
                ffmpeg_bin=args.ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                crf=codec_crfs[codec_name],
                workers=max(1, int(args.workers)),
                bitstream_dir=bit_dir,
                keep_bitstreams=False,
                vc_mode="inter",
                log=log,
            )
            codec_target_by_variant[codec_name][variant] = {
                int(item.index): float(
                    bytes_map[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
                )
                for item in items
            }

    all_indices = sorted(rows_by_variant["identity"].keys())
    fit_indices = [idx for idx in all_indices if idx % 2 == (0 if args.fit_parity == "even" else 1)]
    eval_indices = [idx for idx in all_indices if idx not in fit_indices]
    surrogate = fit_multi_codec_delta_surrogate(
        rows_by_variant=rows_by_variant,
        codec_target_by_variant=codec_target_by_variant,
        fit_indices=fit_indices,
    )
    model_map: dict[str, StructuredRateSurrogate | None] = {
        "coeff_only": None,
        "hybrid_0p1": None,
        "x264_delta_anchored": DEFAULT_DELTA_ANCHORED_SURROGATE,
        "codec_agnostic_default": DEFAULT_CODEC_AGNOSTIC_SURROGATE,
        "codec_agnostic_fit": surrogate,
    }
    eval_summary = evaluate_local_direction(
        rows_by_variant=rows_by_variant,
        codec_target_by_variant=codec_target_by_variant,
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
            codec_crfs=codec_crfs,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            qp=args.qp,
            workers=args.workers,
            batch_size=args.batch_size,
            device=device,
            pairs=pairs,
            work_dir=args.work_dir / ckpt_name,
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
            "crf_by_codec": codec_crfs,
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "surrogates": {
            "codec_agnostic_fit": surrogate.to_dict(),
            "codec_agnostic_default": DEFAULT_CODEC_AGNOSTIC_SURROGATE.to_dict(),
            "x264_delta_anchored": DEFAULT_DELTA_ANCHORED_SURROGATE.to_dict(),
        },
        "handcrafted_local": eval_summary,
        "dpp_local": dpp_eval,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    rows: list[dict[str, object]] = []
    for codec_name, codec_eval in eval_summary.items():
        for model_name, model_eval in codec_eval.items():
            for variant, row in model_eval["per_variant"].items():
                rows.append(
                    {
                        "domain": "handcrafted_local",
                        "codec": codec_name,
                        "model": model_name,
                        "item": variant,
                        "mean_codec_delta_bpp": row["mean_codec_delta_bpp"],
                        "mean_pred_delta_bpp": row["mean_pred_delta_bpp"],
                        "rho_delta_vs_codec": row["rho_delta_vs_codec"],
                        "sign_agreement": row["sign_agreement"],
                    }
                )
    for ckpt_name, ckpt_eval in dpp_eval.items():
        for codec_name in CODECS:
            codec_models = ckpt_eval[codec_name]
            for model_name, model_eval in codec_models.items():
                for strength, row in model_eval["per_strength"].items():
                    rows.append(
                        {
                            "domain": f"dpp_local:{ckpt_name}",
                            "codec": codec_name,
                            "model": model_name,
                            "item": strength,
                            "mean_codec_delta_bpp": row["mean_codec_delta_bpp"],
                            "mean_pred_delta_bpp": row["mean_pred_delta_bpp"],
                            "rho_delta_vs_codec": row["rho_delta_vs_codec"],
                            "sign_agreement": row["sign_agreement"],
                        }
                    )
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
