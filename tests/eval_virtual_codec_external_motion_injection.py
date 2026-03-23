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

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import _build_logger, _load_codec_from_checkpoint
from eval_virtual_codec_dpp_local_direction import _safe_spearman, build_vimeo_pairs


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
) -> tuple[int, str, int, int]:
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
    return idx, str(out_path), sizes[0], sizes[1]


def _load_gray_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)


def _extract_x264_motion_bundle(bitstream_path: Path) -> tuple[int, int, list, np.ndarray, np.ndarray]:
    container = av.open(str(bitstream_path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}
    frames = list(container.decode(stream))
    if len(frames) < 2:
        raise RuntimeError(f"expected 2 decoded frames in {bitstream_path}, got {len(frames)}")
    prev_frame = frames[0]
    frame = frames[1]
    mv_sd = None
    for sd in frame.side_data:
        if type(sd).__name__ == "MotionVectors":
            mv_sd = sd
            break
    if mv_sd is None:
        raise RuntimeError(f"no MotionVectors side-data found in {bitstream_path}")
    prev_y = prev_frame.to_ndarray(format="gray")
    cur_y = frame.to_ndarray(format="gray")
    return frame.width, frame.height, list(mv_sd), prev_y, cur_y


def _extract_x264_motion_vectors(bitstream_path: Path) -> tuple[int, int, list]:
    width, height, mvs, _prev_y, _cur_y = _extract_x264_motion_bundle(bitstream_path)
    return width, height, mvs


def _motion_vectors_to_grid(mvs, width: int, height: int, block: int) -> np.ndarray:
    gh = height // block
    gw = width // block
    field = np.zeros((gh, gw, 2), dtype=np.float32)
    weight = np.zeros((gh, gw, 1), dtype=np.float32)
    for mv in mvs:
        if mv.motion_scale == 0:
            continue
        vx = float(mv.motion_x) / float(mv.motion_scale)
        vy = float(mv.motion_y) / float(mv.motion_scale)
        x0 = int(round(float(mv.dst_x) - float(mv.w) / 2.0))
        x1 = int(round(float(mv.dst_x) + float(mv.w) / 2.0))
        y0 = int(round(float(mv.dst_y) - float(mv.h) / 2.0))
        y1 = int(round(float(mv.dst_y) + float(mv.h) / 2.0))
        gx0 = max(0, x0 // block)
        gx1 = min(gw, math.ceil(x1 / block))
        gy0 = max(0, y0 // block)
        gy1 = min(gh, math.ceil(y1 / block))
        for gy in range(gy0, gy1):
            cy0 = gy * block
            cy1 = cy0 + block
            oy = max(0, min(y1, cy1) - max(y0, cy0))
            if oy <= 0:
                continue
            for gx in range(gx0, gx1):
                cx0 = gx * block
                cx1 = cx0 + block
                ox = max(0, min(x1, cx1) - max(x0, cx0))
                area = float(ox * oy)
                if area <= 0:
                    continue
                field[gy, gx, 0] += vx * area
                field[gy, gx, 1] += vy * area
                weight[gy, gx, 0] += area
    valid = weight[..., 0] > 0
    field[valid] = field[valid] / weight[valid]
    return field


def _round_field(field: np.ndarray) -> np.ndarray:
    return np.rint(field).astype(np.int32)


def _clip_field(field: np.ndarray, radius: int) -> np.ndarray:
    return np.clip(field, -int(radius), int(radius)).astype(np.int32)


def _clip_field_float(field: np.ndarray, radius: int) -> np.ndarray:
    return np.clip(field, -float(radius), float(radius)).astype(np.float32)


def _predict_from_block_field(reference: torch.Tensor, offsets_hw2: np.ndarray, block: int) -> torch.Tensor:
    if reference.shape[0] != 1:
        raise ValueError("external motion injection expects batch size 1")
    gh, gw, _ = offsets_hw2.shape
    h = gh * block
    w = gw * block
    if reference.shape[-2] != h or reference.shape[-1] != w:
        raise ValueError(
            f"reference shape {tuple(reference.shape[-2:])} incompatible with offset grid {(gh, gw)} and block={block}"
        )
    pad_y = int(np.max(np.abs(offsets_hw2[..., 1])))
    pad_x = int(np.max(np.abs(offsets_hw2[..., 0])))
    ref_pad = F.pad(reference, (pad_x, pad_x, pad_y, pad_y), mode="replicate")
    pred_blocks = torch.zeros((1, block * block, gh * gw), device=reference.device, dtype=reference.dtype)
    field_flat = offsets_hw2.reshape(-1, 2)
    uniq, inv = np.unique(field_flat, axis=0, return_inverse=True)
    for group_idx, (dx, dy) in enumerate(uniq.tolist()):
        y0 = pad_y + int(dy)
        x0 = pad_x + int(dx)
        shifted = ref_pad[:, :, y0 : y0 + h, x0 : x0 + w]
        shifted_blocks = F.unfold(shifted, kernel_size=block, stride=block)
        mask = torch.from_numpy(inv == group_idx).to(device=reference.device)
        pred_blocks[:, :, mask] = shifted_blocks[:, :, mask]
    pred = F.fold(pred_blocks, output_size=(h, w), kernel_size=block, stride=block)
    return pred


def _predict_from_block_field_bilinear(reference: torch.Tensor, offsets_hw2: np.ndarray, block: int) -> torch.Tensor:
    if reference.shape[0] != 1:
        raise ValueError("external motion injection expects batch size 1")
    gh, gw, _ = offsets_hw2.shape
    h = gh * block
    w = gw * block
    if reference.shape[-2] != h or reference.shape[-1] != w:
        raise ValueError(
            f"reference shape {tuple(reference.shape[-2:])} incompatible with offset grid {(gh, gw)} and block={block}"
        )
    flow = (
        torch.from_numpy(offsets_hw2.astype(np.float32))
        .to(device=reference.device, dtype=reference.dtype)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    flow = flow.repeat_interleave(block, dim=2).repeat_interleave(block, dim=3)
    ys, xs = torch.meshgrid(
        torch.arange(h, device=reference.device, dtype=reference.dtype),
        torch.arange(w, device=reference.device, dtype=reference.dtype),
        indexing="ij",
    )
    sample_x = xs.unsqueeze(0).unsqueeze(0) + flow[:, 0:1]
    sample_y = ys.unsqueeze(0).unsqueeze(0) + flow[:, 1:2]
    if w > 1:
        grid_x = (sample_x / float(w - 1)) * 2.0 - 1.0
    else:
        grid_x = torch.zeros_like(sample_x)
    if h > 1:
        grid_y = (sample_y / float(h - 1)) * 2.0 - 1.0
    else:
        grid_y = torch.zeros_like(sample_y)
    grid = torch.stack((grid_x.squeeze(1), grid_y.squeeze(1)), dim=-1)
    pred = F.grid_sample(reference, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return pred


def _codec_stats_for_residual(codec: VirtualCodec, predicted: torch.Tensor, current: torch.Tensor, qp: int) -> dict[str, float]:
    residual = current - predicted
    transform = codec.transform(residual, qp=qp)
    entropy = codec.entropy(transform.quantized_subbands)
    return {
        "residual_abs_mean": float(residual.abs().mean().detach().cpu().item()),
        "coeff_bpp": float(entropy.bpp.mean().detach().cpu().item()),
        "q_hf_abs_mean": float(transform.quantized_subbands[:, 1:, :, :].abs().mean().detach().cpu().item()),
        "coeff_abs_mean": float(transform.quantized_subbands.abs().mean().detach().cpu().item()),
    }


def _mean_abs_log_gap(values: list[float], targets: list[float], eps: float = 1e-9) -> float:
    arr_v = np.array(values, dtype=np.float64)
    arr_t = np.array(targets, dtype=np.float64)
    return float(np.mean(np.abs(np.log(arr_v + eps) - np.log(arr_t + eps))))


def _mean_abs_gap(values: list[float], targets: list[float]) -> float:
    arr_v = np.array(values, dtype=np.float64)
    arr_t = np.array(targets, dtype=np.float64)
    return float(np.mean(np.abs(arr_v - arr_t)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inject x264 motion into VirtualCodec transform/entropy to isolate whether motion is the main culprit."
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_external_motion_injection"))
    parser.add_argument("--output-prefix", type=str, default="external_motion")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--quality-mode", type=str, choices=["crf", "qp"], default="qp")
    parser.add_argument("--quality-value", type=int, default=18)
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=50)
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
    log(
        f"pairs={len(pairs)} quality={args.quality_mode}{args.quality_value} "
        f"qp={args.qp} block={args.block_size}"
    )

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
            ): i
            for i, (prev, cur) in enumerate(pairs)
        }
        done = 0
        for fut in as_completed(futs):
            idx, out_path, _size_i, size_p = fut.result()
            bitstreams[idx] = Path(out_path)
            prev, cur = pairs[idx]
            img = Image.open(cur)
            w, h = img.size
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

    rows: list[dict[str, object]] = []
    for idx, (prev_path, cur_path) in enumerate(pairs):
        prev = _load_gray_tensor(prev_path, device=device)
        cur = _load_gray_tensor(cur_path, device=device)
        width, height, mvs = _extract_x264_motion_vectors(bitstreams[idx])
        x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
        x264_field_round = _round_field(x264_field)
        x264_field_clip = _clip_field(x264_field_round, radius=search_radius)
        x264_field_float_clip = _clip_field_float(x264_field, radius=search_radius)
        oob = np.logical_or(np.abs(x264_field_round[..., 0]) > search_radius, np.abs(x264_field_round[..., 1]) > search_radius)

        with torch.no_grad():
            out = codec(current=cur, previous=prev, qp=args.qp, mode="inter", block_size=args.block_size)
            default_stats = {
                "coeff_bpp": float(out.entropy.bpp.mean().detach().cpu().item()),
                "residual_abs_mean": float(out.residual.abs().mean().detach().cpu().item()),
                "q_hf_abs_mean": float(out.transform.quantized_subbands[:, 1:, :, :].abs().mean().detach().cpu().item()),
                "coeff_abs_mean": float(out.transform.quantized_subbands.abs().mean().detach().cpu().item()),
            }

            pred_round = _predict_from_block_field(prev, x264_field_round, block=args.block_size)
            pred_clip = _predict_from_block_field(prev, x264_field_clip, block=args.block_size)
            pred_subpel = _predict_from_block_field_bilinear(prev, x264_field, block=args.block_size)
            pred_subpel_clip = _predict_from_block_field_bilinear(prev, x264_field_float_clip, block=args.block_size)
            inj_round_stats = _codec_stats_for_residual(codec, predicted=pred_round, current=cur, qp=args.qp)
            inj_clip_stats = _codec_stats_for_residual(codec, predicted=pred_clip, current=cur, qp=args.qp)
            inj_subpel_stats = _codec_stats_for_residual(codec, predicted=pred_subpel, current=cur, qp=args.qp)
            inj_subpel_clip_stats = _codec_stats_for_residual(codec, predicted=pred_subpel_clip, current=cur, qp=args.qp)

        rows.append(
            {
                "index": idx,
                "x264_bpp": x264_bpp[idx],
                "x264_oob_frac_r12": float(np.mean(oob)),
                "vc_default_bpp": default_stats["coeff_bpp"],
                "inj_round_bpp": inj_round_stats["coeff_bpp"],
                "inj_clip_bpp": inj_clip_stats["coeff_bpp"],
                "inj_subpel_bpp": inj_subpel_stats["coeff_bpp"],
                "inj_subpel_clip_bpp": inj_subpel_clip_stats["coeff_bpp"],
                "vc_default_residual_abs_mean": default_stats["residual_abs_mean"],
                "inj_round_residual_abs_mean": inj_round_stats["residual_abs_mean"],
                "inj_clip_residual_abs_mean": inj_clip_stats["residual_abs_mean"],
                "inj_subpel_residual_abs_mean": inj_subpel_stats["residual_abs_mean"],
                "inj_subpel_clip_residual_abs_mean": inj_subpel_clip_stats["residual_abs_mean"],
                "vc_default_qhf_abs_mean": default_stats["q_hf_abs_mean"],
                "inj_round_qhf_abs_mean": inj_round_stats["q_hf_abs_mean"],
                "inj_clip_qhf_abs_mean": inj_clip_stats["q_hf_abs_mean"],
                "inj_subpel_qhf_abs_mean": inj_subpel_stats["q_hf_abs_mean"],
                "inj_subpel_clip_qhf_abs_mean": inj_subpel_clip_stats["q_hf_abs_mean"],
                "vc_default_coeff_abs_mean": default_stats["coeff_abs_mean"],
                "inj_round_coeff_abs_mean": inj_round_stats["coeff_abs_mean"],
                "inj_clip_coeff_abs_mean": inj_clip_stats["coeff_abs_mean"],
                "inj_subpel_coeff_abs_mean": inj_subpel_stats["coeff_abs_mean"],
                "inj_subpel_clip_coeff_abs_mean": inj_subpel_clip_stats["coeff_abs_mean"],
            }
        )

    x264_vals = [float(r["x264_bpp"]) for r in rows]
    default_vals = [float(r["vc_default_bpp"]) for r in rows]
    round_vals = [float(r["inj_round_bpp"]) for r in rows]
    clip_vals = [float(r["inj_clip_bpp"]) for r in rows]
    subpel_vals = [float(r["inj_subpel_bpp"]) for r in rows]
    subpel_clip_vals = [float(r["inj_subpel_clip_bpp"]) for r in rows]

    def _closer_frac(candidate: list[float], baseline: list[float]) -> float:
        c = np.abs(np.array(candidate) - np.array(x264_vals))
        b = np.abs(np.array(baseline) - np.array(x264_vals))
        return float(np.mean(c < b))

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
        },
        "summary": {
            "x264_bpp_mean": float(np.mean(x264_vals)),
            "x264_oob_frac_r12_mean": float(np.mean([float(r["x264_oob_frac_r12"]) for r in rows])),
            "vc_default_bpp_mean": float(np.mean(default_vals)),
            "inj_round_bpp_mean": float(np.mean(round_vals)),
            "inj_clip_bpp_mean": float(np.mean(clip_vals)),
            "inj_subpel_bpp_mean": float(np.mean(subpel_vals)),
            "inj_subpel_clip_bpp_mean": float(np.mean(subpel_clip_vals)),
            "rho_default_vs_x264": _safe_spearman(default_vals, x264_vals),
            "rho_inj_round_vs_x264": _safe_spearman(round_vals, x264_vals),
            "rho_inj_clip_vs_x264": _safe_spearman(clip_vals, x264_vals),
            "rho_inj_subpel_vs_x264": _safe_spearman(subpel_vals, x264_vals),
            "rho_inj_subpel_clip_vs_x264": _safe_spearman(subpel_clip_vals, x264_vals),
            "mean_abs_gap_default": _mean_abs_gap(default_vals, x264_vals),
            "mean_abs_gap_inj_round": _mean_abs_gap(round_vals, x264_vals),
            "mean_abs_gap_inj_clip": _mean_abs_gap(clip_vals, x264_vals),
            "mean_abs_gap_inj_subpel": _mean_abs_gap(subpel_vals, x264_vals),
            "mean_abs_gap_inj_subpel_clip": _mean_abs_gap(subpel_clip_vals, x264_vals),
            "mean_abs_log_gap_default": _mean_abs_log_gap(default_vals, x264_vals),
            "mean_abs_log_gap_inj_round": _mean_abs_log_gap(round_vals, x264_vals),
            "mean_abs_log_gap_inj_clip": _mean_abs_log_gap(clip_vals, x264_vals),
            "mean_abs_log_gap_inj_subpel": _mean_abs_log_gap(subpel_vals, x264_vals),
            "mean_abs_log_gap_inj_subpel_clip": _mean_abs_log_gap(subpel_clip_vals, x264_vals),
            "closer_frac_inj_round_vs_default": _closer_frac(round_vals, default_vals),
            "closer_frac_inj_clip_vs_default": _closer_frac(clip_vals, default_vals),
            "closer_frac_inj_subpel_vs_default": _closer_frac(subpel_vals, default_vals),
            "closer_frac_inj_subpel_clip_vs_default": _closer_frac(subpel_clip_vals, default_vals),
            "default_residual_abs_mean": float(np.mean([float(r["vc_default_residual_abs_mean"]) for r in rows])),
            "inj_round_residual_abs_mean": float(np.mean([float(r["inj_round_residual_abs_mean"]) for r in rows])),
            "inj_clip_residual_abs_mean": float(np.mean([float(r["inj_clip_residual_abs_mean"]) for r in rows])),
            "inj_subpel_residual_abs_mean": float(np.mean([float(r["inj_subpel_residual_abs_mean"]) for r in rows])),
            "inj_subpel_clip_residual_abs_mean": float(np.mean([float(r["inj_subpel_clip_residual_abs_mean"]) for r in rows])),
            "default_qhf_abs_mean": float(np.mean([float(r["vc_default_qhf_abs_mean"]) for r in rows])),
            "inj_round_qhf_abs_mean": float(np.mean([float(r["inj_round_qhf_abs_mean"]) for r in rows])),
            "inj_clip_qhf_abs_mean": float(np.mean([float(r["inj_clip_qhf_abs_mean"]) for r in rows])),
            "inj_subpel_qhf_abs_mean": float(np.mean([float(r["inj_subpel_qhf_abs_mean"]) for r in rows])),
            "inj_subpel_clip_qhf_abs_mean": float(np.mean([float(r["inj_subpel_clip_qhf_abs_mean"]) for r in rows])),
            "default_coeff_abs_mean": float(np.mean([float(r["vc_default_coeff_abs_mean"]) for r in rows])),
            "inj_round_coeff_abs_mean": float(np.mean([float(r["inj_round_coeff_abs_mean"]) for r in rows])),
            "inj_clip_coeff_abs_mean": float(np.mean([float(r["inj_clip_coeff_abs_mean"]) for r in rows])),
            "inj_subpel_coeff_abs_mean": float(np.mean([float(r["inj_subpel_coeff_abs_mean"]) for r in rows])),
            "inj_subpel_clip_coeff_abs_mean": float(np.mean([float(r["inj_subpel_clip_coeff_abs_mean"]) for r in rows])),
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
