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
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import _build_logger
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
) -> tuple[int, str]:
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
        "-f",
        "h264",
        str(out_path),
    ]
    _run(cmd)
    return idx, str(out_path)


def _load_gray_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)


def _extract_x264_motion_vectors(bitstream_path: Path):
    container = av.open(str(bitstream_path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}
    frames = list(container.decode(stream))
    if len(frames) < 2:
        raise RuntimeError(f"expected 2 decoded frames in {bitstream_path}, got {len(frames)}")
    frame = frames[1]
    mv_sd = None
    for sd in frame.side_data:
        if type(sd).__name__ == "MotionVectors":
            mv_sd = sd
            break
    if mv_sd is None:
        raise RuntimeError(f"no MotionVectors side-data found in {bitstream_path}")
    return frame.width, frame.height, list(mv_sd)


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


def _vc_field_yx_to_xy(field: np.ndarray) -> np.ndarray:
    if field.ndim != 3 or field.shape[-1] != 2:
        raise ValueError(f"expected [H, W, 2] field, got {field.shape}")
    # MotionPredictor offsets are stored as (dy, dx). X264 side-data is interpreted as (dx, dy).
    return np.stack((field[..., 1], field[..., 0]), axis=-1).astype(np.float32)


def _field_roughness(field: np.ndarray) -> float:
    vals = []
    if field.shape[1] > 1:
        vals.append(np.mean(np.abs(field[:, 1:, :] - field[:, :-1, :])))
    if field.shape[0] > 1:
        vals.append(np.mean(np.abs(field[1:, :, :] - field[:-1, :, :])))
    return float(np.mean(vals)) if vals else 0.0


def _field_stats(field: np.ndarray) -> dict[str, float]:
    mv_l1 = np.abs(field).sum(axis=2)
    return {
        "mv_l1_mean": float(np.mean(mv_l1)),
        "zero_frac": float(np.mean(mv_l1 < 0.5)),
        "roughness": _field_roughness(field),
    }


def _block_reduce(arr: np.ndarray, block: int) -> np.ndarray:
    h, w = arr.shape
    gh = h // block
    gw = w // block
    return arr[: gh * block, : gw * block].reshape(gh, block, gw, block).mean(axis=(1, 3)).astype(np.float32)


def _block_gradient_map(frame: np.ndarray, block: int) -> np.ndarray:
    gx = np.abs(np.diff(frame, axis=1, append=frame[:, -1:]))
    gy = np.abs(np.diff(frame, axis=0, append=frame[-1:, :]))
    grad = gx + gy
    return _block_reduce(grad, block=block)


def _block_variance_map(frame: np.ndarray, block: int) -> np.ndarray:
    h, w = frame.shape
    gh = h // block
    gw = w // block
    blocks = frame[: gh * block, : gw * block].reshape(gh, block, gw, block)
    return blocks.var(axis=(1, 3)).astype(np.float32)


def _epe_map(vc_field: np.ndarray, x264_field: np.ndarray) -> np.ndarray:
    diff = vc_field - x264_field
    return np.sqrt(np.sum(diff * diff, axis=2)).astype(np.float32)


def _angular_error_map(vc_field: np.ndarray, x264_field: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    vc_norm = np.linalg.norm(vc_field, axis=2)
    x_norm = np.linalg.norm(x264_field, axis=2)
    valid = (vc_norm > eps) & (x_norm > eps)
    angle = np.full(vc_norm.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        dot = np.sum(vc_field * x264_field, axis=2)
        denom = np.clip(vc_norm * x_norm, eps, None)
        cos = np.clip(dot / denom, -1.0, 1.0)
        angle[valid] = np.arccos(cos[valid]).astype(np.float32)
    return angle, valid


def _zero_mismatch_maps(vc_field: np.ndarray, x264_field: np.ndarray, zero_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vc_zero = np.linalg.norm(vc_field, axis=2) < zero_thr
    x264_zero = np.linalg.norm(x264_field, axis=2) < zero_thr
    x0_v1 = x264_zero & (~vc_zero)
    x1_v0 = (~x264_zero) & vc_zero
    mismatch = np.zeros(vc_zero.shape, dtype=np.float32)
    mismatch[x0_v1] = 1.0
    mismatch[x1_v0] = 2.0
    return x0_v1, x1_v0, mismatch


def _rank_corr_map(a: np.ndarray, b: np.ndarray) -> float | None:
    aa = a.reshape(-1)
    bb = b.reshape(-1)
    return _safe_spearman(aa.tolist(), bb.tolist())


def _top_overlap(a: np.ndarray, b: np.ndarray, quantile: float = 0.8) -> float:
    ta = np.quantile(a, quantile)
    tb = np.quantile(b, quantile)
    ma = a >= ta
    mb = b >= tb
    return float(np.mean(ma & mb))


def _texture_split_ratio(metric_map: np.ndarray, texture_map: np.ndarray, quantile: float = 0.25) -> float | None:
    lo = np.quantile(texture_map, quantile)
    hi = np.quantile(texture_map, 1.0 - quantile)
    low_vals = metric_map[texture_map <= lo]
    high_vals = metric_map[texture_map >= hi]
    if low_vals.size == 0 or high_vals.size == 0:
        return None
    denom = float(np.mean(low_vals))
    if abs(denom) < 1e-9:
        return None
    return float(np.mean(high_vals) / denom)


def _save_case_visualization(
    *,
    image: np.ndarray,
    x264_field: np.ndarray,
    vc_field: np.ndarray,
    grad_map: np.ndarray,
    epe_map: np.ndarray,
    angular_map: np.ndarray,
    zero_mismatch_map: np.ndarray,
    out_path: Path,
    title: str,
    block: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image.shape
    gh, gw = epe_map.shape
    ys = np.arange(gh) * block + block / 2.0
    xs = np.arange(gw) * block + block / 2.0
    xx, yy = np.meshgrid(xs, ys)
    stride = max(1, int(round(max(gh, gw) / 40.0)))
    sl = (slice(None, None, stride), slice(None, None, stride))
    diff_field = x264_field - vc_field
    ang_deg = np.degrees(angular_map)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10), constrained_layout=True)
    fig.suptitle(title)

    ax = axes[0, 0]
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title("Current Y")
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(xx[sl], yy[sl], x264_field[..., 0][sl], x264_field[..., 1][sl], color="tab:red", angles="xy", scale_units="xy", scale=1.0, width=0.002)
    ax.set_title("x264 MV")
    ax.axis("off")

    ax = axes[0, 2]
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(xx[sl], yy[sl], vc_field[..., 0][sl], vc_field[..., 1][sl], color="tab:blue", angles="xy", scale_units="xy", scale=1.0, width=0.002)
    ax.set_title("VC MV")
    ax.axis("off")

    ax = axes[0, 3]
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(xx[sl], yy[sl], diff_field[..., 0][sl], diff_field[..., 1][sl], color="tab:orange", angles="xy", scale_units="xy", scale=1.0, width=0.002)
    ax.set_title("x264 - VC")
    ax.axis("off")

    ax = axes[1, 0]
    im = ax.imshow(epe_map, cmap="inferno")
    ax.set_title("EPE")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    im = ax.imshow(ang_deg, cmap="magma", vmin=0.0, vmax=180.0)
    ax.set_title("Angular Error (deg)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 2]
    im = ax.imshow(zero_mismatch_map, cmap="viridis", vmin=0.0, vmax=2.0)
    ax.set_title("Zero Mismatch\n0=agree 1=x264 zero/vc nz 2=x264 nz/vc zero")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 3]
    im = ax.imshow(grad_map, cmap="cividis")
    ax.set_title("Block Gradient")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _vc_motion_fields(codec: VirtualCodec, current: torch.Tensor, reference: torch.Tensor) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    motion = codec.motion
    out = motion.forward_inter(current, reference)
    if out.expected_field is not None:
        exp_field = out.expected_field[0].detach().cpu().numpy().astype(np.float32)
    else:
        probs = out.probs
        offsets = out.offsets.to(device=current.device, dtype=current.dtype)
        grid_h = current.shape[-2] // motion.block_size
        grid_w = current.shape[-1] // motion.block_size
        exp_offsets = (probs.unsqueeze(-1) * offsets.view(1, offsets.shape[0], 1, 2)).sum(dim=1)
        exp_field = exp_offsets[0].reshape(grid_h, grid_w, 2).detach().cpu().numpy().astype(np.float32)
    if out.best_field is not None:
        best_field = out.best_field[0].detach().cpu().numpy().astype(np.float32)
    else:
        probs = out.probs
        offsets = out.offsets.to(device=current.device, dtype=current.dtype)
        grid_h = current.shape[-2] // motion.block_size
        grid_w = current.shape[-1] // motion.block_size
        best_idx = probs.argmax(dim=1)
        best_offsets = offsets[best_idx]
        best_field = best_offsets[0].reshape(grid_h, grid_w, 2).detach().cpu().numpy().astype(np.float32)
    exp_field = _vc_field_yx_to_xy(exp_field)
    best_field = _vc_field_yx_to_xy(best_field)
    probs = out.probs
    info = {
        "mean_max_prob": float(probs.max(dim=1).values.mean().detach().cpu().item()),
        "mean_entropy": float((-(probs.clamp_min(1e-9) * probs.clamp_min(1e-9).log()).sum(dim=1).mean()).detach().cpu().item()),
        "effective_support": float((-(probs.clamp_min(1e-9) * probs.clamp_min(1e-9).log()).sum(dim=1).mean()).exp().detach().cpu().item()),
    }
    return exp_field, best_field, info


def _vector_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    aa = a.reshape(-1)
    bb = b.reshape(-1)
    if np.allclose(aa, aa[0]) or np.allclose(bb, bb[0]):
        return None
    rho = _safe_spearman(aa.tolist(), bb.tolist())
    return None if rho is None else float(rho)


def _config_specs() -> list[tuple[str, dict[str, object]]]:
    return [
        ("current_default", {}),
        ("satd_only", {"motion_cost_mode": "satd"}),
        (
            "satd_adaptive_zero",
            {
                "motion_cost_mode": "satd",
                "motion_adaptive_nonzero_bias_strength": 1.0,
            },
        ),
        (
            "satd_subpel",
            {
                "motion_cost_mode": "satd",
                "motion_inter_subpel_refine": True,
            },
        ),
        (
            "satd_subpel_adaptive_zero",
            {
                "motion_cost_mode": "satd",
                "motion_inter_subpel_refine": True,
                "motion_adaptive_nonzero_bias_strength": 1.0,
            },
        ),
        ("soft_top9", {"motion_hard": False, "motion_topk": 9}),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Align x264 exported motion vectors with VirtualCodec inter motion fields.")
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/x264_vc_motion_alignment"))
    parser.add_argument("--output-prefix", type=str, default="motion_align")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--quality-mode", type=str, choices=["crf", "qp"], default="qp")
    parser.add_argument("--quality-value", type=int, default=18)
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--visualize-topk", type=int, default=3)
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
    log(f"pairs={len(pairs)} quality={args.quality_mode}{args.quality_value} block={args.block_size}")

    bitstreams: dict[int, Path] = {}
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
            idx, out_path = fut.result()
            bitstreams[idx] = Path(out_path)
            done += 1
            if done == 1 or done % 10 == 0 or done == len(futs):
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (len(futs) - done)
                log(f"encode {done}/{len(futs)} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    config_rows: list[dict[str, object]] = []
    summary_configs: list[dict[str, object]] = []
    for name, cfg in _config_specs():
        log(f"config={name}")
        codec = VirtualCodec(block_size=args.block_size, block_sizes=(args.block_size,), **cfg).to(device).eval()
        pair_rows: list[dict[str, object]] = []
        for idx, (prev_path, cur_path) in enumerate(pairs):
            width, height, mvs = _extract_x264_motion_vectors(bitstreams[idx])
            x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
            prev = _load_gray_tensor(prev_path, device=device)
            cur = _load_gray_tensor(cur_path, device=device)
            cur_np = cur[0, 0].detach().cpu().numpy().astype(np.float32)
            exp_field, best_field, info = _vc_motion_fields(codec, cur, prev)
            xstats = _field_stats(x264_field)
            estats = _field_stats(exp_field)
            bstats = _field_stats(best_field)
            epe_exp = _epe_map(exp_field, x264_field)
            epe_best = _epe_map(best_field, x264_field)
            ang_exp, ang_exp_valid = _angular_error_map(exp_field, x264_field)
            ang_best, ang_best_valid = _angular_error_map(best_field, x264_field)
            x0_v1_exp, x1_v0_exp, zero_mismatch_exp = _zero_mismatch_maps(exp_field, x264_field)
            x0_v1_best, x1_v0_best, zero_mismatch_best = _zero_mismatch_maps(best_field, x264_field)
            grad_map = _block_gradient_map(cur_np, block=args.block_size)
            var_map = _block_variance_map(cur_np, block=args.block_size)
            grad_corr_exp = _rank_corr_map(grad_map, epe_exp)
            grad_corr_best = _rank_corr_map(grad_map, epe_best)
            var_corr_exp = _rank_corr_map(var_map, epe_exp)
            var_corr_best = _rank_corr_map(var_map, epe_best)
            top_grad_overlap_exp = _top_overlap(epe_exp, grad_map)
            top_grad_overlap_best = _top_overlap(epe_best, grad_map)
            textured_ratio_exp = _texture_split_ratio(epe_exp, grad_map)
            textured_ratio_best = _texture_split_ratio(epe_best, grad_map)
            row = {
                "config": name,
                "index": idx,
                "x264_mv_l1_mean": xstats["mv_l1_mean"],
                "x264_zero_frac": xstats["zero_frac"],
                "x264_roughness": xstats["roughness"],
                "vc_exp_mv_l1_mean": estats["mv_l1_mean"],
                "vc_exp_zero_frac": estats["zero_frac"],
                "vc_exp_roughness": estats["roughness"],
                "vc_best_mv_l1_mean": bstats["mv_l1_mean"],
                "vc_best_zero_frac": bstats["zero_frac"],
                "vc_best_roughness": bstats["roughness"],
                "field_mae_exp": float(np.mean(np.abs(exp_field - x264_field))),
                "field_mae_best": float(np.mean(np.abs(best_field - x264_field))),
                "field_rho_exp": _vector_corr(exp_field, x264_field),
                "field_rho_best": _vector_corr(best_field, x264_field),
                "epe_exp_mean": float(np.mean(epe_exp)),
                "epe_best_mean": float(np.mean(epe_best)),
                "angular_exp_deg_mean": None if not np.any(ang_exp_valid) else float(np.degrees(np.nanmean(ang_exp))),
                "angular_best_deg_mean": None if not np.any(ang_best_valid) else float(np.degrees(np.nanmean(ang_best))),
                "angular_exp_valid_frac": float(np.mean(ang_exp_valid)),
                "angular_best_valid_frac": float(np.mean(ang_best_valid)),
                "x264_zero_vc_nonzero_exp": float(np.mean(x0_v1_exp)),
                "x264_nonzero_vc_zero_exp": float(np.mean(x1_v0_exp)),
                "x264_zero_vc_nonzero_best": float(np.mean(x0_v1_best)),
                "x264_nonzero_vc_zero_best": float(np.mean(x1_v0_best)),
                "grad_epe_corr_exp": grad_corr_exp,
                "grad_epe_corr_best": grad_corr_best,
                "var_epe_corr_exp": var_corr_exp,
                "var_epe_corr_best": var_corr_best,
                "top_epe_top_grad_overlap_exp": top_grad_overlap_exp,
                "top_epe_top_grad_overlap_best": top_grad_overlap_best,
                "textured_flat_epe_ratio_exp": textured_ratio_exp,
                "textured_flat_epe_ratio_best": textured_ratio_best,
                "mean_max_prob": info["mean_max_prob"],
                "mean_entropy": info["mean_entropy"],
                "effective_support": info["effective_support"],
            }
            pair_rows.append(row)
            config_rows.append(row)

            row["_vis"] = {
                "image": cur_np,
                "x264_field": x264_field,
                "exp_field": exp_field,
                "best_field": best_field,
                "grad_map": grad_map,
                "epe_exp": epe_exp,
                "epe_best": epe_best,
                "ang_exp": ang_exp,
                "ang_best": ang_best,
                "zero_mismatch_exp": zero_mismatch_exp,
                "zero_mismatch_best": zero_mismatch_best,
            }

        def _vals(key: str) -> list[float]:
            return [float(r[key]) for r in pair_rows]

        summary = {
            "name": name,
            "params": cfg,
            "x264_mv_l1_mean": float(np.mean(_vals("x264_mv_l1_mean"))),
            "x264_zero_frac": float(np.mean(_vals("x264_zero_frac"))),
            "x264_roughness": float(np.mean(_vals("x264_roughness"))),
            "vc_exp_mv_l1_mean": float(np.mean(_vals("vc_exp_mv_l1_mean"))),
            "vc_exp_zero_frac": float(np.mean(_vals("vc_exp_zero_frac"))),
            "vc_exp_roughness": float(np.mean(_vals("vc_exp_roughness"))),
            "vc_best_mv_l1_mean": float(np.mean(_vals("vc_best_mv_l1_mean"))),
            "vc_best_zero_frac": float(np.mean(_vals("vc_best_zero_frac"))),
            "vc_best_roughness": float(np.mean(_vals("vc_best_roughness"))),
            "field_mae_exp_mean": float(np.mean(_vals("field_mae_exp"))),
            "field_mae_best_mean": float(np.mean(_vals("field_mae_best"))),
            "field_rho_exp_mean": float(np.mean([v for v in [r["field_rho_exp"] for r in pair_rows] if v is not None])),
            "field_rho_best_mean": float(np.mean([v for v in [r["field_rho_best"] for r in pair_rows] if v is not None])),
            "epe_exp_mean": float(np.mean(_vals("epe_exp_mean"))),
            "epe_best_mean": float(np.mean(_vals("epe_best_mean"))),
            "angular_exp_deg_mean": float(np.mean([v for v in [r["angular_exp_deg_mean"] for r in pair_rows] if v is not None])),
            "angular_best_deg_mean": float(np.mean([v for v in [r["angular_best_deg_mean"] for r in pair_rows] if v is not None])),
            "x264_zero_vc_nonzero_exp_mean": float(np.mean(_vals("x264_zero_vc_nonzero_exp"))),
            "x264_nonzero_vc_zero_exp_mean": float(np.mean(_vals("x264_nonzero_vc_zero_exp"))),
            "x264_zero_vc_nonzero_best_mean": float(np.mean(_vals("x264_zero_vc_nonzero_best"))),
            "x264_nonzero_vc_zero_best_mean": float(np.mean(_vals("x264_nonzero_vc_zero_best"))),
            "rho_mv_l1_exp_vs_x264": _safe_spearman(_vals("vc_exp_mv_l1_mean"), _vals("x264_mv_l1_mean")),
            "rho_mv_l1_best_vs_x264": _safe_spearman(_vals("vc_best_mv_l1_mean"), _vals("x264_mv_l1_mean")),
            "rho_zero_exp_vs_x264": _safe_spearman(_vals("vc_exp_zero_frac"), _vals("x264_zero_frac")),
            "rho_zero_best_vs_x264": _safe_spearman(_vals("vc_best_zero_frac"), _vals("x264_zero_frac")),
            "rho_rough_exp_vs_x264": _safe_spearman(_vals("vc_exp_roughness"), _vals("x264_roughness")),
            "rho_rough_best_vs_x264": _safe_spearman(_vals("vc_best_roughness"), _vals("x264_roughness")),
            "mean_grad_epe_corr_exp": float(np.mean([v for v in [r["grad_epe_corr_exp"] for r in pair_rows] if v is not None])),
            "mean_grad_epe_corr_best": float(np.mean([v for v in [r["grad_epe_corr_best"] for r in pair_rows] if v is not None])),
            "mean_var_epe_corr_exp": float(np.mean([v for v in [r["var_epe_corr_exp"] for r in pair_rows] if v is not None])),
            "mean_var_epe_corr_best": float(np.mean([v for v in [r["var_epe_corr_best"] for r in pair_rows] if v is not None])),
            "mean_top_epe_top_grad_overlap_exp": float(np.mean(_vals("top_epe_top_grad_overlap_exp"))),
            "mean_top_epe_top_grad_overlap_best": float(np.mean(_vals("top_epe_top_grad_overlap_best"))),
            "mean_textured_flat_epe_ratio_exp": float(np.mean([v for v in [r["textured_flat_epe_ratio_exp"] for r in pair_rows] if v is not None])),
            "mean_textured_flat_epe_ratio_best": float(np.mean([v for v in [r["textured_flat_epe_ratio_best"] for r in pair_rows] if v is not None])),
            "mean_max_prob": float(np.mean(_vals("mean_max_prob"))),
            "effective_support": float(np.mean(_vals("effective_support"))),
        }
        summary_configs.append(summary)
        log(
            f"config={name} epe_exp={summary['epe_exp_mean']:.4f} ang_exp={summary['angular_exp_deg_mean']:.2f} "
            f"field_mae_exp={summary['field_mae_exp_mean']:.4f} "
            f"rho_mv_l1_exp={summary['rho_mv_l1_exp_vs_x264']} rho_rough_exp={summary['rho_rough_exp_vs_x264']} "
            f"maxp={summary['mean_max_prob']:.4f} eff={summary['effective_support']:.2f}"
        )

        vis_dir = args.work_dir / "visuals" / name
        top_rows = sorted(pair_rows, key=lambda r: float(r["epe_exp_mean"]), reverse=True)[: max(0, int(args.visualize_topk))]
        for rank, row in enumerate(top_rows, start=1):
            vis = row["_vis"]
            _save_case_visualization(
                image=vis["image"],
                x264_field=vis["x264_field"],
                vc_field=vis["exp_field"],
                grad_map=vis["grad_map"],
                epe_map=vis["epe_exp"],
                angular_map=vis["ang_exp"],
                zero_mismatch_map=vis["zero_mismatch_exp"],
                out_path=vis_dir / f"rank{rank:02d}_idx{int(row['index']):04d}.png",
                title=(
                    f"{name} idx={int(row['index'])} "
                    f"EPE={float(row['epe_exp_mean']):.3f} "
                    f"ang={float(row['angular_exp_deg_mean']) if row['angular_exp_deg_mean'] is not None else float('nan'):.1f}deg"
                ),
                block=args.block_size,
            )

        for row in pair_rows:
            row.pop("_vis", None)

    baseline_summary = next((cfg for cfg in summary_configs if cfg["name"] == "current_default"), None)
    if baseline_summary is not None:
        baseline_field_mae = float(baseline_summary["field_mae_exp_mean"])
        baseline_zero_gap = abs(float(baseline_summary["vc_exp_zero_frac"]) - float(baseline_summary["x264_zero_frac"]))
        baseline_rough_gap = abs(float(baseline_summary["vc_exp_roughness"]) - float(baseline_summary["x264_roughness"]))
        for summary in summary_configs:
            zero_gap = abs(float(summary["vc_exp_zero_frac"]) - float(summary["x264_zero_frac"]))
            rough_gap = abs(float(summary["vc_exp_roughness"]) - float(summary["x264_roughness"]))
            summary["acceptance"] = {
                "field_rho_nonnegative": float(summary["field_rho_exp_mean"]) >= 0.0,
                "field_mae_improved_vs_default": float(summary["field_mae_exp_mean"]) < baseline_field_mae,
                "zero_gap_improved_vs_default": zero_gap < baseline_zero_gap,
                "roughness_direction_nonnegative": (
                    summary["rho_rough_exp_vs_x264"] is not None and float(summary["rho_rough_exp_vs_x264"]) >= 0.0
                ),
                "roughness_gap_improved_vs_default": rough_gap < baseline_rough_gap,
            }
            summary["diagnostics"] = {
                "zero_gap": zero_gap,
                "roughness_gap": rough_gap,
                "baseline_field_mae": baseline_field_mae,
                "baseline_zero_gap": baseline_zero_gap,
                "baseline_roughness_gap": baseline_rough_gap,
            }

    summary_obj = {
        "settings": {
            "source_list": str(args.source_list),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "quality_mode": args.quality_mode,
            "quality_value": int(args.quality_value),
            "preset": args.preset,
            "block_size": int(args.block_size),
            "workers": int(args.workers),
            "max_pairs": int(args.max_pairs),
        },
        "configs": summary_configs,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary_obj, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(config_rows[0].keys()))
        writer.writeheader()
        writer.writerows(config_rows)
    print(json.dumps(summary_obj, indent=2))


if __name__ == "__main__":
    main()
