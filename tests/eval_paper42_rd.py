from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dpp.models.preprocessor import DPPPreprocessor
from dpp.utils.metrics import bd_metric, bd_rate


def analyze_yuv_range(
    input_path: Path,
    width: int,
    height: int,
    num_frames: int,
) -> dict[str, object]:
    y_size = width * height
    uv_size = y_size // 2
    hist = np.zeros(256, dtype=np.int64)
    frames_seen = 0
    with input_path.open("rb") as f:
        for _ in range(num_frames):
            y_raw = f.read(y_size)
            uv_raw = f.read(uv_size)
            if len(y_raw) != y_size or len(uv_raw) != uv_size:
                break
            hist += np.bincount(np.frombuffer(y_raw, dtype=np.uint8), minlength=256)
            frames_seen += 1
    total = int(hist.sum())
    if total == 0:
        raise RuntimeError(f"failed to read any Y samples from {input_path}")
    nz = np.flatnonzero(hist)
    below16 = int(hist[:16].sum())
    in_limited = int(hist[16:236].sum())
    above235 = int(hist[236:].sum())
    looks_limited = below16 == 0 and above235 == 0
    return {
        "path": str(input_path),
        "frames_analyzed": int(frames_seen),
        "y_samples": total,
        "y_min": int(nz[0]),
        "y_max": int(nz[-1]),
        "below_16_count": below16,
        "below_16_percent": below16 / total * 100.0,
        "in_16_235_count": in_limited,
        "in_16_235_percent": in_limited / total * 100.0,
        "above_235_count": above235,
        "above_235_percent": above235 / total * 100.0,
        "looks_limited_range": bool(looks_limited),
    }


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=None if cwd is None else str(cwd),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr.strip()}"
        )


def _fmt_hms(total_seconds: float) -> str:
    seconds = max(0, int(total_seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _build_logger(log_path: Path | None, quiet: bool) -> tuple[Callable[[str], None], Path | None]:
    resolved_log_path = log_path
    if resolved_log_path is not None:
        resolved_log_path.parent.mkdir(parents=True, exist_ok=True)
        with resolved_log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n=== eval start {datetime.now().isoformat(timespec='seconds')} ===\n")

    def _log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        if not quiet:
            print(line, flush=True)
        if resolved_log_path is not None:
            with resolved_log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    return _log, resolved_log_path


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _resolve_executable(candidate: str) -> str | None:
    if "/" in candidate:
        p = Path(candidate).expanduser()
        return str(p) if _is_executable_file(p) else None
    found = shutil.which(candidate)
    return found


def _has_libvmaf_filter(ffmpeg_bin: str) -> bool:
    try:
        result = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return False
    blob = f"{result.stdout}\n{result.stderr}".lower()
    return "libvmaf" in blob


def _resolve_ffmpeg_ffprobe(
    ffmpeg_bin_arg: str | None,
    ffprobe_bin_arg: str | None,
) -> tuple[str, str]:
    checked: list[str] = []
    candidates: list[str] = []

    if ffmpeg_bin_arg:
        candidates.append(ffmpeg_bin_arg)
    if os.environ.get("FFMPEG_BIN"):
        candidates.append(os.environ["FFMPEG_BIN"])
    candidates.extend(
        [
            "/workspace/tools/ffmpeg/ffmpeg-n8.0-latest-linux64-gpl-8.0/bin/ffmpeg",
            shutil.which("ffmpeg") or "ffmpeg",
        ]
    )

    resolved: str | None = None
    for cand in candidates:
        exe = _resolve_executable(cand)
        if exe is None:
            checked.append(f"{cand} (not found)")
            continue
        checked.append(exe)
        if _has_libvmaf_filter(exe):
            resolved = exe
            break
        if ffmpeg_bin_arg:
            raise RuntimeError(
                "指定的 --ffmpeg-bin 不支援 libvmaf 濾鏡，無法計算 VMAF/SSIM。\n"
                f"ffmpeg: {exe}\n"
                "請改用支援 libvmaf 的 ffmpeg。"
            )

    if resolved is None:
        raise RuntimeError(
            "找不到支援 libvmaf 的 ffmpeg，無法執行 paper-style VMAF 評測。\n"
            "已檢查候選:\n"
            + "\n".join(f"- {item}" for item in checked)
            + "\n請用 --ffmpeg-bin 指定支援 libvmaf 的 ffmpeg。"
        )

    if ffprobe_bin_arg:
        ffprobe_resolved = _resolve_executable(ffprobe_bin_arg)
        if ffprobe_resolved is None:
            raise RuntimeError(f"指定的 --ffprobe-bin 不存在或不可執行: {ffprobe_bin_arg}")
        return resolved, ffprobe_resolved

    sibling_ffprobe = str(Path(resolved).with_name("ffprobe"))
    sibling_resolved = _resolve_executable(sibling_ffprobe)
    if sibling_resolved is not None:
        return resolved, sibling_resolved

    fallback_ffprobe = _resolve_executable(shutil.which("ffprobe") or "ffprobe")
    if fallback_ffprobe is None:
        raise RuntimeError("找不到可執行的 ffprobe，請用 --ffprobe-bin 指定。")
    return resolved, fallback_ffprobe


def _require_valid_video(video_path: Path, ffprobe_bin: str) -> None:
    _run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,nb_frames,width,height",
            "-of",
            "default=noprint_wrappers=1",
            str(video_path),
        ]
    )


def _encode_yuv420_with_x264(
    *,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    input_path: Path,
    output_path: Path,
    crf: int | None,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    preset: str,
    tune: str,
    threads: int,
    out_width: int,
    out_height: int,
    rc_mode: str = "crf",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    if tmp_output.exists():
        tmp_output.unlink()
    if rc_mode not in {"crf", "qp"}:
        raise ValueError(f"unsupported rc_mode: {rc_mode}")

    quality_flag = "-crf" if rc_mode == "crf" else "-qp"
    if crf is None:
        raise ValueError("quality value must be provided")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        str(input_path),
        "-vf",
        f"scale={out_width}:{out_height}:flags=lanczos",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-threads",
        str(threads),
        "-preset",
        preset,
        quality_flag,
        str(crf),
        "-refs",
        "5",
        "-g",
        "150",
        "-keyint_min",
        "150",
        "-sc_threshold",
        "0",
        "-tune",
        tune,
        "-x264opts",
        "ssim=1",
        "-frames:v",
        str(num_frames),
        "-f",
        "mp4",
        str(tmp_output),
    ]
    _run(cmd)
    _require_valid_video(tmp_output, ffprobe_bin)
    if output_path.exists():
        output_path.unlink()
    tmp_output.replace(output_path)


def _safe_bd_rate(
    anchor_rate: list[float],
    anchor_metric: list[float],
    test_rate: list[float],
    test_metric: list[float],
) -> tuple[float | None, str | None]:
    try:
        value = bd_rate(
            np.array(anchor_rate),
            np.array(anchor_metric),
            np.array(test_rate),
            np.array(test_metric),
        )
        return value, None
    except ValueError as exc:
        return None, str(exc)


def _safe_bd_metric(
    anchor_rate: list[float],
    anchor_metric: list[float],
    test_rate: list[float],
    test_metric: list[float],
) -> tuple[float | None, str | None]:
    try:
        value = bd_metric(
            np.array(anchor_rate),
            np.array(anchor_metric),
            np.array(test_rate),
            np.array(test_metric),
        )
        return value, None
    except ValueError as exc:
        return None, str(exc)


def load_preprocessor(
    checkpoint: Path,
    device: torch.device,
    residual_strength_override: float | None = None,
) -> DPPPreprocessor | None:
    state = torch.load(checkpoint, map_location="cpu")
    if state.get("bypass_preprocessor", False) or "preprocessor" not in state:
        return None
    residual_strength = (
        residual_strength_override
        if residual_strength_override is not None
        else float(state.get("residual_strength", 1.0))
    )
    model = DPPPreprocessor(
        residual_mode=state.get("residual_mode", True),
        residual_strength=residual_strength,
    )
    model.load_state_dict(state["preprocessor"], strict=True)
    model.eval()
    return model.to(device)


def resolve_num_frames(input_path: Path, width: int, height: int, requested: int) -> int:
    frame_bytes = width * height * 3 // 2
    total_frames = input_path.stat().st_size // frame_bytes
    if requested <= 0:
        return int(total_frames)
    if requested > total_frames:
        raise ValueError(
            f"requested num_frames={requested} exceeds available frames={total_frames} for {input_path}"
        )
    return requested


def create_dpp_yuv(
    input_path: Path,
    output_path: Path,
    width: int,
    height: int,
    num_frames: int,
    preprocessor: DPPPreprocessor | None,
    device: torch.device,
    yuv_limited_range: bool = False,
) -> Path:
    if preprocessor is None:
        if output_path != input_path:
            shutil.copyfile(input_path, output_path)
        return output_path

    y_size = width * height
    uv_size = y_size // 2
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("rb") as fin, output_path.open("wb") as fout:
        for frame_idx in range(num_frames):
            y_raw = fin.read(y_size)
            uv_raw = fin.read(uv_size)
            if len(y_raw) != y_size or len(uv_raw) != uv_size:
                raise RuntimeError(f"short read at frame {frame_idx}")
            y = (
                torch.from_numpy(np.frombuffer(y_raw, dtype=np.uint8).copy())
                .view(1, 1, height, width)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            if yuv_limited_range:
                # YUV studio range: map [16, 235] to [0, 1] before feeding DPP.
                y = ((y * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0)
            with torch.no_grad():
                y_dpp = preprocessor(y).clamp(0.0, 1.0)
            if yuv_limited_range:
                # Map back to studio range before writing Y plane.
                y_dpp = ((y_dpp * 219.0 + 16.0) / 255.0).clamp(16.0 / 255.0, 235.0 / 255.0)
            y_u8 = (
                (y_dpp.squeeze(0).squeeze(0).cpu().numpy() * 255.0)
                .round()
                .astype(np.uint8)
            )
            fout.write(y_u8.tobytes())
            fout.write(uv_raw)
    return output_path


def _even(value: float) -> int:
    iv = int(round(value))
    if iv % 2 != 0:
        iv += 1
    return max(2, iv)


def build_resolutions(width: int, height: int, heights: list[int]) -> list[tuple[int, int]]:
    ratio = float(width) / float(height)
    out: list[tuple[int, int]] = []
    for h in heights:
        if h > height:
            continue
        w = _even(h * ratio)
        out.append((w, int(h)))
    dedup: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for item in out:
        if item not in seen:
            dedup.append(item)
            seen.add(item)
    return dedup


def libvmaf_metrics(
    *,
    ffmpeg_bin: str,
    distorted_video: Path,
    reference_yuv: Path,
    ref_width: int,
    ref_height: int,
    fps: int,
    num_frames: int,
    work_dir: Path,
    log_name: str,
    model: str,
) -> tuple[float, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / log_name
    if log_path.exists():
        log_path.unlink()
    filter_graph = (
        f"[0:v]fps={fps},scale={ref_width}:{ref_height}:flags=bicubic[dist];"
        f"[1:v]fps={fps}[ref];"
        f"[dist][ref]libvmaf=log_fmt=json:log_path={log_name}:feature=name=float_ssim:model={model}"
    )
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-y",
        "-i",
        str(distorted_video.resolve()),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{ref_width}x{ref_height}",
        "-framerate",
        str(fps),
        "-i",
        str(reference_yuv.resolve()),
        "-frames:v",
        str(num_frames),
        "-filter_complex",
        filter_graph,
        "-an",
        "-f",
        "null",
        "-",
    ]
    _run(cmd, cwd=work_dir)
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    pooled = payload.get("pooled_metrics", {})
    vmaf = float(pooled["vmaf"]["mean"])
    ssim = float(pooled["float_ssim"]["mean"])
    return vmaf, ssim


def absdiff_y_metrics(
    *,
    ffmpeg_bin: str,
    anchor_video: Path,
    dpp_video: Path,
    num_frames: int,
    work_dir: Path,
) -> tuple[float, float]:
    """
    Compute per-frame absolute luma difference between anchor and DPP encoded videos.
    Returns:
      - mean of frame-wise YAVG (0..255)
      - max of frame-wise YMAX (0..255)
    """
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-y",
        "-i",
        str(anchor_video.resolve()),
        "-i",
        str(dpp_video.resolve()),
        "-frames:v",
        str(num_frames),
        "-filter_complex",
        "[0:v][1:v]blend=all_mode=difference,extractplanes=y,signalstats,metadata=print",
        "-an",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(work_dir),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr.strip()}"
        )
    payload = f"{result.stdout}\n{result.stderr}"
    yavg_vals = [float(v) for v in re.findall(r"lavfi\.signalstats\.YAVG=([0-9]+(?:\.[0-9]+)?)", payload)]
    ymax_vals = [float(v) for v in re.findall(r"lavfi\.signalstats\.YMAX=([0-9]+(?:\.[0-9]+)?)", payload)]
    if not yavg_vals or not ymax_vals:
        raise RuntimeError("failed to parse absdiff signalstats from ffmpeg output")
    return float(sum(yavg_vals) / len(yavg_vals)), float(max(ymax_vals))


@dataclass(slots=True)
class RDPoint:
    resolution: str
    crf: int
    rate_bpf: float
    vmaf: float
    ssim: float


@dataclass(slots=True)
class EvalTask:
    resolution: str
    out_w: int
    out_h: int
    crf: int


def _pareto_monotonic(points: list[RDPoint], metric_key: str) -> list[RDPoint]:
    sorted_points = sorted(points, key=lambda p: p.rate_bpf)
    best_metric = -float("inf")
    out: list[RDPoint] = []
    for point in sorted_points:
        metric = getattr(point, metric_key)
        if metric > best_metric:
            out.append(point)
            best_metric = metric
    return out


def _upper_hull(points: list[RDPoint], metric_key: str) -> list[RDPoint]:
    if len(points) <= 2:
        return points
    hull: list[RDPoint] = []
    for point in points:
        while len(hull) >= 2:
            p1, p2 = hull[-2], hull[-1]
            x1, y1 = math.log(p1.rate_bpf), getattr(p1, metric_key)
            x2, y2 = math.log(p2.rate_bpf), getattr(p2, metric_key)
            x3, y3 = math.log(point.rate_bpf), getattr(point, metric_key)
            if abs(x2 - x1) < 1e-12 or abs(x3 - x2) < 1e-12:
                hull.pop()
                continue
            slope_12 = (y2 - y1) / (x2 - x1)
            slope_23 = (y3 - y2) / (x3 - x2)
            if slope_23 >= slope_12 - 1e-12:
                hull.pop()
            else:
                break
        hull.append(point)
    return hull


def select_convex_hull_points(
    points: list[RDPoint],
    metric_key: str,
    metric_min: float,
    metric_max: float,
) -> list[RDPoint]:
    filtered = [point for point in points if metric_min <= getattr(point, metric_key) <= metric_max]
    if not filtered:
        return []
    monotonic = _pareto_monotonic(filtered, metric_key=metric_key)
    return _upper_hull(monotonic, metric_key=metric_key)


def _evaluate_one_task(
    *,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    work_dir: Path,
    input_yuv: Path,
    dpp_input_yuv: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    preset: str,
    tune: str,
    encoder_threads: int,
    keep_intermediates: bool,
    vmaf_model: str,
    task: EvalTask,
) -> dict[str, object]:
    anchor_video = work_dir / f"anchor_{task.resolution}_crf{task.crf}.mp4"
    dpp_video = work_dir / f"dpp_{task.resolution}_crf{task.crf}.mp4"
    _encode_yuv420_with_x264(
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        input_path=input_yuv,
        output_path=anchor_video,
        crf=task.crf,
        width=width,
        height=height,
        fps=fps,
        num_frames=num_frames,
        preset=preset,
        tune=tune,
        threads=encoder_threads,
        out_width=task.out_w,
        out_height=task.out_h,
    )
    _encode_yuv420_with_x264(
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        input_path=dpp_input_yuv,
        output_path=dpp_video,
        crf=task.crf,
        width=width,
        height=height,
        fps=fps,
        num_frames=num_frames,
        preset=preset,
        tune=tune,
        threads=encoder_threads,
        out_width=task.out_w,
        out_height=task.out_h,
    )
    anchor_vmaf, anchor_ssim = libvmaf_metrics(
        ffmpeg_bin=ffmpeg_bin,
        distorted_video=anchor_video,
        reference_yuv=input_yuv,
        ref_width=width,
        ref_height=height,
        fps=fps,
        num_frames=num_frames,
        work_dir=work_dir,
        log_name=f"libvmaf_anchor_{task.resolution}_crf{task.crf}.json",
        model=vmaf_model,
    )
    dpp_vmaf, dpp_ssim = libvmaf_metrics(
        ffmpeg_bin=ffmpeg_bin,
        distorted_video=dpp_video,
        reference_yuv=input_yuv,
        ref_width=width,
        ref_height=height,
        fps=fps,
        num_frames=num_frames,
        work_dir=work_dir,
        log_name=f"libvmaf_dpp_{task.resolution}_crf{task.crf}.json",
        model=vmaf_model,
    )
    absdiff_y_mean, absdiff_y_max = absdiff_y_metrics(
        ffmpeg_bin=ffmpeg_bin,
        anchor_video=anchor_video,
        dpp_video=dpp_video,
        num_frames=num_frames,
        work_dir=work_dir,
    )

    anchor_rate = anchor_video.stat().st_size * 8.0 / num_frames
    dpp_rate = dpp_video.stat().st_size * 8.0 / num_frames

    if not keep_intermediates:
        anchor_video.unlink(missing_ok=True)
        dpp_video.unlink(missing_ok=True)

    return {
        "resolution": task.resolution,
        "crf": task.crf,
        "anchor_rate_bpf": anchor_rate,
        "dpp_rate_bpf": dpp_rate,
        "rate_delta_percent": (dpp_rate / anchor_rate - 1.0) * 100.0,
        "anchor_vmaf": anchor_vmaf,
        "dpp_vmaf": dpp_vmaf,
        "vmaf_delta": dpp_vmaf - anchor_vmaf,
        "anchor_ssim": anchor_ssim,
        "dpp_ssim": dpp_ssim,
        "ssim_delta": dpp_ssim - anchor_ssim,
        "absdiff_y_mean": absdiff_y_mean,
        "absdiff_y_mean_norm": absdiff_y_mean / 255.0,
        "absdiff_y_mean_limited_norm": absdiff_y_mean / 219.0,
        "absdiff_y_max": absdiff_y_max,
    }


def _write_per_qp_csv(rows: list[dict[str, object]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "resolution",
        "crf",
        "anchor_rate_bpf",
        "dpp_rate_bpf",
        "rate_delta_percent",
        "anchor_ssim",
        "dpp_ssim",
        "ssim_delta",
        "anchor_vmaf",
        "dpp_vmaf",
        "vmaf_delta",
        "absdiff_y_mean",
        "absdiff_y_mean_norm",
        "absdiff_y_mean_limited_norm",
        "absdiff_y_max",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Paper 4.2 style DPP+x264 eval in tests/: "
            "compute SSIM/VMAF BD-rate and per-QP bitrate/distortion metrics."
        )
    )
    parser.add_argument("--input-yuv", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/eval_paper42_tests"))
    parser.add_argument("--out-prefix", type=str, default="paper42_eval")
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 22, 26, 30, 34, 38, 42])
    parser.add_argument("--heights", type=int, nargs="+", default=[1080, 720, 540, 432, 360, 288, 216, 144])
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--tune", type=str, default="ssim")
    parser.add_argument("--encoder-threads", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--ffmpeg-bin", type=str, default=None)
    parser.add_argument("--ffprobe-bin", type=str, default=None)
    parser.add_argument("--vmaf-model", type=str, default="version=vmaf_v0.6.1")
    parser.add_argument("--ssim-min", type=float, default=0.88)
    parser.add_argument("--ssim-max", type=float, default=0.99)
    parser.add_argument("--vmaf-min", type=float, default=40.0)
    parser.add_argument("--vmaf-max", type=float, default=96.0)
    parser.add_argument("--residual-strength", type=float, default=None)
    parser.add_argument(
        "--yuv-limited-range",
        action="store_true",
        help="Interpret Y plane as studio-range [16,235] for DPP in/out mapping.",
    )
    parser.add_argument("--progress-interval", type=int, default=1)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--keep-intermediates", action="store_true")
    args = parser.parse_args()

    log, resolved_log_path = _build_logger(args.log_path, args.quiet)
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_ffprobe(args.ffmpeg_bin, args.ffprobe_bin)
    log(f"ffmpeg={ffmpeg_bin}")
    log(f"ffprobe={ffprobe_bin}")
    if resolved_log_path is not None:
        log(f"log_path={resolved_log_path}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")
    log("loading checkpoint and building preprocessor")
    preprocessor = load_preprocessor(args.checkpoint, device, args.residual_strength)
    num_frames = resolve_num_frames(args.input_yuv, args.width, args.height, args.num_frames)
    input_y_range = analyze_yuv_range(args.input_yuv, args.width, args.height, num_frames)
    log(
        "input_y_range "
        f"frames={input_y_range['frames_analyzed']} "
        f"min={input_y_range['y_min']} max={input_y_range['y_max']} "
        f"below16={input_y_range['below_16_percent']:.6f}% "
        f"in16_235={input_y_range['in_16_235_percent']:.6f}% "
        f"above235={input_y_range['above_235_percent']:.6f}% "
        f"looks_limited={input_y_range['looks_limited_range']}"
    )
    if bool(args.yuv_limited_range) != bool(input_y_range["looks_limited_range"]):
        log(
            "WARNING yuv_limited_range flag disagrees with detected Y range: "
            f"flag={bool(args.yuv_limited_range)} detected={input_y_range['looks_limited_range']}"
        )
    dpp_input_yuv = args.work_dir / f"{args.input_yuv.stem}_dpp.yuv"
    log(f"creating DPP YUV: {dpp_input_yuv} (frames={num_frames})")
    create_dpp_yuv(
        input_path=args.input_yuv,
        output_path=dpp_input_yuv,
        width=args.width,
        height=args.height,
        num_frames=num_frames,
        preprocessor=preprocessor,
        device=device,
        yuv_limited_range=args.yuv_limited_range,
    )
    dpp_y_range = analyze_yuv_range(dpp_input_yuv, args.width, args.height, num_frames)
    log(
        "dpp_y_range "
        f"frames={dpp_y_range['frames_analyzed']} "
        f"min={dpp_y_range['y_min']} max={dpp_y_range['y_max']} "
        f"below16={dpp_y_range['below_16_percent']:.6f}% "
        f"in16_235={dpp_y_range['in_16_235_percent']:.6f}% "
        f"above235={dpp_y_range['above_235_percent']:.6f}% "
        f"looks_limited={dpp_y_range['looks_limited_range']}"
    )

    resolutions = build_resolutions(args.width, args.height, args.heights)
    tasks: list[EvalTask] = []
    for out_w, out_h in resolutions:
        resolution = f"{out_w}x{out_h}"
        for crf in args.crfs:
            tasks.append(EvalTask(resolution=resolution, out_w=out_w, out_h=out_h, crf=crf))
    total_tasks = len(tasks)
    if total_tasks == 0:
        raise RuntimeError("no evaluation tasks generated; check --heights and --crfs")
    log(
        "prepared tasks: "
        f"{total_tasks} ({len(resolutions)} resolutions x {len(args.crfs)} CRFs), "
        f"jobs={max(1, int(args.jobs))}, encoder_threads={args.encoder_threads}"
    )

    progress_interval = max(1, int(args.progress_interval))
    eval_start = time.perf_counter()

    def _log_progress(done: int, task: EvalTask, row: dict[str, object]) -> None:
        if done % progress_interval != 0 and done != total_tasks:
            return
        elapsed = time.perf_counter() - eval_start
        avg = elapsed / max(1, done)
        eta = avg * (total_tasks - done)
        log(
            f"progress {done}/{total_tasks} ({done / total_tasks * 100.0:.1f}%) "
            f"elapsed={_fmt_hms(elapsed)} eta={_fmt_hms(eta)} "
            f"done={task.resolution} crf={task.crf} "
            f"rate_delta={float(row['rate_delta_percent']):+.3f}% "
            f"ssim_delta={float(row['ssim_delta']):+.6f} "
            f"vmaf_delta={float(row['vmaf_delta']):+.4f} "
            f"absdiff_y_mean={float(row['absdiff_y_mean']):.4f}"
        )

    rows: list[dict[str, object]] = []
    jobs = max(1, int(args.jobs))
    if jobs == 1:
        done = 0
        for task in tasks:
            try:
                row = _evaluate_one_task(
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    work_dir=args.work_dir,
                    input_yuv=args.input_yuv,
                    dpp_input_yuv=dpp_input_yuv,
                    width=args.width,
                    height=args.height,
                    fps=args.fps,
                    num_frames=num_frames,
                    preset=args.preset,
                    tune=args.tune,
                    encoder_threads=args.encoder_threads,
                    keep_intermediates=args.keep_intermediates,
                    vmaf_model=args.vmaf_model,
                    task=task,
                )
            except Exception as exc:
                log(f"FAILED task={task.resolution} crf={task.crf}: {exc}")
                raise
            rows.append(row)
            done += 1
            _log_progress(done, task, row)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            future_to_task = {
                ex.submit(
                    _evaluate_one_task,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    work_dir=args.work_dir,
                    input_yuv=args.input_yuv,
                    dpp_input_yuv=dpp_input_yuv,
                    width=args.width,
                    height=args.height,
                    fps=args.fps,
                    num_frames=num_frames,
                    preset=args.preset,
                    tune=args.tune,
                    encoder_threads=args.encoder_threads,
                    keep_intermediates=args.keep_intermediates,
                    vmaf_model=args.vmaf_model,
                    task=task,
                ): task
                for task in tasks
            }
            done = 0
            for fut in as_completed(future_to_task):
                task = future_to_task[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    log(f"FAILED task={task.resolution} crf={task.crf}: {exc}")
                    raise
                rows.append(row)
                done += 1
                _log_progress(done, task, row)

    total_eval_elapsed = time.perf_counter() - eval_start
    log(f"all tasks finished in { _fmt_hms(total_eval_elapsed) }")

    rows.sort(key=lambda r: (str(r["resolution"]), int(r["crf"])))

    anchor_points = [
        RDPoint(
            resolution=str(row["resolution"]),
            crf=int(row["crf"]),
            rate_bpf=float(row["anchor_rate_bpf"]),
            vmaf=float(row["anchor_vmaf"]),
            ssim=float(row["anchor_ssim"]),
        )
        for row in rows
    ]
    dpp_points = [
        RDPoint(
            resolution=str(row["resolution"]),
            crf=int(row["crf"]),
            rate_bpf=float(row["dpp_rate_bpf"]),
            vmaf=float(row["dpp_vmaf"]),
            ssim=float(row["dpp_ssim"]),
        )
        for row in rows
    ]

    anchor_ssim_hull = select_convex_hull_points(
        anchor_points,
        metric_key="ssim",
        metric_min=args.ssim_min,
        metric_max=args.ssim_max,
    )
    dpp_ssim_hull = select_convex_hull_points(
        dpp_points,
        metric_key="ssim",
        metric_min=args.ssim_min,
        metric_max=args.ssim_max,
    )
    anchor_vmaf_hull = select_convex_hull_points(
        anchor_points,
        metric_key="vmaf",
        metric_min=args.vmaf_min,
        metric_max=args.vmaf_max,
    )
    dpp_vmaf_hull = select_convex_hull_points(
        dpp_points,
        metric_key="vmaf",
        metric_min=args.vmaf_min,
        metric_max=args.vmaf_max,
    )

    bd_rate_ssim, bd_rate_ssim_error = _safe_bd_rate(
        [p.rate_bpf for p in anchor_ssim_hull],
        [p.ssim for p in anchor_ssim_hull],
        [p.rate_bpf for p in dpp_ssim_hull],
        [p.ssim for p in dpp_ssim_hull],
    )
    bd_ssim, bd_ssim_error = _safe_bd_metric(
        [p.rate_bpf for p in anchor_ssim_hull],
        [p.ssim for p in anchor_ssim_hull],
        [p.rate_bpf for p in dpp_ssim_hull],
        [p.ssim for p in dpp_ssim_hull],
    )
    bd_rate_vmaf, bd_rate_vmaf_error = _safe_bd_rate(
        [p.rate_bpf for p in anchor_vmaf_hull],
        [p.vmaf for p in anchor_vmaf_hull],
        [p.rate_bpf for p in dpp_vmaf_hull],
        [p.vmaf for p in dpp_vmaf_hull],
    )
    bd_vmaf, bd_vmaf_error = _safe_bd_metric(
        [p.rate_bpf for p in anchor_vmaf_hull],
        [p.vmaf for p in anchor_vmaf_hull],
        [p.rate_bpf for p in dpp_vmaf_hull],
        [p.vmaf for p in dpp_vmaf_hull],
    )

    out_summary = args.work_dir / f"{args.out_prefix}.bdrate.json"
    out_rows_json = args.work_dir / f"{args.out_prefix}.per_qp.json"
    out_rows_csv = args.work_dir / f"{args.out_prefix}.per_qp.csv"

    summary = {
        "input_yuv": str(args.input_yuv),
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "num_frames": num_frames,
        "checkpoint": str(args.checkpoint),
        "input_y_range_analysis": input_y_range,
        "dpp_y_range_analysis": dpp_y_range,
        "outputs": {
            "bdrate_json": str(out_summary),
            "per_qp_json": str(out_rows_json),
            "per_qp_csv": str(out_rows_csv),
        },
        "paper42_settings": {
            "crfs": args.crfs,
            "heights": args.heights,
            "preset": args.preset,
            "tune": args.tune,
            "encoder_threads": args.encoder_threads,
            "jobs": jobs,
            "ffmpeg_bin": ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "yuv_limited_range": bool(args.yuv_limited_range),
            "ssim_range": [args.ssim_min, args.ssim_max],
            "vmaf_range": [args.vmaf_min, args.vmaf_max],
            "convex_hull": True,
            "vmaf_model": args.vmaf_model,
        },
        "bd_rate_ssim_dpp_vs_anchor": bd_rate_ssim,
        "bd_rate_ssim_error": bd_rate_ssim_error,
        "bd_ssim_dpp_minus_anchor": bd_ssim,
        "bd_ssim_error": bd_ssim_error,
        "bd_rate_vmaf_dpp_vs_anchor": bd_rate_vmaf,
        "bd_rate_vmaf_error": bd_rate_vmaf_error,
        "bd_vmaf_dpp_minus_anchor": bd_vmaf,
        "bd_vmaf_error": bd_vmaf_error,
        "anchor_hull_ssim": [asdict(p) for p in anchor_ssim_hull],
        "dpp_hull_ssim": [asdict(p) for p in dpp_ssim_hull],
        "anchor_hull_vmaf": [asdict(p) for p in anchor_vmaf_hull],
        "dpp_hull_vmaf": [asdict(p) for p in dpp_vmaf_hull],
    }

    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_rows_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _write_per_qp_csv(rows, out_rows_csv)
    log(
        "wrote outputs: "
        f"bdrate={out_summary} per_qp_json={out_rows_json} per_qp_csv={out_rows_csv}"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
