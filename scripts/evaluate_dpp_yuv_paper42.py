from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from dpp.models.preprocessor import DPPPreprocessor
from dpp.utils.ffmpeg import FFMPEG, encode_yuv420_with_x264
from dpp.utils.metrics import bd_metric, bd_rate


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
                y = ((y * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0)
            with torch.no_grad():
                y_dpp = preprocessor(y).clamp(0.0, 1.0)
            if yuv_limited_range:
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
    distorted_video: Path,
    reference_yuv: Path,
    ref_width: int,
    ref_height: int,
    fps: int,
    num_frames: int,
    work_dir: Path,
    log_name: str,
    model: str = "version=vmaf_v0.6.1",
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
        FFMPEG,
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


@dataclass(slots=True)
class RDPoint:
    resolution: str
    crf: int
    rate_bpf: float
    vmaf: float
    ssim: float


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
    for p in points:
        while len(hull) >= 2:
            p1, p2 = hull[-2], hull[-1]
            x1, y1 = math.log(p1.rate_bpf), getattr(p1, metric_key)
            x2, y2 = math.log(p2.rate_bpf), getattr(p2, metric_key)
            x3, y3 = math.log(p.rate_bpf), getattr(p, metric_key)
            if abs(x2 - x1) < 1e-12 or abs(x3 - x2) < 1e-12:
                hull.pop()
                continue
            slope_12 = (y2 - y1) / (x2 - x1)
            slope_23 = (y3 - y2) / (x3 - x2)
            # Keep a concave, monotonically increasing RD frontier.
            if slope_23 >= slope_12 - 1e-12:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def select_convex_hull_points(
    points: list[RDPoint],
    metric_key: str,
    metric_min: float,
    metric_max: float,
) -> list[RDPoint]:
    filtered = [p for p in points if metric_min <= getattr(p, metric_key) <= metric_max]
    if not filtered:
        return []
    monotonic = _pareto_monotonic(filtered, metric_key=metric_key)
    return _upper_hull(monotonic, metric_key=metric_key)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Paper-aligned (Sec 4.2 style) DPP+x264 evaluation: multi-resolution sweep, "
            "convex-hull RD selection, and libvmaf-based SSIM/VMAF."
        )
    )
    parser.add_argument("--input-yuv", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/dpp_yuv_eval_paper42"))
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 22, 26, 30, 34, 38, 42])
    parser.add_argument("--heights", type=int, nargs="+", default=[1080, 720, 540, 432, 360, 288, 216, 144])
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tune", type=str, default="ssim")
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
    parser.add_argument("--keep-intermediates", action="store_true")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = load_preprocessor(args.checkpoint, device, args.residual_strength)
    num_frames = resolve_num_frames(args.input_yuv, args.width, args.height, args.num_frames)
    dpp_input_yuv = args.work_dir / f"{args.input_yuv.stem}_dpp.yuv"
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

    resolutions = build_resolutions(args.width, args.height, args.heights)
    all_points: list[dict[str, object]] = []
    anchor_points: list[RDPoint] = []
    dpp_points: list[RDPoint] = []

    for out_w, out_h in resolutions:
        res_tag = f"{out_w}x{out_h}"
        for crf in args.crfs:
            anchor_video = args.work_dir / f"anchor_{res_tag}_crf{crf}.mp4"
            dpp_video = args.work_dir / f"dpp_{res_tag}_crf{crf}.mp4"
            encode_yuv420_with_x264(
                input_path=args.input_yuv,
                output_path=anchor_video,
                crf=crf,
                width=args.width,
                height=args.height,
                fps=args.fps,
                num_frames=num_frames,
                preset=args.preset,
                tune=args.tune,
                threads=args.threads,
                out_width=out_w,
                out_height=out_h,
            )
            encode_yuv420_with_x264(
                input_path=dpp_input_yuv,
                output_path=dpp_video,
                crf=crf,
                width=args.width,
                height=args.height,
                fps=args.fps,
                num_frames=num_frames,
                preset=args.preset,
                tune=args.tune,
                threads=args.threads,
                out_width=out_w,
                out_height=out_h,
            )

            anchor_vmaf, anchor_ssim = libvmaf_metrics(
                distorted_video=anchor_video,
                reference_yuv=args.input_yuv,
                ref_width=args.width,
                ref_height=args.height,
                fps=args.fps,
                num_frames=num_frames,
                work_dir=args.work_dir,
                log_name=f"libvmaf_anchor_{res_tag}_crf{crf}.json",
            )
            dpp_vmaf, dpp_ssim = libvmaf_metrics(
                distorted_video=dpp_video,
                reference_yuv=args.input_yuv,
                ref_width=args.width,
                ref_height=args.height,
                fps=args.fps,
                num_frames=num_frames,
                work_dir=args.work_dir,
                log_name=f"libvmaf_dpp_{res_tag}_crf{crf}.json",
            )

            anchor_rate = anchor_video.stat().st_size * 8.0 / num_frames
            dpp_rate = dpp_video.stat().st_size * 8.0 / num_frames
            anchor_point = RDPoint(
                resolution=res_tag,
                crf=crf,
                rate_bpf=anchor_rate,
                vmaf=anchor_vmaf,
                ssim=anchor_ssim,
            )
            dpp_point = RDPoint(
                resolution=res_tag,
                crf=crf,
                rate_bpf=dpp_rate,
                vmaf=dpp_vmaf,
                ssim=dpp_ssim,
            )
            anchor_points.append(anchor_point)
            dpp_points.append(dpp_point)
            all_points.append(
                {
                    "resolution": res_tag,
                    "crf": crf,
                    "anchor_rate_bpf": anchor_rate,
                    "anchor_vmaf": anchor_vmaf,
                    "anchor_ssim": anchor_ssim,
                    "dpp_rate_bpf": dpp_rate,
                    "dpp_vmaf": dpp_vmaf,
                    "dpp_ssim": dpp_ssim,
                    "rate_delta_percent": (dpp_rate / anchor_rate - 1.0) * 100.0,
                    "vmaf_delta": dpp_vmaf - anchor_vmaf,
                    "ssim_delta": dpp_ssim - anchor_ssim,
                }
            )

            if not args.keep_intermediates:
                anchor_video.unlink(missing_ok=True)
                dpp_video.unlink(missing_ok=True)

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

    anchor_ssim_rates = [p.rate_bpf for p in anchor_ssim_hull]
    dpp_ssim_rates = [p.rate_bpf for p in dpp_ssim_hull]
    anchor_ssim_scores = [p.ssim for p in anchor_ssim_hull]
    dpp_ssim_scores = [p.ssim for p in dpp_ssim_hull]
    anchor_vmaf_rates = [p.rate_bpf for p in anchor_vmaf_hull]
    dpp_vmaf_rates = [p.rate_bpf for p in dpp_vmaf_hull]
    anchor_vmaf_scores = [p.vmaf for p in anchor_vmaf_hull]
    dpp_vmaf_scores = [p.vmaf for p in dpp_vmaf_hull]

    bd_rate_ssim, bd_rate_ssim_error = _safe_bd_rate(
        anchor_ssim_rates,
        anchor_ssim_scores,
        dpp_ssim_rates,
        dpp_ssim_scores,
    )
    bd_ssim, bd_ssim_error = _safe_bd_metric(
        anchor_ssim_rates,
        anchor_ssim_scores,
        dpp_ssim_rates,
        dpp_ssim_scores,
    )
    bd_rate_vmaf, bd_rate_vmaf_error = _safe_bd_rate(
        anchor_vmaf_rates,
        anchor_vmaf_scores,
        dpp_vmaf_rates,
        dpp_vmaf_scores,
    )
    bd_vmaf, bd_vmaf_error = _safe_bd_metric(
        anchor_vmaf_rates,
        anchor_vmaf_scores,
        dpp_vmaf_rates,
        dpp_vmaf_scores,
    )

    result = {
        "input_yuv": str(args.input_yuv),
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "num_frames": num_frames,
        "checkpoint": str(args.checkpoint),
        "residual_strength": None if preprocessor is None else preprocessor.residual_strength,
        "paper42_settings": {
            "crfs": args.crfs,
            "heights": args.heights,
            "preset": args.preset,
            "tune": args.tune,
            "threads": args.threads,
            "yuv_limited_range": bool(args.yuv_limited_range),
            "ssim_range": [args.ssim_min, args.ssim_max],
            "vmaf_range": [args.vmaf_min, args.vmaf_max],
            "convex_hull": True,
        },
        "all_points": all_points,
        "anchor_hull_ssim": [asdict(p) for p in anchor_ssim_hull],
        "dpp_hull_ssim": [asdict(p) for p in dpp_ssim_hull],
        "anchor_hull_vmaf": [asdict(p) for p in anchor_vmaf_hull],
        "dpp_hull_vmaf": [asdict(p) for p in dpp_vmaf_hull],
        "bd_rate_ssim_dpp_vs_anchor": bd_rate_ssim,
        "bd_rate_ssim_error": bd_rate_ssim_error,
        "bd_ssim_dpp_minus_anchor": bd_ssim,
        "bd_ssim_error": bd_ssim_error,
        "bd_rate_vmaf_dpp_vs_anchor": bd_rate_vmaf,
        "bd_rate_vmaf_error": bd_rate_vmaf_error,
        "bd_vmaf_dpp_minus_anchor": bd_vmaf,
        "bd_vmaf_error": bd_vmaf_error,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
