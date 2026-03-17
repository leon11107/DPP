from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from dpp.losses import ssim as train_ssim
from dpp.losses import vmaf_score
from dpp.models.preprocessor import DPPPreprocessor
from dpp.utils.ffmpeg import FFMPEG, encode_yuv420_with_x264
from dpp.utils.metrics import bd_metric, bd_rate


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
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
            with torch.no_grad():
                y_dpp = preprocessor(y).clamp(0.0, 1.0)
            y_u8 = (
                (y_dpp.squeeze(0).squeeze(0).cpu().numpy() * 255.0)
                .round()
                .astype(np.uint8)
            )
            fout.write(y_u8.tobytes())
            fout.write(uv_raw)
    return output_path


def decode_video_to_yuv(
    input_video: Path,
    output_yuv: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
) -> None:
    output_yuv.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG,
        "-y",
        "-i",
        str(input_video),
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-frames:v",
        str(num_frames),
        "-f",
        "rawvideo",
        str(output_yuv),
    ]
    _run(cmd)


def mean_vmaf_y_only(
    ref_path: Path,
    dist_path: Path,
    width: int,
    height: int,
    num_frames: int,
    device: torch.device,
    batch_size: int = 8,
) -> float:
    y_size = width * height
    uv_size = y_size // 2
    scores: list[torch.Tensor] = []
    ref_batch: list[torch.Tensor] = []
    dist_batch: list[torch.Tensor] = []

    def flush() -> None:
        if not ref_batch:
            return
        ref = torch.cat(ref_batch, dim=0)
        dist = torch.cat(dist_batch, dim=0)
        with torch.no_grad():
            score = vmaf_score(ref, dist).detach()
        scores.append(score)
        ref_batch.clear()
        dist_batch.clear()

    with ref_path.open("rb") as f_ref, dist_path.open("rb") as f_dist:
        for frame_idx in range(num_frames):
            ref_y_raw = f_ref.read(y_size)
            ref_uv_raw = f_ref.read(uv_size)
            dist_y_raw = f_dist.read(y_size)
            dist_uv_raw = f_dist.read(uv_size)
            if (
                len(ref_y_raw) != y_size
                or len(ref_uv_raw) != uv_size
                or len(dist_y_raw) != y_size
                or len(dist_uv_raw) != uv_size
            ):
                raise RuntimeError(f"short read while scoring frame {frame_idx}")
            ref_y = (
                torch.from_numpy(np.frombuffer(ref_y_raw, dtype=np.uint8).copy())
                .view(1, 1, height, width)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            dist_y = (
                torch.from_numpy(np.frombuffer(dist_y_raw, dtype=np.uint8).copy())
                .view(1, 1, height, width)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            ref_batch.append(ref_y)
            dist_batch.append(dist_y)
            if len(ref_batch) >= batch_size:
                flush()
    flush()
    return float(torch.cat(scores, dim=0).mean().item())


def mean_ssim_y_only(
    ref_path: Path,
    dist_path: Path,
    width: int,
    height: int,
    num_frames: int,
    device: torch.device,
    batch_size: int = 8,
) -> float:
    y_size = width * height
    uv_size = y_size // 2
    scores: list[torch.Tensor] = []
    ref_batch: list[torch.Tensor] = []
    dist_batch: list[torch.Tensor] = []

    def flush() -> None:
        if not ref_batch:
            return
        ref = torch.cat(ref_batch, dim=0)
        dist = torch.cat(dist_batch, dim=0)
        with torch.no_grad():
            score = train_ssim(ref, dist).detach()
        scores.append(score)
        ref_batch.clear()
        dist_batch.clear()

    with ref_path.open("rb") as f_ref, dist_path.open("rb") as f_dist:
        for frame_idx in range(num_frames):
            ref_y_raw = f_ref.read(y_size)
            ref_uv_raw = f_ref.read(uv_size)
            dist_y_raw = f_dist.read(y_size)
            dist_uv_raw = f_dist.read(uv_size)
            if (
                len(ref_y_raw) != y_size
                or len(ref_uv_raw) != uv_size
                or len(dist_y_raw) != y_size
                or len(dist_uv_raw) != uv_size
            ):
                raise RuntimeError(f"short read while scoring SSIM at frame {frame_idx}")
            ref_y = (
                torch.from_numpy(np.frombuffer(ref_y_raw, dtype=np.uint8).copy())
                .view(1, 1, height, width)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            dist_y = (
                torch.from_numpy(np.frombuffer(dist_y_raw, dtype=np.uint8).copy())
                .view(1, 1, height, width)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            ref_batch.append(ref_y)
            dist_batch.append(dist_y)
            if len(ref_batch) >= batch_size:
                flush()
    flush()
    return float(torch.cat(scores, dim=0).mean().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-yuv", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--num-frames", type=int, default=500)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/dpp_yuv_eval"))
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 22, 26, 30, 34, 38, 42])
    parser.add_argument("--residual-strength", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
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
    )

    anchor_rates = []
    anchor_vmaf = []
    anchor_ssim = []
    dpp_rates = []
    dpp_vmaf = []
    dpp_ssim = []
    per_qp = []
    for crf in args.crfs:
        anchor_video = args.work_dir / f"anchor_crf{crf}.mp4"
        dpp_video = args.work_dir / f"dpp_crf{crf}.mp4"
        anchor_decoded = args.work_dir / f"anchor_crf{crf}_decoded.yuv"
        dpp_decoded = args.work_dir / f"dpp_crf{crf}_decoded.yuv"

        encode_yuv420_with_x264(
            input_path=args.input_yuv,
            output_path=anchor_video,
            crf=crf,
            width=args.width,
            height=args.height,
            fps=args.fps,
            num_frames=num_frames,
        )
        encode_yuv420_with_x264(
            input_path=dpp_input_yuv,
            output_path=dpp_video,
            crf=crf,
            width=args.width,
            height=args.height,
            fps=args.fps,
            num_frames=num_frames,
        )
        decode_video_to_yuv(
            input_video=anchor_video,
            output_yuv=anchor_decoded,
            width=args.width,
            height=args.height,
            fps=args.fps,
            num_frames=num_frames,
        )
        decode_video_to_yuv(
            input_video=dpp_video,
            output_yuv=dpp_decoded,
            width=args.width,
            height=args.height,
            fps=args.fps,
            num_frames=num_frames,
        )

        anchor_rate = anchor_video.stat().st_size * 8.0 / num_frames
        dpp_rate = dpp_video.stat().st_size * 8.0 / num_frames
        anchor_vmaf_value = mean_vmaf_y_only(
            ref_path=args.input_yuv,
            dist_path=anchor_decoded,
            width=args.width,
            height=args.height,
            num_frames=num_frames,
            device=device,
            batch_size=args.batch_size,
        )
        anchor_ssim_value = mean_ssim_y_only(
            ref_path=args.input_yuv,
            dist_path=anchor_decoded,
            width=args.width,
            height=args.height,
            num_frames=num_frames,
            device=device,
            batch_size=args.batch_size,
        )
        dpp_vmaf_value = mean_vmaf_y_only(
            ref_path=args.input_yuv,
            dist_path=dpp_decoded,
            width=args.width,
            height=args.height,
            num_frames=num_frames,
            device=device,
            batch_size=args.batch_size,
        )
        dpp_ssim_value = mean_ssim_y_only(
            ref_path=args.input_yuv,
            dist_path=dpp_decoded,
            width=args.width,
            height=args.height,
            num_frames=num_frames,
            device=device,
            batch_size=args.batch_size,
        )
        anchor_rates.append(anchor_rate)
        dpp_rates.append(dpp_rate)
        anchor_vmaf.append(anchor_vmaf_value)
        dpp_vmaf.append(dpp_vmaf_value)
        anchor_ssim.append(anchor_ssim_value)
        dpp_ssim.append(dpp_ssim_value)
        per_qp.append(
            {
                "qp": crf,
                "anchor_rate_bpf": anchor_rate,
                "anchor_vmaf": anchor_vmaf_value,
                "anchor_ssim": anchor_ssim_value,
                "dpp_rate_bpf": dpp_rate,
                "dpp_vmaf": dpp_vmaf_value,
                "dpp_ssim": dpp_ssim_value,
                "rate_delta_percent": (dpp_rate / anchor_rate - 1.0) * 100.0,
                "vmaf_delta": dpp_vmaf_value - anchor_vmaf_value,
                "ssim_delta": dpp_ssim_value - anchor_ssim_value,
            }
        )

        if not args.keep_intermediates:
            anchor_decoded.unlink(missing_ok=True)
            dpp_decoded.unlink(missing_ok=True)

    bd_rate_vmaf, bd_rate_vmaf_error = _safe_bd_rate(anchor_rates, anchor_vmaf, dpp_rates, dpp_vmaf)
    bd_vmaf, bd_vmaf_error = _safe_bd_metric(anchor_rates, anchor_vmaf, dpp_rates, dpp_vmaf)
    bd_rate_ssim, bd_rate_ssim_error = _safe_bd_rate(anchor_rates, anchor_ssim, dpp_rates, dpp_ssim)
    bd_ssim, bd_ssim_error = _safe_bd_metric(anchor_rates, anchor_ssim, dpp_rates, dpp_ssim)

    result = {
        "input_yuv": str(args.input_yuv),
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "num_frames": num_frames,
        "checkpoint": str(args.checkpoint),
        "residual_strength": None if preprocessor is None else preprocessor.residual_strength,
        "crfs": args.crfs,
        "per_qp": per_qp,
        "anchor_rates_bpf": anchor_rates,
        "anchor_vmaf": anchor_vmaf,
        "anchor_ssim": anchor_ssim,
        "dpp_rates_bpf": dpp_rates,
        "dpp_vmaf": dpp_vmaf,
        "dpp_ssim": dpp_ssim,
        "bd_rate_vmaf_dpp_vs_anchor": bd_rate_vmaf,
        "bd_rate_vmaf_error": bd_rate_vmaf_error,
        "bd_vmaf_dpp_minus_anchor": bd_vmaf,
        "bd_vmaf_error": bd_vmaf_error,
        "bd_rate_ssim_dpp_vs_anchor": bd_rate_ssim,
        "bd_rate_ssim_error": bd_rate_ssim_error,
        "bd_ssim_dpp_minus_anchor": bd_ssim,
        "bd_ssim_error": bd_ssim_error,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
