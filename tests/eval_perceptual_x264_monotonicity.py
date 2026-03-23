from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from dpp.models.perceptual import KonIQPerceptualModel


RECOMMENDED_SEQUENCES = (
    "crowd_run_1080p50.yuv",
    "blue_sky_1080p25.yuv",
    "ducks_take_off_1080p50.yuv",
    "old_town_cross_1080p50.yuv",
    "dinner_1080p30.yuv",
    "station2_1080p25.yuv",
)


def _parse_video_name(path: Path) -> tuple[int, int, int]:
    stem = path.stem
    if "_1080p" not in stem:
        raise ValueError(f"unsupported naming pattern for {path}")
    fps = int(stem.rsplit("p", 1)[1])
    return 1920, 1080, fps


def _resolve_ffmpeg(ffmpeg_bin: str | None) -> str:
    if ffmpeg_bin:
        return ffmpeg_bin
    bundled = "/workspace/tools/ffmpeg/ffmpeg-n8.0-latest-linux64-gpl-8.0/bin/ffmpeg"
    return bundled if Path(bundled).exists() else (shutil.which("ffmpeg") or "ffmpeg")


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(
            "command failed:\n"
            + " ".join(cmd)
            + "\nstdout:\n"
            + result.stdout
            + "\nstderr:\n"
            + result.stderr
        )


def _encode_codec(
    *,
    ffmpeg_bin: str,
    input_yuv: Path,
    output_video: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    crf: int,
    preset: str,
    codec: str,
    av1_encoder: str,
    av1_cpu_used: int,
) -> None:
    output_video.parent.mkdir(parents=True, exist_ok=True)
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
        str(input_yuv),
        "-frames:v",
        str(num_frames),
        "-an",
    ]
    if codec == "x264":
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    elif codec == "x265":
        cmd += [
            "-c:v",
            "libx265",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    elif codec == "av1":
        cmd += [
            "-c:v",
            av1_encoder,
            "-crf",
            str(crf),
            "-b:v",
            "0",
            "-cpu-used",
            str(av1_cpu_used),
            "-row-mt",
            "1",
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        raise ValueError(f"unsupported codec: {codec}")
    cmd += [str(output_video)]
    _run(cmd)


def _decode_rgb_frames_from_raw_yuv(
    *,
    ffmpeg_bin: str,
    input_yuv: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
) -> torch.Tensor:
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        str(input_yuv),
        "-frames:v",
        str(num_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    return _bytes_to_rgb_tensor(result.stdout, width=width, height=height, num_frames=num_frames)


def _decode_rgb_frames_from_video(
    *,
    ffmpeg_bin: str,
    input_video: Path,
    width: int,
    height: int,
    num_frames: int,
) -> torch.Tensor:
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(input_video),
        "-frames:v",
        str(num_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    return _bytes_to_rgb_tensor(result.stdout, width=width, height=height, num_frames=num_frames)


def _bytes_to_rgb_tensor(blob: bytes, *, width: int, height: int, num_frames: int) -> torch.Tensor:
    frame_bytes = width * height * 3
    expected = frame_bytes * num_frames
    if len(blob) != expected:
        raise RuntimeError(f"decoded byte size mismatch: expected={expected}, got={len(blob)}")
    tensor = torch.frombuffer(blob, dtype=torch.uint8).clone()
    tensor = tensor.view(num_frames, height, width, 3).permute(0, 3, 1, 2).float() / 255.0
    return tensor


def _prepare_for_model(rgb: torch.Tensor) -> torch.Tensor:
    rgb = F.interpolate(rgb, size=(256, 256), mode="bilinear", align_corners=False)
    top = (256 - 224) // 2
    return rgb[:, :, top : top + 224, top : top + 224]


def _load_model(checkpoint: Path, device: torch.device) -> KonIQPerceptualModel:
    state = torch.load(checkpoint, map_location="cpu")
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    model_args = state.get("model_args", {}) if isinstance(state, dict) else {}
    model = KonIQPerceptualModel(
        pretrained=False,
        layer_fusion=bool(model_args.get("layer_fusion", False)),
        tap_indices=None
        if model_args.get("tap_indices", None) is None
        else tuple(int(v) for v in model_args["tap_indices"]),
    ).to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def _score_frames(
    model: KonIQPerceptualModel,
    frames: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    scores: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, frames.shape[0], batch_size):
            batch = frames[start : start + batch_size].to(device)
            out = model(batch)
            scores.append(out.mos.detach().cpu())
    return torch.cat(scores, dim=0)


def _is_monotonic_nonincreasing(values: Iterable[float], *, atol: float = 1e-6) -> bool:
    vals = list(values)
    return all(vals[i] >= vals[i + 1] - atol for i in range(len(vals) - 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check frozen perceptual MOS monotonicity on original vs codec-compressed sequences.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/perceptual_layerfusion_best_earlystop.pt"))
    parser.add_argument("--ori-dir", type=Path, default=Path("ori"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/perceptual_codec_monotonicity"))
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 26, 34, 42])
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--codec", choices=("x264", "x265", "av1"), default="x264")
    parser.add_argument("--av1-encoder", choices=("libaom-av1", "libsvtav1"), default="libaom-av1")
    parser.add_argument("--av1-cpu-used", type=int, default=6)
    parser.add_argument("--ffmpeg-bin", type=str, default=None)
    parser.add_argument("--sequences", type=str, nargs="*", default=list(RECOMMENDED_SEQUENCES))
    args = parser.parse_args()

    ffmpeg_bin = _resolve_ffmpeg(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(args.checkpoint, device)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for seq_name in args.sequences:
        src = args.ori_dir / seq_name
        if not src.exists():
            raise FileNotFoundError(src)
        width, height, fps = _parse_video_name(src)

        original_rgb = _decode_rgb_frames_from_raw_yuv(
            ffmpeg_bin=ffmpeg_bin,
            input_yuv=src,
            width=width,
            height=height,
            fps=fps,
            num_frames=args.num_frames,
        )
        original_mos = _score_frames(
            model,
            _prepare_for_model(original_rgb),
            device=device,
            batch_size=args.batch_size,
        )
        original_mean = float(original_mos.mean().item())
        original_std = float(original_mos.std(unbiased=False).item())
        seq_record = {
            "sequence": seq_name,
            "variant": "orig",
            "crf": None,
            "mos_mean": original_mean,
            "mos_std": original_std,
            "mos_min": float(original_mos.min().item()),
            "mos_max": float(original_mos.max().item()),
        }
        records.append(seq_record)

        crf_means = [original_mean]
        crf_labels = ["orig"]
        for crf in args.crfs:
            suffix = ".mkv" if args.codec == "av1" else ".mp4"
            video_path = args.work_dir / "encoded" / src.stem / f"{args.codec}_crf{crf:02d}{suffix}"
            _encode_codec(
                ffmpeg_bin=ffmpeg_bin,
                input_yuv=src,
                output_video=video_path,
                width=width,
                height=height,
                fps=fps,
                num_frames=args.num_frames,
                crf=int(crf),
                preset=args.preset,
                codec=str(args.codec),
                av1_encoder=str(args.av1_encoder),
                av1_cpu_used=int(args.av1_cpu_used),
            )
            rgb = _decode_rgb_frames_from_video(
                ffmpeg_bin=ffmpeg_bin,
                input_video=video_path,
                width=width,
                height=height,
                num_frames=args.num_frames,
            )
            mos = _score_frames(
                model,
                _prepare_for_model(rgb),
                device=device,
                batch_size=args.batch_size,
            )
            mean = float(mos.mean().item())
            std = float(mos.std(unbiased=False).item())
            records.append(
                {
                    "sequence": seq_name,
                    "variant": f"crf{crf:02d}",
                    "crf": int(crf),
                    "mos_mean": mean,
                    "mos_std": std,
                    "mos_min": float(mos.min().item()),
                    "mos_max": float(mos.max().item()),
                    "mos_delta_vs_orig": mean - original_mean,
                }
            )
            crf_means.append(mean)
            crf_labels.append(f"crf{crf:02d}")

        summary_rows.append(
            {
                "sequence": seq_name,
                "orig_mos_mean": original_mean,
                "crf18_mos_mean": crf_means[1] if len(crf_means) > 1 else None,
                "crf26_mos_mean": crf_means[2] if len(crf_means) > 2 else None,
                "crf34_mos_mean": crf_means[3] if len(crf_means) > 3 else None,
                "crf42_mos_mean": crf_means[4] if len(crf_means) > 4 else None,
                "monotonic_nonincreasing": _is_monotonic_nonincreasing(crf_means),
                "labels": crf_labels,
                "means": crf_means,
            }
        )

    overall = {
        "checkpoint": str(args.checkpoint),
        "codec": str(args.codec),
        "av1_encoder": str(args.av1_encoder) if args.codec == "av1" else None,
        "sequences": list(args.sequences),
        "num_frames": int(args.num_frames),
        "crfs": [int(v) for v in args.crfs],
        "preset": str(args.preset),
        "monotonic_sequence_count": int(sum(1 for row in summary_rows if row["monotonic_nonincreasing"])),
        "total_sequences": int(len(summary_rows)),
        "summary_rows": summary_rows,
    }

    csv_path = args.work_dir / f"perceptual_{args.codec}_monotonicity.records.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sequence",
                "variant",
                "crf",
                "mos_mean",
                "mos_std",
                "mos_min",
                "mos_max",
                "mos_delta_vs_orig",
            ],
        )
        writer.writeheader()
        for row in records:
            writer.writerow(row)

    json_path = args.work_dir / f"perceptual_{args.codec}_monotonicity.summary.json"
    json_path.write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(json_path)
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
