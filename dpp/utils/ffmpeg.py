from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def _run(cmd: list[str]) -> None:
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr.strip()}"
        )


def _require_valid_video(video_path: Path) -> None:
    _run(
        [
            FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,nb_frames,width,height",
            "-of",
            "default=noprint_wrappers=1",
            str(video_path),
        ]
    )


def encode_triplet_with_x264(
    frame_paths: list[Path],
    output_path: Path,
    crf: int,
    preset: str = "medium",
    tune: str = "ssim",
    threads: int = 4,
    framerate: int = 25,
) -> None:
    if len(frame_paths) == 0:
        raise ValueError("frame_paths must contain at least one frame")
    with Image.open(frame_paths[0]) as first:
        width, height = first.size
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, src in enumerate(frame_paths):
            shutil.copy2(src, tmp_dir / f"{idx:03d}.png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_output = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
        if tmp_output.exists():
            tmp_output.unlink()
        cmd = [
            FFMPEG,
            "-y",
            "-framerate",
            str(framerate),
            "-i",
            str(tmp_dir / "%03d.png"),
            "-vf",
            f"scale={width}:{height}:flags=lanczos",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-threads",
            str(threads),
            "-pix_fmt",
            "yuv420p",
            "-preset",
            preset,
            "-crf",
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
            "-f",
            "mp4",
            str(tmp_output),
        ]
        _run(cmd)
        _require_valid_video(tmp_output)
        if output_path.exists():
            output_path.unlink()
        tmp_output.replace(output_path)


def encode_yuv420_with_x264(
    input_path: Path,
    output_path: Path,
    crf: int,
    width: int,
    height: int,
    fps: int = 25,
    num_frames: int | None = None,
    preset: str = "medium",
    tune: str = "ssim",
    threads: int = 4,
    out_width: int | None = None,
    out_height: int | None = None,
) -> None:
    scale_w = out_width if out_width is not None else width
    scale_h = out_height if out_height is not None else height
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    if tmp_output.exists():
        tmp_output.unlink()
    cmd = [
        FFMPEG,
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
        f"scale={scale_w}:{scale_h}:flags=lanczos",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-threads",
        str(threads),
        "-preset",
        preset,
        "-crf",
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
    ]
    if num_frames is not None:
        cmd.extend(
            [
                "-frames:v",
                str(num_frames),
            ]
        )
    cmd.extend(
        [
        "-f",
        "mp4",
        str(tmp_output),
        ]
    )
    _run(cmd)
    _require_valid_video(tmp_output)
    if output_path.exists():
        output_path.unlink()
    tmp_output.replace(output_path)


def decode_frame(video_path: Path, frame_index: int, output_path: Path) -> None:
    _require_valid_video(video_path)
    cmd = [
        FFMPEG,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-fps_mode",
        "vfr",
        "-frames:v",
        "1",
        str(output_path),
    ]
    _run(cmd)
