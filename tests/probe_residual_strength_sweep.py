from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dpp.virtual_codec.codec import VirtualCodec
from tests.eval_paper42_rd import (
    _encode_yuv420_with_x264,
    _resolve_ffmpeg_ffprobe,
    create_dpp_yuv,
    load_preprocessor,
    resolve_num_frames,
)
from tests.probe_openbook_deviation import _sequence_probe_metrics


def _diff_bytes_first_n_frames(
    orig: Path,
    dpp: Path,
    *,
    width: int,
    height: int,
    num_frames: int,
) -> dict[str, int | bool]:
    frame_bytes = width * height * 3 // 2
    total = frame_bytes * num_frames
    with orig.open("rb") as f1, dpp.open("rb") as f2:
        b1 = f1.read(total)
        b2 = f2.read(total)
    return {
        "same_bytes_first_n_frames": b1 == b2,
        "diff_bytes": int(sum(x != y for x, y in zip(b1, b2))),
        "total_bytes": int(min(len(b1), len(b2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--strengths", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 26, 34, 42])
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--tune", type=str, default="ssim")
    parser.add_argument("--encoder-threads", type=int, default=1)
    parser.add_argument("--ffmpeg-bin", type=str, default=None)
    parser.add_argument("--ffprobe-bin", type=str, default=None)
    parser.add_argument("--yuv-limited-range", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_ffprobe(args.ffmpeg_bin, args.ffprobe_bin)
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    seq = payload["sequences"][0]
    input_yuv = Path(seq["path"])
    seq_name = str(seq.get("name", input_yuv.stem))
    width = int(seq["width"])
    height = int(seq["height"])
    fps = int(seq.get("fps", args.fps))
    num_frames = resolve_num_frames(input_yuv, width, height, int(args.num_frames))

    codec = VirtualCodec(block_size=8, block_sizes=(8,)).to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    if "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)
    codec.entropy.requires_grad_(False)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    anchor_rates: dict[int, tuple[float, float]] = {}
    for crf in args.crfs:
        anchor_video = args.work_dir / f"{seq_name}_anchor_crf{crf}.mp4"
        _encode_yuv420_with_x264(
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            input_path=input_yuv,
            output_path=anchor_video,
            crf=int(crf),
            width=width,
            height=height,
            fps=fps,
            num_frames=num_frames,
            preset=str(args.preset),
            tune=str(args.tune),
            threads=int(args.encoder_threads),
            out_width=width,
            out_height=height,
        )
        rate_bpf = anchor_video.stat().st_size * 8.0 / num_frames
        rate_bpp = rate_bpf / float(width * height)
        anchor_rates[int(crf)] = (float(rate_bpf), float(rate_bpp))

    for strength in args.strengths:
        preprocessor = load_preprocessor(
            args.checkpoint,
            device,
            residual_strength_override=float(strength),
        )
        dpp_yuv = args.work_dir / f"{seq_name}_rs{strength:g}_dpp.yuv"
        create_dpp_yuv(
            input_path=input_yuv,
            output_path=dpp_yuv,
            width=width,
            height=height,
            num_frames=num_frames,
            preprocessor=preprocessor,
            device=device,
            yuv_limited_range=bool(args.yuv_limited_range),
        )
        byte_probe = _diff_bytes_first_n_frames(
            input_yuv,
            dpp_yuv,
            width=width,
            height=height,
            num_frames=num_frames,
        )
        for crf in args.crfs:
            probe = _sequence_probe_metrics(
                input_yuv=input_yuv,
                width=width,
                height=height,
                num_frames=num_frames,
                preprocessor=preprocessor,
                codec=codec,
                crf=int(crf),
                yuv_limited_range=bool(args.yuv_limited_range),
                device=device,
            )
            dpp_video = args.work_dir / f"{seq_name}_rs{strength:g}_crf{crf}.mp4"
            _encode_yuv420_with_x264(
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                input_path=dpp_yuv,
                output_path=dpp_video,
                crf=int(crf),
                width=width,
                height=height,
                fps=fps,
                num_frames=num_frames,
                preset=str(args.preset),
                tune=str(args.tune),
                threads=int(args.encoder_threads),
                out_width=width,
                out_height=height,
            )
            dpp_rate_bpf = dpp_video.stat().st_size * 8.0 / num_frames
            dpp_rate_bpp = dpp_rate_bpf / float(width * height)
            anchor_bpf, anchor_bpp = anchor_rates[int(crf)]
            rows.append(
                {
                    "sequence": seq_name,
                    "strength": float(strength),
                    "crf": int(crf),
                    **probe,
                    **byte_probe,
                    "x264_anchor_bpf": float(anchor_bpf),
                    "x264_dpp_bpf": float(dpp_rate_bpf),
                    "x264_anchor_bpp": float(anchor_bpp),
                    "x264_dpp_bpp": float(dpp_rate_bpp),
                    "x264_rate_delta_percent": (float(dpp_rate_bpf) / float(anchor_bpf) - 1.0) * 100.0,
                }
            )

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "rows": rows,
    }
    out_json = args.work_dir / "residual_strength_sweep.summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
