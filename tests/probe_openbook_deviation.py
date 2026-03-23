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


def _read_y_frame(
    path: Path,
    *,
    width: int,
    height: int,
    frame_idx: int,
    yuv_limited_range: bool,
    device: torch.device,
) -> torch.Tensor:
    y_size = width * height
    frame_bytes = y_size * 3 // 2
    with path.open("rb") as f:
        f.seek(frame_idx * frame_bytes)
        y_raw = f.read(y_size)
    if len(y_raw) != y_size:
        raise RuntimeError(f"short read: {path} frame={frame_idx}")
    y = (
        torch.from_numpy(np.frombuffer(y_raw, dtype=np.uint8).copy())
        .view(1, 1, height, width)
        .to(device=device, dtype=torch.float32)
        / 255.0
    )
    if yuv_limited_range:
        y = ((y * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0)
    return y


def _sequence_probe_metrics(
    *,
    input_yuv: Path,
    width: int,
    height: int,
    num_frames: int,
    preprocessor,
    codec: VirtualCodec,
    crf: int,
    yuv_limited_range: bool,
    device: torch.device,
) -> dict[str, float]:
    pre_abs_sum = 0.0
    max_abs_u8 = 0.0
    residual_sum = 0.0
    qhf_sum = 0.0
    bpp_sum = 0.0
    count = 0
    prev_pre_y = None
    for frame_idx in range(num_frames):
        cur_y = _read_y_frame(
            input_yuv,
            width=width,
            height=height,
            frame_idx=frame_idx,
            yuv_limited_range=yuv_limited_range,
            device=device,
        )
        with torch.no_grad():
            pre_y = preprocessor(cur_y) if preprocessor is not None else cur_y
        diff = (pre_y - cur_y).abs()
        pre_abs_sum += float(diff.mean().cpu().item())
        max_abs_u8 = max(max_abs_u8, float((diff.max() * 255.0).cpu().item()))

        if frame_idx == 0 or prev_pre_y is None:
            out = codec(pre_y, qp=crf, mode="intra", block_size=8)
        else:
            out = codec(pre_y, previous=prev_pre_y, qp=crf, mode="inter", block_size=8)
        residual_sum += float(out.motion.residual.abs().mean().cpu().item())
        qhf_sum += float(out.transform.quantized_subbands[:, 1:, :, :].abs().mean().cpu().item())
        bpp_sum += float(out.entropy.hybrid_bpp.mean().cpu().item())
        prev_pre_y = pre_y
        count += 1

    return {
        "pre_y_abs_diff_mean": pre_abs_sum / max(count, 1),
        "pre_y_abs_diff_u8_mean": (pre_abs_sum / max(count, 1)) * 255.0,
        "max_abs_diff_u8": max_abs_u8,
        "residual_abs_mean": residual_sum / max(count, 1),
        "qhf_abs_mean": qhf_sum / max(count, 1),
        "structured_bpp": bpp_sum / max(count, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dpp-dir", type=Path, default=None)
    parser.add_argument("--sequences", type=str, nargs="*", default=None)
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--rc-mode", type=str, choices=["crf", "qp"], default="crf")
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 26, 34, 42])
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--tune", type=str, default="ssim")
    parser.add_argument("--encoder-threads", type=int, default=1)
    parser.add_argument("--ffmpeg-bin", type=str, default=None)
    parser.add_argument("--ffprobe-bin", type=str, default=None)
    parser.add_argument("--yuv-limited-range", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_ffprobe(args.ffmpeg_bin, args.ffprobe_bin)
    preprocessor = load_preprocessor(args.checkpoint, device)
    codec = VirtualCodec(block_size=8, block_sizes=(8,)).to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    if "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)
    codec.entropy.requires_grad_(False)

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted_sequences = set(args.sequences or [])
    rows: list[dict[str, object]] = []
    args.work_dir.mkdir(parents=True, exist_ok=True)

    for seq in payload.get("sequences", []):
        input_yuv = Path(seq["path"])
        width = int(seq["width"])
        height = int(seq["height"])
        fps = int(seq.get("fps", args.fps))
        seq_name = str(seq.get("name", input_yuv.stem))
        if wanted_sequences and seq_name not in wanted_sequences:
            continue
        num_frames = resolve_num_frames(input_yuv, width, height, int(args.num_frames))
        if args.dpp_dir is not None:
            dpp_yuv = args.dpp_dir / f"{seq_name}_dpp.yuv"
            if not dpp_yuv.exists():
                raise FileNotFoundError(f"missing cached DPP YUV: {dpp_yuv}")
        else:
            dpp_yuv = args.work_dir / f"{seq_name}_dpp.yuv"
            create_dpp_yuv(
                input_yuv,
                dpp_yuv,
                width,
                height,
                num_frames,
                preprocessor,
                device,
                yuv_limited_range=bool(args.yuv_limited_range),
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
            anchor_video = args.work_dir / f"{seq_name}_crf{crf}" / "anchor.mp4"
            dpp_video = args.work_dir / f"{seq_name}_crf{crf}" / "dpp.mp4"
            if not anchor_video.exists():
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
                    rc_mode=str(args.rc_mode),
                )
            if not dpp_video.exists():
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
                    rc_mode=str(args.rc_mode),
                )
            anchor_rate_bpf = anchor_video.stat().st_size * 8.0 / num_frames
            dpp_rate_bpf = dpp_video.stat().st_size * 8.0 / num_frames
            anchor_bpp = float(anchor_rate_bpf) / float(width * height)
            dpp_bpp = float(dpp_rate_bpf) / float(width * height)
            rows.append(
                {
                    "sequence": seq_name,
                    "rc_mode": str(args.rc_mode),
                    "crf": int(crf),
                    **probe,
                    "x264_anchor_bpf": float(anchor_rate_bpf),
                    "x264_dpp_bpf": float(dpp_rate_bpf),
                    "x264_anchor_bpp": anchor_bpp,
                    "x264_dpp_bpp": dpp_bpp,
                    "x264_rate_delta_percent": (float(dpp_rate_bpf) / float(anchor_rate_bpf) - 1.0) * 100.0,
                }
            )

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "rows": rows,
    }
    out_json = args.work_dir / "probe_openbook_deviation.summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
