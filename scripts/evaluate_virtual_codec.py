from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dpp.utils.ffmpeg import decode_frame, encode_triplet_with_x264
from dpp.utils.metrics import bd_metric, bd_rate, psnr, ssim
from dpp.virtual_codec.codec import VirtualCodec


def load_gray(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_eval"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--search-radius", type=int, default=12)
    parser.add_argument("--motion-temperature", type=float, default=8.0)
    parser.add_argument("--motion-topk", type=int, default=0)
    parser.add_argument("--motion-bias", type=float, default=0.0)
    parser.add_argument("--motion-hard", action="store_true")
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 22, 26, 30, 34, 38, 42])
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = VirtualCodec(
        search_radius=args.search_radius,
        motion_temperature=args.motion_temperature,
        motion_hard=args.motion_hard,
        motion_topk=args.motion_topk,
        motion_bias=args.motion_bias,
    ).to(device).eval()
    if args.checkpoint is not None and args.checkpoint.exists():
        state = torch.load(args.checkpoint, map_location="cpu")
        codec.load_state_dict(state["codec"], strict=False)

    frames = [args.sequence_dir / "im1.png", args.sequence_dir / "im2.png", args.sequence_dir / "im3.png"]
    prev = load_gray(frames[0]).to(device)
    cur = load_gray(frames[1]).to(device)
    cur_np = cur.squeeze().cpu().numpy()
    pixels = float(cur.shape[-2] * cur.shape[-1])

    virtual_rates = []
    virtual_psnr = []
    virtual_ssim = []
    x264_rates = []
    x264_psnr = []
    x264_ssim = []
    per_qp = []

    for crf in args.crfs:
        with torch.no_grad():
            out = codec(cur, previous=prev, qp=crf, mode="inter")
        virtual_rate = float(out.entropy.bpp.mean().cpu())
        virtual_decoded = out.reconstructed.squeeze().cpu().numpy()
        virtual_rates.append(virtual_rate)
        virtual_psnr_value = psnr(cur_np, virtual_decoded)
        virtual_ssim_value = ssim(cur_np, virtual_decoded)
        virtual_psnr.append(virtual_psnr_value)
        virtual_ssim.append(virtual_ssim_value)

        video_path = args.work_dir / f"x264_crf_{crf}.mp4"
        frame_path = args.work_dir / f"x264_crf_{crf}_frame1.png"
        encode_triplet_with_x264(frames, video_path, crf=crf)
        decode_frame(video_path, frame_index=1, output_path=frame_path)
        decoded = np.asarray(Image.open(frame_path).convert("L"), dtype=np.float32) / 255.0
        x264_rate = video_path.stat().st_size * 8.0 / 3.0 / pixels
        x264_rates.append(x264_rate)
        x264_psnr_value = psnr(cur_np, decoded)
        x264_ssim_value = ssim(cur_np, decoded)
        x264_psnr.append(x264_psnr_value)
        x264_ssim.append(x264_ssim_value)
        per_qp.append(
            {
                "qp": crf,
                "x264_rate": x264_rate,
                "x264_psnr": x264_psnr_value,
                "x264_ssim": x264_ssim_value,
                "virtual_rate": virtual_rate,
                "virtual_psnr": virtual_psnr_value,
                "virtual_ssim": virtual_ssim_value,
            }
        )

    bd_rate_ssim, bd_rate_ssim_error = _safe_bd_rate(x264_rates, x264_ssim, virtual_rates, virtual_ssim)
    bd_rate_psnr, bd_rate_psnr_error = _safe_bd_rate(x264_rates, x264_psnr, virtual_rates, virtual_psnr)
    bd_ssim, bd_ssim_error = _safe_bd_metric(x264_rates, x264_ssim, virtual_rates, virtual_ssim)
    bd_psnr, bd_psnr_error = _safe_bd_metric(x264_rates, x264_psnr, virtual_rates, virtual_psnr)

    result = {
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "prediction_mode": "inter",
        "crfs": args.crfs,
        "per_qp": per_qp,
        "virtual_rates": virtual_rates,
        "virtual_psnr": virtual_psnr,
        "virtual_ssim": virtual_ssim,
        "x264_rates": x264_rates,
        "x264_psnr": x264_psnr,
        "x264_ssim": x264_ssim,
        "bd_rate_ssim_virtual_vs_x264": bd_rate_ssim,
        "bd_rate_ssim_error": bd_rate_ssim_error,
        "bd_rate_psnr_virtual_vs_x264": bd_rate_psnr,
        "bd_rate_psnr_error": bd_rate_psnr_error,
        "bd_ssim_virtual_minus_x264": bd_ssim,
        "bd_ssim_error": bd_ssim_error,
        "bd_psnr_virtual_minus_x264_db": bd_psnr,
        "bd_psnr_error": bd_psnr_error,
        # Backward-compatible aliases used by earlier scripts.
        "bd_rate_virtual_vs_x264": bd_rate_ssim,
        "bd_rate_error": bd_rate_ssim_error,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
