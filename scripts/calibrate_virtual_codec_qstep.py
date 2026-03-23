from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from dpp.utils.ffmpeg import decode_frame, encode_triplet_with_x264
from dpp.utils.metrics import psnr, ssim
from dpp.virtual_codec.codec import VirtualCodec


def load_gray(path: Path) -> tuple[torch.Tensor, np.ndarray]:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0), arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vimeo-root", type=Path, default=Path(r"H:/dataset/vimeo_triplet"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_calibration"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/vc_qstep_calibration.json"))
    parser.add_argument("--num-sequences", type=int, default=5)
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 22, 26, 30, 34, 38, 42])
    parser.add_argument("--search-radius", type=int, default=6)
    parser.add_argument("--motion-temperature", type=float, default=8.0)
    parser.add_argument("--motion-topk", type=int, default=9)
    parser.add_argument("--motion-bias", type=float, default=0.15)
    parser.add_argument("--motion-hard", action="store_true")
    parser.add_argument("--psnr-weight", type=float, default=1.0)
    parser.add_argument("--log-rate-weight", type=float, default=2.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_list = (args.vimeo_root / "tri_testlist.txt").read_text(encoding="utf-8").splitlines()
    sequences = [args.vimeo_root / "sequences" / rel.strip() for rel in test_list if rel.strip()][: args.num_sequences]
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Cache x264 metrics once so we can evaluate codec settings quickly.
    cache: list[dict[str, object]] = []
    for sequence_dir in tqdm(sequences, desc="cache_x264"):
        frames = [sequence_dir / "im1.png", sequence_dir / "im2.png", sequence_dir / "im3.png"]
        prev_t, _ = load_gray(frames[0])
        cur_t, cur_np = load_gray(frames[1])
        pixels = float(cur_np.size)
        seq_work_dir = args.work_dir / sequence_dir.parent.name / sequence_dir.name
        seq_work_dir.mkdir(parents=True, exist_ok=True)
        for crf in args.crfs:
            video_path = seq_work_dir / f"x264_crf_{crf}.mp4"
            frame_path = seq_work_dir / f"x264_crf_{crf}_frame1.png"
            if not video_path.exists():
                encode_triplet_with_x264(frames, video_path, crf=crf)
            if not frame_path.exists():
                decode_frame(video_path, frame_index=1, output_path=frame_path)
            decoded = np.asarray(Image.open(frame_path).convert("L"), dtype=np.float32) / 255.0
            cache.append(
                {
                    "sequence": str(sequence_dir),
                    "qp": crf,
                    "prev_t": prev_t.to(device),
                    "cur_t": cur_t.to(device),
                    "cur_np": cur_np,
                    "x264_rate": video_path.stat().st_size * 8.0 / 3.0 / pixels,
                    "x264_psnr": psnr(cur_np, decoded),
                    "x264_ssim": ssim(cur_np, decoded),
                }
            )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    base_state = checkpoint["codec"]
    results: list[dict[str, float]] = []
    codec = VirtualCodec(
        search_radius=args.search_radius,
        motion_temperature=args.motion_temperature,
        motion_hard=args.motion_hard,
        motion_topk=args.motion_topk,
        motion_bias=args.motion_bias,
    ).to(device).eval()
    codec.load_state_dict(base_state, strict=False)

    rate_ratio = []
    psnr_gap = []
    ssim_gap = []
    abs_log_rate_gap = []
    with torch.no_grad():
        for item in cache:
            qp = int(item["qp"])
            out = codec(
                item["cur_t"],
                previous=item["prev_t"],
                qp=qp,
                mode="inter",
            )
            virtual_rate = float(out.entropy.bpp.mean().cpu())
            virtual_rec = out.reconstructed.squeeze().cpu().numpy()
            x264_rate = float(item["x264_rate"])
            x264_psnr = float(item["x264_psnr"])
            x264_ssim = float(item["x264_ssim"])
            rate_ratio.append(virtual_rate / x264_rate)
            psnr_gap.append(psnr(item["cur_np"], virtual_rec) - x264_psnr)
            ssim_gap.append(ssim(item["cur_np"], virtual_rec) - x264_ssim)
            abs_log_rate_gap.append(abs(math.log(max(virtual_rate, 1e-9)) - math.log(max(x264_rate, 1e-9))))

    mean_abs_psnr_gap = float(np.mean(np.abs(psnr_gap)))
    mean_abs_log_rate_gap = float(np.mean(abs_log_rate_gap))
    objective = args.psnr_weight * mean_abs_psnr_gap + args.log_rate_weight * mean_abs_log_rate_gap
    results.append(
        {
            "mean_rate_ratio": float(np.mean(rate_ratio)),
            "mean_psnr_gap_db": float(np.mean(psnr_gap)),
            "mean_ssim_gap": float(np.mean(ssim_gap)),
            "mean_abs_psnr_gap_db": mean_abs_psnr_gap,
            "mean_abs_log_rate_gap": mean_abs_log_rate_gap,
            "objective": float(objective),
        }
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "num_sequences": len(sequences),
        "num_points": len(cache),
        "psnr_weight": args.psnr_weight,
        "log_rate_weight": args.log_rate_weight,
        "best": results[0] if results else None,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
