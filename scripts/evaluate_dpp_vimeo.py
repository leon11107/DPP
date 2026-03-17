from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from dpp.models.preprocessor import DPPPreprocessor
from dpp.losses import vmaf_score
from dpp.utils.color import replace_luma, rgb_to_yuv
from dpp.utils.ffmpeg import decode_frame, encode_triplet_with_x264
from dpp.utils.metrics import bd_metric, bd_rate, psnr, ssim


def load_rgb(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def save_rgb(tensor: torch.Tensor, path: Path) -> None:
    arr = (tensor.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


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


def maybe_preprocess(frame: torch.Tensor, preprocessor: DPPPreprocessor | None) -> torch.Tensor:
    if preprocessor is None:
        return frame
    return preprocessor(frame)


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


def evaluate_sequence(
    sequence_dir: Path,
    preprocessor: DPPPreprocessor | None,
    device: torch.device,
    work_dir: Path,
    crfs: list[int],
) -> dict[str, object]:
    frame_paths = [sequence_dir / "im1.png", sequence_dir / "im2.png", sequence_dir / "im3.png"]
    frames_rgb = [load_rgb(path) for path in frame_paths]
    current_gray = np.asarray(Image.open(frame_paths[1]).convert("L"), dtype=np.float32) / 255.0
    current_gray_t = torch.from_numpy(current_gray).unsqueeze(0).unsqueeze(0).to(device)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dpp_frames = []
        for idx, rgb in enumerate(frames_rgb):
            y = rgb_to_yuv(rgb.unsqueeze(0).to(device))[:, 0:1]
            with torch.no_grad():
                new_y = maybe_preprocess(y, preprocessor)
                dpp_rgb = replace_luma(rgb.unsqueeze(0).to(device), new_y).squeeze(0).cpu()
            out_path = tmp_dir / f"{idx:03d}.png"
            save_rgb(dpp_rgb, out_path)
            dpp_frames.append(out_path)

        anchor_rates = []
        anchor_psnr = []
        anchor_ssim = []
        anchor_vmaf = []
        dpp_rates = []
        dpp_psnr = []
        dpp_ssim = []
        dpp_vmaf = []
        per_qp = []
        seq_work_dir = work_dir / sequence_dir.parent.name / sequence_dir.name
        seq_work_dir.mkdir(parents=True, exist_ok=True)
        for crf in crfs:
            anchor_video = seq_work_dir / f"anchor_{crf}.mp4"
            anchor_frame = seq_work_dir / f"anchor_{crf}_frame1.png"
            encode_triplet_with_x264(frame_paths, anchor_video, crf)
            decode_frame(anchor_video, 1, anchor_frame)
            anchor_decoded = np.asarray(Image.open(anchor_frame).convert("L"), dtype=np.float32) / 255.0
            anchor_rate = anchor_video.stat().st_size * 8.0 / 3.0
            anchor_rates.append(anchor_rate)
            anchor_psnr_value = psnr(current_gray, anchor_decoded)
            anchor_ssim_value = ssim(current_gray, anchor_decoded)
            anchor_decoded_t = torch.from_numpy(anchor_decoded).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                anchor_vmaf_value = float(vmaf_score(current_gray_t, anchor_decoded_t).mean().item())
            anchor_psnr.append(anchor_psnr_value)
            anchor_ssim.append(anchor_ssim_value)
            anchor_vmaf.append(anchor_vmaf_value)

            dpp_video = seq_work_dir / f"dpp_{crf}.mp4"
            dpp_frame = seq_work_dir / f"dpp_{crf}_frame1.png"
            encode_triplet_with_x264(dpp_frames, dpp_video, crf)
            decode_frame(dpp_video, 1, dpp_frame)
            dpp_decoded = np.asarray(Image.open(dpp_frame).convert("L"), dtype=np.float32) / 255.0
            dpp_rate = dpp_video.stat().st_size * 8.0 / 3.0
            dpp_rates.append(dpp_rate)
            dpp_psnr_value = psnr(current_gray, dpp_decoded)
            dpp_ssim_value = ssim(current_gray, dpp_decoded)
            dpp_decoded_t = torch.from_numpy(dpp_decoded).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                dpp_vmaf_value = float(vmaf_score(current_gray_t, dpp_decoded_t).mean().item())
            dpp_psnr.append(dpp_psnr_value)
            dpp_ssim.append(dpp_ssim_value)
            dpp_vmaf.append(dpp_vmaf_value)
            per_qp.append(
                {
                    "qp": crf,
                    "anchor_rate": anchor_rate,
                    "anchor_psnr": anchor_psnr_value,
                    "anchor_ssim": anchor_ssim_value,
                    "anchor_vmaf": anchor_vmaf_value,
                    "dpp_rate": dpp_rate,
                    "dpp_psnr": dpp_psnr_value,
                    "dpp_ssim": dpp_ssim_value,
                    "dpp_vmaf": dpp_vmaf_value,
                }
            )

    bd_rate_ssim, bd_rate_ssim_error = _safe_bd_rate(anchor_rates, anchor_ssim, dpp_rates, dpp_ssim)
    bd_rate_psnr, bd_rate_psnr_error = _safe_bd_rate(anchor_rates, anchor_psnr, dpp_rates, dpp_psnr)
    bd_rate_vmaf, bd_rate_vmaf_error = _safe_bd_rate(anchor_rates, anchor_vmaf, dpp_rates, dpp_vmaf)
    bd_ssim, bd_ssim_error = _safe_bd_metric(anchor_rates, anchor_ssim, dpp_rates, dpp_ssim)
    bd_psnr, bd_psnr_error = _safe_bd_metric(anchor_rates, anchor_psnr, dpp_rates, dpp_psnr)
    bd_vmaf, bd_vmaf_error = _safe_bd_metric(anchor_rates, anchor_vmaf, dpp_rates, dpp_vmaf)
    return {
        "sequence": str(sequence_dir),
        "crfs": crfs,
        "per_qp": per_qp,
        "bd_rate_ssim_dpp_vs_anchor": bd_rate_ssim,
        "bd_rate_ssim_error": bd_rate_ssim_error,
        "bd_rate_psnr_dpp_vs_anchor": bd_rate_psnr,
        "bd_rate_psnr_error": bd_rate_psnr_error,
        "bd_rate_vmaf_dpp_vs_anchor": bd_rate_vmaf,
        "bd_rate_vmaf_error": bd_rate_vmaf_error,
        "bd_ssim_dpp_minus_anchor": bd_ssim,
        "bd_ssim_error": bd_ssim_error,
        "bd_psnr_dpp_minus_anchor_db": bd_psnr,
        "bd_psnr_error": bd_psnr_error,
        "bd_vmaf_dpp_minus_anchor": bd_vmaf,
        "bd_vmaf_error": bd_vmaf_error,
        # Backward-compatible aliases used by earlier scripts.
        "bd_rate_dpp_vs_anchor": bd_rate_ssim,
        "bd_rate_error": bd_rate_ssim_error,
        "anchor_psnr": anchor_psnr,
        "anchor_ssim": anchor_ssim,
        "anchor_vmaf": anchor_vmaf,
        "dpp_psnr": dpp_psnr,
        "dpp_ssim": dpp_ssim,
        "dpp_vmaf": dpp_vmaf,
        "anchor_rates": anchor_rates,
        "dpp_rates": dpp_rates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vimeo-root", type=Path, default=Path(r"H:/dataset/vimeo_triplet"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/dpp_vimeo_eval"))
    parser.add_argument("--num-sequences", type=int, default=5)
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 22, 26, 30, 34, 38, 42])
    parser.add_argument("--residual-strength", type=float, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = load_preprocessor(args.checkpoint, device, args.residual_strength)
    test_list = (args.vimeo_root / "tri_testlist.txt").read_text(encoding="utf-8").splitlines()
    sequences = [args.vimeo_root / "sequences" / rel.strip() for rel in test_list if rel.strip()][: args.num_sequences]

    results = []
    for sequence_dir in tqdm(sequences, desc="evaluate_dpp_vimeo"):
        results.append(evaluate_sequence(sequence_dir, preprocessor, device, args.work_dir, args.crfs))

    valid_bd_rate_ssim = [item["bd_rate_ssim_dpp_vs_anchor"] for item in results if item["bd_rate_ssim_dpp_vs_anchor"] is not None]
    valid_bd_rate_psnr = [item["bd_rate_psnr_dpp_vs_anchor"] for item in results if item["bd_rate_psnr_dpp_vs_anchor"] is not None]
    valid_bd_rate_vmaf = [item["bd_rate_vmaf_dpp_vs_anchor"] for item in results if item["bd_rate_vmaf_dpp_vs_anchor"] is not None]
    valid_bd_ssim = [item["bd_ssim_dpp_minus_anchor"] for item in results if item["bd_ssim_dpp_minus_anchor"] is not None]
    valid_bd_psnr = [item["bd_psnr_dpp_minus_anchor_db"] for item in results if item["bd_psnr_dpp_minus_anchor_db"] is not None]
    valid_bd_vmaf = [item["bd_vmaf_dpp_minus_anchor"] for item in results if item["bd_vmaf_dpp_minus_anchor"] is not None]
    summary = {
        "residual_strength": None if preprocessor is None else preprocessor.residual_strength,
        "num_sequences": len(results),
        "num_valid_bd_rate_ssim": len(valid_bd_rate_ssim),
        "average_bd_rate_ssim_dpp_vs_anchor": float(np.mean(valid_bd_rate_ssim)) if valid_bd_rate_ssim else None,
        "num_valid_bd_rate_psnr": len(valid_bd_rate_psnr),
        "average_bd_rate_psnr_dpp_vs_anchor": float(np.mean(valid_bd_rate_psnr)) if valid_bd_rate_psnr else None,
        "num_valid_bd_rate_vmaf": len(valid_bd_rate_vmaf),
        "average_bd_rate_vmaf_dpp_vs_anchor": float(np.mean(valid_bd_rate_vmaf)) if valid_bd_rate_vmaf else None,
        "num_valid_bd_ssim": len(valid_bd_ssim),
        "average_bd_ssim_dpp_minus_anchor": float(np.mean(valid_bd_ssim)) if valid_bd_ssim else None,
        "num_valid_bd_psnr": len(valid_bd_psnr),
        "average_bd_psnr_dpp_minus_anchor_db": float(np.mean(valid_bd_psnr)) if valid_bd_psnr else None,
        "num_valid_bd_vmaf": len(valid_bd_vmaf),
        "average_bd_vmaf_dpp_minus_anchor": float(np.mean(valid_bd_vmaf)) if valid_bd_vmaf else None,
        # Backward-compatible aliases used by earlier scripts.
        "num_valid_bd_rate": len(valid_bd_rate_ssim),
        "average_bd_rate_dpp_vs_anchor": float(np.mean(valid_bd_rate_ssim)) if valid_bd_rate_ssim else None,
        "results": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
