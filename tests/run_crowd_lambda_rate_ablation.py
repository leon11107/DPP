from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.eval_paper42_rd import (
    _encode_yuv420_with_x264,
    _resolve_ffmpeg_ffprobe,
    create_dpp_yuv,
    libvmaf_metrics,
    load_preprocessor,
)
from tests.probe_hotspot_signed_direction import (
    _block_any,
    _codec_block_maps,
    _direction_stats,
    _read_y_float,
    _read_y_u8,
    _topk_mask,
)
from tests.eval_paper42_rd import resolve_num_frames
from dpp.virtual_codec.codec import VirtualCodec


def _run(cmd: list[str], *, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fp:
        result = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=fp,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\nsee {log_path}")


def _diff_bytes(src: Path, dpp: Path, *, width: int, height: int, num_frames: int) -> int:
    frame_bytes = width * height * 3 // 2
    total_bytes = frame_bytes * num_frames
    src_bytes = src.read_bytes()[:total_bytes]
    dpp_bytes = dpp.read_bytes()[:total_bytes]
    return len(src_bytes) - sum(1 for x, y in zip(src_bytes, dpp_bytes) if x == y)


def _infer_fps(seq: dict[str, object]) -> int:
    if "fps" in seq:
        return int(seq["fps"])
    name = str(seq.get("name", ""))
    match = re.search(r"p(\d+)$", name)
    if match:
        return int(match.group(1))
    return 30


def _signed_direction(
    *,
    checkpoint: Path,
    src_yuv: Path,
    dpp_yuv: Path,
    width: int,
    height: int,
    num_frames: int,
    qps: list[int],
    yuv_limited_range: bool,
) -> dict[str, dict[str, float]]:
    device = torch.device("cpu")
    codec = VirtualCodec(block_size=8, block_sizes=(8,)).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu")
    if "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)
    codec.entropy.requires_grad_(False)

    out: dict[str, dict[str, float]] = {}
    stat_keys = ["q_nonzero", "q_ge2", "q_hf_nonzero", "q_hf_ge2", "qhf_abs", "residual_abs", "satd"]
    for qp in qps:
        accum: dict[str, list[float]] = {"edited_block_frac": []}
        for hotspot in ("residual", "qhf"):
            for key in stat_keys:
                for name in ("neg_frac", "pos_frac", "zero_frac", "mean_delta"):
                    accum[f"{hotspot}_{key}_{name}"] = []
        prev_src_y = None
        prev_dpp_y = None
        with torch.no_grad():
            for frame_idx in range(num_frames):
                src_y_u8 = _read_y_u8(src_yuv, width=width, height=height, frame_idx=frame_idx)
                dpp_y_u8 = _read_y_u8(dpp_yuv, width=width, height=height, frame_idx=frame_idx)
                edited_4x4 = _block_any(src_y_u8 != dpp_y_u8, block_size=4)
                edited_count = int(edited_4x4.sum())
                accum["edited_block_frac"].append(float(edited_4x4.mean()))
                if edited_count <= 0:
                    continue
                src_y = _read_y_float(
                    src_yuv,
                    width=width,
                    height=height,
                    frame_idx=frame_idx,
                    yuv_limited_range=yuv_limited_range,
                    device=device,
                )
                dpp_y = _read_y_float(
                    dpp_yuv,
                    width=width,
                    height=height,
                    frame_idx=frame_idx,
                    yuv_limited_range=yuv_limited_range,
                    device=device,
                )
                if frame_idx == 0 or prev_src_y is None:
                    src_out = codec(src_y, qp=int(qp), mode="intra", block_size=8)
                    dpp_out = codec(dpp_y, qp=int(qp), mode="intra", block_size=8)
                else:
                    src_out = codec(src_y, previous=prev_src_y, qp=int(qp), mode="inter", block_size=8)
                    dpp_out = codec(dpp_y, previous=prev_dpp_y, qp=int(qp), mode="inter", block_size=8)
                prev_src_y = src_y
                prev_dpp_y = dpp_y

                src_maps = _codec_block_maps(src_out)
                dpp_maps = _codec_block_maps(dpp_out)
                hotspot_masks = {
                    "residual": edited_4x4 & _topk_mask(src_maps["residual_abs"], edited_count),
                    "qhf": edited_4x4 & _topk_mask(src_maps["qhf_abs"], edited_count),
                }
                for hotspot_name, hotspot_mask in hotspot_masks.items():
                    if not hotspot_mask.any():
                        continue
                    for key in stat_keys:
                        delta = (
                            dpp_maps[key].detach().cpu().numpy()[hotspot_mask]
                            - src_maps[key].detach().cpu().numpy()[hotspot_mask]
                        )
                        stats = _direction_stats(delta)
                        for name, value in stats.items():
                            if name == "count":
                                continue
                            accum[f"{hotspot_name}_{key}_{name}"].append(float(value))
        row = {"edited_block_frac_mean": float(np.mean(accum["edited_block_frac"]))}
        for key, values in accum.items():
            if key == "edited_block_frac":
                continue
            row[f"{key}_mean"] = float(np.mean(values)) if values else 0.0
        out[str(qp)] = row
    return out


def _fixed_qp_direction(
    *,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    src_yuv: Path,
    dpp_yuv: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    qps: list[int],
    work_dir: Path,
) -> dict[str, dict[str, float]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, float]] = {}
    for qp in qps:
        anchor = work_dir / f"anchor_qp{qp}.mp4"
        dpp = work_dir / f"dpp_qp{qp}.mp4"
        _encode_yuv420_with_x264(
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            input_path=src_yuv,
            output_path=anchor,
            crf=qp,
            width=width,
            height=height,
            fps=fps,
            num_frames=num_frames,
            preset="veryslow",
            tune="ssim",
            threads=1,
            out_width=width,
            out_height=height,
            rc_mode="qp",
        )
        _encode_yuv420_with_x264(
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            input_path=dpp_yuv,
            output_path=dpp,
            crf=qp,
            width=width,
            height=height,
            fps=fps,
            num_frames=num_frames,
            preset="veryslow",
            tune="ssim",
            threads=1,
            out_width=width,
            out_height=height,
            rc_mode="qp",
        )
        anchor_vmaf, anchor_ssim = libvmaf_metrics(
            ffmpeg_bin=ffmpeg_bin,
            distorted_video=anchor,
            reference_yuv=src_yuv,
            ref_width=width,
            ref_height=height,
            fps=fps,
            num_frames=num_frames,
            work_dir=work_dir,
            log_name=f"libvmaf_anchor_qp{qp}.json",
            model="version=vmaf_v0.6.1",
        )
        dpp_vmaf, dpp_ssim = libvmaf_metrics(
            ffmpeg_bin=ffmpeg_bin,
            distorted_video=dpp,
            reference_yuv=src_yuv,
            ref_width=width,
            ref_height=height,
            fps=fps,
            num_frames=num_frames,
            work_dir=work_dir,
            log_name=f"libvmaf_dpp_qp{qp}.json",
            model="version=vmaf_v0.6.1",
        )
        anchor_bpf = anchor.stat().st_size * 8.0 / num_frames
        dpp_bpf = dpp.stat().st_size * 8.0 / num_frames
        out[str(qp)] = {
            "rate_delta_percent": (dpp_bpf / anchor_bpf - 1.0) * 100.0,
            "vmaf_delta": dpp_vmaf - anchor_vmaf,
            "ssim_delta": dpp_ssim - anchor_ssim,
        }
    return out


def main() -> None:
    py = "/venv/py313/bin/python"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    out_root = REPO_ROOT / "artifacts" / "vc_regression_20260322" / "lambda_rate_ablation_crowd"
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = REPO_ROOT / "artifacts" / "vc_regression_20260322" / "openbook_crowd_only_yuv_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    seq = payload["sequences"][0]
    src_yuv = Path(seq["path"])
    width = int(seq["width"])
    height = int(seq["height"])
    fps = _infer_fps(seq)
    yuv_limited_range = bool(payload.get("yuv_limited_range", True))
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_ffprobe(None, None)

    lambda_base = 5e-4
    multipliers = [1, 2, 4, 8]
    summary: dict[str, object] = {"cases": []}

    for mult in multipliers:
        lam = lambda_base * mult
        tag = f"l{mult}x"
        ckpt = out_root / f"{tag}.pt"
        log_path = out_root / f"{tag}.jsonl"
        train_log = out_root / f"{tag}.stdout.log"
        if not ckpt.exists():
            cmd = [
                py,
                "scripts/train_dpp.py",
                "--dataset-type",
                "raw_yuv",
                "--raw-yuv-manifest",
                str(manifest.relative_to(REPO_ROOT)),
                "--init-checkpoint",
                "artifacts/entropy_interp_v4_grid/entropy_interp_a075.pt",
                "--output",
                str(ckpt.relative_to(REPO_ROOT)),
                "--steps",
                "250",
                "--batch-size",
                "4",
                "--val-batch-size",
                "1",
                "--val-ratio",
                "0.0",
                "--val-every",
                "250",
                "--crop-sizes",
                "256",
                "--lr",
                "1e-4",
                "--lambda-rate",
                str(lam),
                "--gamma",
                "0.0",
                "--freeze-entropy",
                "--train-block-sizes",
                "8",
                "--val-block-size",
                "8",
                "--fidelity-metric",
                "ms_ssim",
                "--residual-mode",
                "--residual-strength",
                "8.0",
                "--preprocessor-final-init-std",
                "1e-3",
                "--log-path",
                str(log_path.relative_to(REPO_ROOT)),
                "--save-every",
                "250",
                "--deploy-quant-aware",
                "--yuv-limited-range",
                "--seed",
                "0",
            ]
            _run(cmd, env=env, log_path=train_log)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        preprocessor = load_preprocessor(ckpt, device)
        dpp_dir = out_root / f"{tag}_dpp"
        dpp_dir.mkdir(parents=True, exist_ok=True)
        dpp_yuv = dpp_dir / "crowd_run_1080p50_dpp.yuv"
        create_dpp_yuv(
            input_path=src_yuv,
            output_path=dpp_yuv,
            width=width,
            height=height,
            num_frames=20,
            preprocessor=preprocessor,
            device=device,
            yuv_limited_range=yuv_limited_range,
        )
        diff_bytes = _diff_bytes(src_yuv, dpp_yuv, width=width, height=height, num_frames=20)
        signed = _signed_direction(
            checkpoint=ckpt,
            src_yuv=src_yuv,
            dpp_yuv=dpp_yuv,
            width=width,
            height=height,
            num_frames=3,
            qps=[18, 34],
            yuv_limited_range=yuv_limited_range,
        )
        direction = _fixed_qp_direction(
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            src_yuv=src_yuv,
            dpp_yuv=dpp_yuv,
            width=width,
            height=height,
            fps=fps,
            num_frames=3,
            qps=[18, 34],
            work_dir=out_root / f"{tag}_qp_eval",
        )
        summary["cases"].append(
            {
                "tag": tag,
                "lambda_rate": lam,
                "checkpoint": str(ckpt),
                "diff_bytes_20f": diff_bytes,
                "signed_direction": signed,
                "final_direction": direction,
            }
        )
        (out_root / f"{tag}.summary.json").write_text(
            json.dumps(summary["cases"][-1], indent=2), encoding="utf-8"
        )

    out_path = out_root / "lambda_rate_ablation.summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
