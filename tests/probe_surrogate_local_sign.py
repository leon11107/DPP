from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from tests.eval_paper42_rd import resolve_num_frames
from tests.probe_hotspot_signed_direction import (
    _block_any,
    _codec_block_maps,
    _read_y_float,
    _read_y_u8,
    _topk_mask,
)


def _factorized_bits_block_map(codec: VirtualCodec, coeffs: torch.Tensor) -> torch.Tensor:
    entropy = codec.entropy
    denom = F.avg_pool2d(
        coeffs.abs(),
        kernel_size=entropy.kernel_size,
        stride=1,
        padding=entropy.kernel_size // 2,
    )
    gain = entropy.log_gain.exp().view(1, -1, 1, 1)
    scales = denom + gain + entropy.eps
    b, c, h, w = coeffs.shape
    values_flat = coeffs.permute(0, 2, 3, 1).reshape(-1, c, 1)
    scales_flat = scales.permute(0, 2, 3, 1).reshape(-1, c, 1)
    probs = entropy._likelihood(values_flat, scales_flat).reshape(b, h, w, c).permute(0, 3, 1, 2)
    bits = -torch.log2(probs)
    return bits.mean(dim=1)[0]


def _structured_block_map(codec: VirtualCodec, coeffs: torch.Tensor, qstep: torch.Tensor) -> torch.Tensor:
    entropy = codec.entropy
    q_abs = coeffs.abs()
    slope = float(entropy.hybrid_sigmoid_slope)
    nz = torch.sigmoid(slope * (q_abs - float(entropy.hybrid_occ_threshold)))
    ge2 = torch.sigmoid(slope * (q_abs - float(entropy.hybrid_tail_threshold)))
    mag = q_abs

    group_index = entropy.hybrid_group_index.to(device=coeffs.device)
    group_count = int(entropy.hybrid_group_count)

    if qstep.ndim == 0:
        qstep = qstep.view(1)
    if qstep.ndim > 1:
        qstep = qstep.reshape(qstep.shape[0], -1).mean(dim=1)
    log_qstep = torch.log(qstep.to(device=coeffs.device, dtype=coeffs.dtype).clamp_min(1e-6))

    occ_weights = F.softplus(entropy.hybrid_occ_group_weights).to(device=coeffs.device, dtype=coeffs.dtype)
    tail_weights = F.softplus(entropy.hybrid_tail_group_weights).to(device=coeffs.device, dtype=coeffs.dtype)
    mag_weights = F.softplus(entropy.hybrid_mag_group_weights).to(device=coeffs.device, dtype=coeffs.dtype)
    occ_gate = F.softplus(
        entropy.hybrid_occ_gate_bias.to(device=coeffs.device, dtype=coeffs.dtype)
        + entropy.hybrid_occ_gate_slope.to(device=coeffs.device, dtype=coeffs.dtype) * log_qstep
    )[0]
    tail_gate = F.softplus(
        entropy.hybrid_tail_gate_bias.to(device=coeffs.device, dtype=coeffs.dtype)
        + entropy.hybrid_tail_gate_slope.to(device=coeffs.device, dtype=coeffs.dtype) * log_qstep
    )[0]
    mag_gate = F.softplus(
        entropy.hybrid_mag_gate_bias.to(device=coeffs.device, dtype=coeffs.dtype)
        + entropy.hybrid_mag_gate_slope.to(device=coeffs.device, dtype=coeffs.dtype) * log_qstep
    )[0]

    out = torch.zeros_like(coeffs[:, 0, :, :])
    for group in range(group_count):
        mask = group_index == group
        group_nz = nz[:, mask, :, :].mean(dim=1)
        group_ge2 = ge2[:, mask, :, :].mean(dim=1)
        group_mag = mag[:, mask, :, :].mean(dim=1)
        out = out + occ_gate * occ_weights[group] * group_nz
        out = out + tail_gate * tail_weights[group] * group_ge2
        out = out + mag_gate * mag_weights[group] * group_mag
    return out[0]


def _sign_stats(delta: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    vals = delta[mask]
    n = int(vals.size)
    if n == 0:
        return {"count": 0, "pos_frac": 0.0, "neg_frac": 0.0, "zero_frac": 0.0, "mean_delta": 0.0}
    return {
        "count": n,
        "pos_frac": float((vals > 0).sum()) / float(n),
        "neg_frac": float((vals < 0).sum()) / float(n),
        "zero_frac": float((vals == 0).sum()) / float(n),
        "mean_delta": float(vals.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Surrogate local-sign accounting on edited hotspot blocks.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dpp-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sequences", type=str, nargs="*", default=None)
    parser.add_argument("--num-frames", type=int, default=3)
    parser.add_argument("--qps", type=int, nargs="+", default=[18, 34])
    parser.add_argument("--yuv-limited-range", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted_sequences = set(args.sequences or [])
    device = torch.device(args.device)

    codec = VirtualCodec(block_size=8, block_sizes=(8,)).to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    if "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)
    codec.entropy.requires_grad_(False)

    rows: list[dict[str, object]] = []
    args.work_dir.mkdir(parents=True, exist_ok=True)

    for seq in payload.get("sequences", []):
        seq_name = str(seq.get("name", Path(seq["path"]).stem))
        if wanted_sequences and seq_name not in wanted_sequences:
            continue
        src_yuv = Path(seq["path"])
        dpp_yuv = args.dpp_dir / f"{seq_name}_dpp.yuv"
        width = int(seq["width"])
        height = int(seq["height"])
        num_frames = resolve_num_frames(src_yuv, width, height, args.num_frames)

        for qp in args.qps:
            prev_src_y = None
            prev_dpp_y = None
            accum: dict[str, list[float]] = {}
            for hotspot in ("residual", "qhf"):
                for cond in ("costly_any", "costly_residual", "costly_satd", "costly_qhf"):
                    for key in ("factorized", "structured", "q_nonzero", "q_ge2", "q_hf_ge2"):
                        for name in ("count", "pos_frac", "neg_frac", "zero_frac", "mean_delta"):
                            accum[f"{hotspot}_{cond}_{key}_{name}"] = []

            with torch.no_grad():
                for frame_idx in range(num_frames):
                    src_y_u8 = _read_y_u8(src_yuv, width=width, height=height, frame_idx=frame_idx)
                    dpp_y_u8 = _read_y_u8(dpp_yuv, width=width, height=height, frame_idx=frame_idx)
                    edited_4x4 = _block_any(src_y_u8 != dpp_y_u8, block_size=4)
                    edited_count = int(edited_4x4.sum())
                    if edited_count <= 0:
                        continue

                    src_y = _read_y_float(
                        src_yuv,
                        width=width,
                        height=height,
                        frame_idx=frame_idx,
                        yuv_limited_range=bool(args.yuv_limited_range),
                        device=device,
                    )
                    dpp_y = _read_y_float(
                        dpp_yuv,
                        width=width,
                        height=height,
                        frame_idx=frame_idx,
                        yuv_limited_range=bool(args.yuv_limited_range),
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

                    src_factorized = _factorized_bits_block_map(codec, src_out.transform.quantized_subbands)
                    dpp_factorized = _factorized_bits_block_map(codec, dpp_out.transform.quantized_subbands)
                    src_structured = _structured_block_map(codec, src_out.transform.quantized_subbands, src_out.transform.qstep)
                    dpp_structured = _structured_block_map(codec, dpp_out.transform.quantized_subbands, dpp_out.transform.qstep)

                    delta = {
                        "factorized": (dpp_factorized - src_factorized).detach().cpu().numpy(),
                        "structured": (dpp_structured - src_structured).detach().cpu().numpy(),
                        "q_nonzero": (dpp_maps["q_nonzero"] - src_maps["q_nonzero"]).detach().cpu().numpy(),
                        "q_ge2": (dpp_maps["q_ge2"] - src_maps["q_ge2"]).detach().cpu().numpy(),
                        "q_hf_ge2": (dpp_maps["q_hf_ge2"] - src_maps["q_hf_ge2"]).detach().cpu().numpy(),
                        "residual_abs": (dpp_maps["residual_abs"] - src_maps["residual_abs"]).detach().cpu().numpy(),
                        "satd": (dpp_maps["satd"] - src_maps["satd"]).detach().cpu().numpy(),
                        "qhf_abs": (dpp_maps["qhf_abs"] - src_maps["qhf_abs"]).detach().cpu().numpy(),
                    }

                    residual_hot = _topk_mask(src_maps["residual_abs"], edited_count)
                    qhf_hot = _topk_mask(src_maps["qhf_abs"], edited_count)
                    hotspot_masks = {
                        "residual": edited_4x4 & residual_hot,
                        "qhf": edited_4x4 & qhf_hot,
                    }
                    cond_masks = {
                        "costly_any": (delta["residual_abs"] > 0) | (delta["satd"] > 0) | (delta["qhf_abs"] > 0),
                        "costly_residual": delta["residual_abs"] > 0,
                        "costly_satd": delta["satd"] > 0,
                        "costly_qhf": delta["qhf_abs"] > 0,
                    }

                    for hotspot_name, hotspot_mask in hotspot_masks.items():
                        for cond_name, costly_mask in cond_masks.items():
                            mask = hotspot_mask & costly_mask
                            for key in ("factorized", "structured", "q_nonzero", "q_ge2", "q_hf_ge2"):
                                stats = _sign_stats(delta[key], mask)
                                for stat_name, value in stats.items():
                                    accum[f"{hotspot_name}_{cond_name}_{key}_{stat_name}"].append(float(value))

            row: dict[str, object] = {
                "sequence": seq_name,
                "qp": int(qp),
            }
            for key, values in accum.items():
                row[f"{key}_mean"] = float(np.mean(values)) if values else 0.0
            rows.append(row)

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "dpp_dir": str(args.dpp_dir),
        "rows": rows,
    }
    out_json = args.work_dir / "surrogate_local_sign.summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
