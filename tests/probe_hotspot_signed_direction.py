from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dpp.virtual_codec.codec import VirtualCodec
from tests.eval_paper42_rd import resolve_num_frames


def _read_y_u8(path: Path, *, width: int, height: int, frame_idx: int) -> np.ndarray:
    y_size = width * height
    frame_bytes = y_size * 3 // 2
    with path.open("rb") as f:
        f.seek(frame_idx * frame_bytes)
        y_raw = f.read(y_size)
    if len(y_raw) != y_size:
        raise RuntimeError(f"short read: {path} frame={frame_idx}")
    return np.frombuffer(y_raw, dtype=np.uint8).copy().reshape(height, width)


def _read_y_float(
    path: Path,
    *,
    width: int,
    height: int,
    frame_idx: int,
    yuv_limited_range: bool,
    device: torch.device,
) -> torch.Tensor:
    y = (
        torch.from_numpy(_read_y_u8(path, width=width, height=height, frame_idx=frame_idx))
        .view(1, 1, height, width)
        .to(device=device, dtype=torch.float32)
        / 255.0
    )
    if yuv_limited_range:
        y = ((y * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0)
    return y


def _block_any(mask_u8: np.ndarray, block_size: int) -> np.ndarray:
    t = torch.from_numpy(mask_u8.astype(np.float32)).view(1, 1, *mask_u8.shape)
    pooled = F.max_pool2d(t, kernel_size=block_size, stride=block_size)
    return pooled[0, 0].numpy() > 0.0


def _hadamard4(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    )


def _satd_block_map(residual: torch.Tensor, block_size: int = 4) -> torch.Tensor:
    b, c, h, w = residual.shape
    gh, gw = h // block_size, w // block_size
    blocks = residual[:, :, : gh * block_size, : gw * block_size].reshape(
        b, c, gh, block_size, gw, block_size
    )
    blocks = blocks.permute(0, 1, 2, 4, 3, 5).reshape(-1, block_size, block_size)
    h4 = _hadamard4(device=residual.device, dtype=residual.dtype)
    transformed = torch.matmul(torch.matmul(h4, blocks), h4.t())
    satd = transformed.abs().mean(dim=(1, 2))
    return satd.view(b, c, gh, gw).mean(dim=1)[0]


def _codec_block_maps(codec_out) -> dict[str, torch.Tensor]:
    residual_abs = F.avg_pool2d(codec_out.motion.residual.detach().abs(), kernel_size=4, stride=4)[0, 0]
    satd = _satd_block_map(codec_out.motion.residual.detach(), block_size=4)
    q_abs = codec_out.transform.quantized_subbands.detach().abs()
    hf_abs = q_abs[:, 1:, :, :]
    return {
        "q_nonzero": (q_abs > 0).float().mean(dim=1)[0],
        "q_ge2": (q_abs >= 2).float().mean(dim=1)[0],
        "q_hf_nonzero": (hf_abs > 0).float().mean(dim=1)[0],
        "q_hf_ge2": (hf_abs >= 2).float().mean(dim=1)[0],
        "qhf_abs": hf_abs.mean(dim=1)[0],
        "residual_abs": residual_abs,
        "satd": satd,
    }


def _topk_mask(score_map: torch.Tensor, k: int) -> np.ndarray:
    flat = score_map.detach().cpu().numpy().reshape(-1)
    total = int(flat.size)
    if total == 0:
        return np.zeros_like(flat, dtype=bool).reshape(score_map.shape)
    k = max(1, min(int(k), total))
    idx = np.argpartition(flat, -k)[-k:]
    mask = np.zeros(total, dtype=bool)
    mask[idx] = True
    return mask.reshape(score_map.shape)


def _direction_stats(delta: np.ndarray) -> dict[str, float]:
    total = int(delta.size)
    if total == 0:
        return {
            "count": 0,
            "neg_frac": 0.0,
            "pos_frac": 0.0,
            "zero_frac": 0.0,
            "mean_delta": 0.0,
        }
    neg = float((delta < 0).sum()) / float(total)
    pos = float((delta > 0).sum()) / float(total)
    zero = float((delta == 0).sum()) / float(total)
    return {
        "count": total,
        "neg_frac": neg,
        "pos_frac": pos,
        "zero_frac": zero,
        "mean_delta": float(delta.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hotspot signed-direction probe on edited transform blocks.")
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
            accum: dict[str, list[float]] = {
                "edited_block_frac": [],
            }
            stat_keys = ["q_nonzero", "q_ge2", "q_hf_nonzero", "q_hf_ge2", "qhf_abs", "residual_abs", "satd"]
            for hotspot in ("residual", "qhf"):
                for key in stat_keys:
                    for name in ("neg_frac", "pos_frac", "zero_frac", "mean_delta", "count"):
                        accum[f"{hotspot}_{key}_{name}"] = []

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

                    residual_hot = _topk_mask(src_maps["residual_abs"], edited_count)
                    qhf_hot = _topk_mask(src_maps["qhf_abs"], edited_count)
                    hotspot_masks = {
                        "residual": edited_4x4 & residual_hot,
                        "qhf": edited_4x4 & qhf_hot,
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
                                accum[f"{hotspot_name}_{key}_{name}"].append(float(value))

            row: dict[str, object] = {
                "sequence": seq_name,
                "qp": int(qp),
                "edited_block_frac_mean": float(np.mean(accum["edited_block_frac"])) if accum["edited_block_frac"] else 0.0,
            }
            for key, values in accum.items():
                if key == "edited_block_frac":
                    continue
                row[f"{key}_mean"] = float(np.mean(values)) if values else 0.0
            rows.append(row)

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "dpp_dir": str(args.dpp_dir),
        "rows": rows,
    }
    out_json = args.work_dir / "hotspot_signed_direction.summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
