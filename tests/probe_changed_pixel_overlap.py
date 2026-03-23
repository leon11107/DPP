from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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


def _upsample_block_map(block_map: torch.Tensor, block_size: int, height: int, width: int) -> torch.Tensor:
    return (
        block_map.repeat_interleave(block_size, dim=-2)
        .repeat_interleave(block_size, dim=-1)[..., :height, :width]
    )


def _motion_boundary_map(expected_field: torch.Tensor, block_size: int, height: int, width: int) -> torch.Tensor:
    field = expected_field[0].detach()  # [gh, gw, 2], (dy, dx)
    gh, gw, _ = field.shape
    rough = torch.zeros((gh, gw), device=field.device, dtype=field.dtype)
    count = torch.zeros((gh, gw), device=field.device, dtype=field.dtype)
    if gh > 1:
        dv = (field[1:, :, :] - field[:-1, :, :]).abs().sum(dim=-1)
        rough[:-1, :] += dv
        rough[1:, :] += dv
        count[:-1, :] += 1.0
        count[1:, :] += 1.0
    if gw > 1:
        dh = (field[:, 1:, :] - field[:, :-1, :]).abs().sum(dim=-1)
        rough[:, :-1] += dh
        rough[:, 1:] += dh
        count[:, :-1] += 1.0
        count[:, 1:] += 1.0
    rough = rough / count.clamp_min(1.0)
    return _upsample_block_map(rough.view(1, 1, gh, gw), block_size=block_size, height=height, width=width)[0, 0]


def _topk_overlap(mask: np.ndarray, score_map: np.ndarray) -> tuple[float, float]:
    changed = mask.reshape(-1).astype(bool)
    changed_count = int(changed.sum())
    total = int(changed.size)
    if changed_count <= 0:
        return 0.0, 0.0
    flat = score_map.reshape(-1)
    top_idx = np.argpartition(flat, -changed_count)[-changed_count:]
    top_mask = np.zeros(total, dtype=bool)
    top_mask[top_idx] = True
    overlap = float((changed & top_mask).sum()) / float(changed_count)
    changed_frac = float(changed_count) / float(total)
    enrichment = overlap / max(changed_frac, 1e-12)
    return overlap, enrichment


def _mean_enrichment(mask: np.ndarray, score_map: np.ndarray) -> float:
    changed = mask.astype(bool)
    if not changed.any():
        return 0.0
    changed_mean = float(score_map[changed].mean())
    all_mean = float(score_map.mean())
    return changed_mean / max(all_mean, 1e-12)


def _save_map(path: Path, array: np.ndarray) -> None:
    arr = array.astype(np.float32)
    arr = arr - float(arr.min())
    denom = max(float(arr.max()), 1e-8)
    arr = arr / denom
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="L").save(path)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure overlap between changed pixels and codec hotspot maps.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dpp-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/probe_changed_pixel_overlap"))
    parser.add_argument("--sequences", type=str, nargs="*", default=None)
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 26, 34, 42])
    parser.add_argument("--yuv-limited-range", action="store_true")
    parser.add_argument("--save-visuals", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted_sequences = set(args.sequences or [])
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    codec = VirtualCodec(block_size=8, block_sizes=(8,)).to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    if "entropy" in state:
        codec.entropy.load_state_dict(state["entropy"], strict=False)
    codec.entropy.requires_grad_(False)

    rows: list[dict[str, object]] = []
    visuals_dir = args.work_dir / "visuals"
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
        prev_dpp_y = None
        for crf in args.crfs:
            changed_pixels = 0
            total_pixels = 0
            residual_overlap_sum = 0.0
            residual_enrich_sum = 0.0
            residual_mean_enrich_sum = 0.0
            qhf_overlap_sum = 0.0
            qhf_enrich_sum = 0.0
            qhf_mean_enrich_sum = 0.0
            motion_overlap_sum = 0.0
            motion_enrich_sum = 0.0
            motion_mean_enrich_sum = 0.0
            active_frames = 0
            best_frame = None
            best_changed = -1

            prev_dpp_y = None
            with torch.no_grad():
                for frame_idx in range(num_frames):
                    src_y_u8 = _read_y_u8(src_yuv, width=width, height=height, frame_idx=frame_idx)
                    dpp_y_u8 = _read_y_u8(dpp_yuv, width=width, height=height, frame_idx=frame_idx)
                    changed_mask = src_y_u8 != dpp_y_u8
                    changed_count = int(changed_mask.sum())
                    total = int(changed_mask.size)
                    changed_pixels += changed_count
                    total_pixels += total

                    cur_dpp_y = _read_y_float(
                        dpp_yuv,
                        width=width,
                        height=height,
                        frame_idx=frame_idx,
                        yuv_limited_range=bool(args.yuv_limited_range),
                        device=device,
                    )
                    if frame_idx == 0 or prev_dpp_y is None:
                        out = codec(cur_dpp_y, qp=int(crf), mode="intra", block_size=8)
                    else:
                        out = codec(cur_dpp_y, previous=prev_dpp_y, qp=int(crf), mode="inter", block_size=8)
                    prev_dpp_y = cur_dpp_y

                    residual_map = out.motion.residual.detach().abs()[0, 0].cpu().numpy()
                    qhf_block = out.transform.quantized_subbands.detach()[:, 1:, :, :].abs().mean(dim=1, keepdim=True)
                    qhf_map = _upsample_block_map(
                        qhf_block,
                        block_size=4,
                        height=height,
                        width=width,
                    )[0, 0].cpu().numpy()
                    if out.motion.expected_field is not None and frame_idx > 0:
                        motion_map = _motion_boundary_map(
                            out.motion.expected_field.detach(),
                            block_size=codec.motion.block_size,
                            height=height,
                            width=width,
                        ).cpu().numpy()
                    else:
                        motion_map = np.zeros((height, width), dtype=np.float32)

                    if changed_count > 0:
                        active_frames += 1
                        ro, re = _topk_overlap(changed_mask, residual_map)
                        qo, qe = _topk_overlap(changed_mask, qhf_map)
                        mo, me = _topk_overlap(changed_mask, motion_map)
                        residual_overlap_sum += ro
                        residual_enrich_sum += re
                        residual_mean_enrich_sum += _mean_enrichment(changed_mask, residual_map)
                        qhf_overlap_sum += qo
                        qhf_enrich_sum += qe
                        qhf_mean_enrich_sum += _mean_enrichment(changed_mask, qhf_map)
                        motion_overlap_sum += mo
                        motion_enrich_sum += me
                        motion_mean_enrich_sum += _mean_enrichment(changed_mask, motion_map)

                    if changed_count > best_changed:
                        best_changed = changed_count
                        best_frame = (
                            frame_idx,
                            changed_mask.copy(),
                            residual_map.copy(),
                            qhf_map.copy(),
                            motion_map.copy(),
                        )

            row = {
                "sequence": seq_name,
                "crf": int(crf),
                "changed_pixels": changed_pixels,
                "total_pixels": total_pixels,
                "changed_frac": changed_pixels / max(total_pixels, 1),
                "active_frames": active_frames,
                "residual_topk_overlap": residual_overlap_sum / max(active_frames, 1),
                "residual_topk_enrichment": residual_enrich_sum / max(active_frames, 1),
                "residual_mean_enrichment": residual_mean_enrich_sum / max(active_frames, 1),
                "qhf_topk_overlap": qhf_overlap_sum / max(active_frames, 1),
                "qhf_topk_enrichment": qhf_enrich_sum / max(active_frames, 1),
                "qhf_mean_enrichment": qhf_mean_enrich_sum / max(active_frames, 1),
                "motion_topk_overlap": motion_overlap_sum / max(active_frames, 1),
                "motion_topk_enrichment": motion_enrich_sum / max(active_frames, 1),
                "motion_mean_enrichment": motion_mean_enrich_sum / max(active_frames, 1),
            }
            rows.append(row)

            if args.save_visuals and best_frame is not None:
                frame_idx, changed_mask, residual_map, qhf_map, motion_map = best_frame
                seq_dir = visuals_dir / seq_name / f"crf{crf:02d}"
                _save_mask(seq_dir / f"frame{frame_idx:03d}_changed.png", changed_mask)
                _save_map(seq_dir / f"frame{frame_idx:03d}_residual.png", residual_map)
                _save_map(seq_dir / f"frame{frame_idx:03d}_qhf.png", qhf_map)
                _save_map(seq_dir / f"frame{frame_idx:03d}_motion_boundary.png", motion_map)

    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "dpp_dir": str(args.dpp_dir),
        "rows": rows,
    }
    out_json = args.work_dir / "changed_pixel_overlap.summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
