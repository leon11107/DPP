from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_external_motion_injection import (
    _codec_stats_for_residual,
    _predict_from_block_field,
    _predict_from_block_field_bilinear,
)
from eval_x264_vc_motion_alignment import (
    _angular_error_map,
    _epe_map,
    _field_roughness,
    _field_stats,
    _vc_motion_fields,
    _vector_corr,
)


@dataclass
class SyntheticCase:
    category: str
    name: str
    prev: torch.Tensor
    cur: torch.Tensor
    gt_field_xy: np.ndarray
    valid_mask: np.ndarray | None = None
    notes: str = ""


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)


def _mesh(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    return ys, xs


def _make_checkerboard(h: int, w: int, tile: int = 8) -> np.ndarray:
    yy, xx = np.indices((h, w))
    return (((yy // tile) + (xx // tile)) % 2).astype(np.float32)


def _make_blobs(h: int, w: int) -> np.ndarray:
    ys, xs = _mesh(h, w)
    base = np.zeros((h, w), dtype=np.float32)
    circles = [
        (-0.45, -0.35, 0.26, 0.85),
        (0.40, -0.10, 0.18, 0.65),
        (-0.10, 0.35, 0.22, 0.95),
        (0.48, 0.44, 0.14, 0.75),
    ]
    for cx, cy, r, amp in circles:
        dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
        base += amp * np.exp(-dist2 / (2.0 * r * r))
    base += 0.15 * _make_checkerboard(h, w, tile=16)
    return np.clip(base, 0.0, 1.0)


def _make_gradient(h: int, w: int) -> np.ndarray:
    ys, xs = _mesh(h, w)
    grad = 0.5 + 0.25 * xs + 0.15 * ys
    return np.clip(grad, 0.0, 1.0)


def _make_stripes(h: int, w: int, period: int = 8, orientation: str = "vertical") -> np.ndarray:
    yy, xx = np.indices((h, w))
    coord = xx if orientation == "vertical" else yy
    return (0.5 + 0.5 * np.sign(np.sin(2.0 * math.pi * coord / period))).astype(np.float32)


def _make_noise_texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(loc=0.5, scale=0.18, size=(h, w)).astype(np.float32)
    yy, xx = np.indices((h, w))
    arr += 0.08 * np.sin(xx / 3.7).astype(np.float32)
    arr += 0.06 * np.cos(yy / 4.9).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def _translate_integer(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = frame.shape
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    src_y = np.clip(ys + dy, 0, h - 1)
    src_x = np.clip(xs + dx, 0, w - 1)
    return frame[src_y, src_x].astype(np.float32)


def _translate_bilinear(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    tensor = _to_tensor(frame)
    h, w = frame.shape
    field = np.zeros((h // 8, w // 8, 2), dtype=np.float32)
    field[..., 0] = dx
    field[..., 1] = dy
    warped = _predict_from_block_field_bilinear(tensor, field, block=8)
    return warped.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _constant_field_xy(h: int, w: int, block: int, dx: float, dy: float) -> np.ndarray:
    gh = h // block
    gw = w // block
    field = np.zeros((gh, gw, 2), dtype=np.float32)
    field[..., 0] = dx
    field[..., 1] = dy
    return field


def _piecewise_case(h: int, w: int, block: int) -> SyntheticCase:
    prev = _make_blobs(h, w)
    gh = h // block
    gw = w // block
    gt_field = np.zeros((gh, gw, 2), dtype=np.float32)
    gt_field[:, gw // 2 :, 0] = 4.0
    gt_field[:, gw // 2 :, 1] = -2.0
    cur = _predict_from_block_field(_to_tensor(prev), gt_field.astype(np.int32), block).squeeze().numpy()
    return SyntheticCase(
        category="piecewise_translation",
        name="left_static_right_shift",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=gt_field,
        notes="Left half zero MV; right half constant integer shift.",
    )


def _quadrant_case(h: int, w: int, block: int) -> SyntheticCase:
    prev = _make_blobs(h, w)
    gh = h // block
    gw = w // block
    gt_field = np.zeros((gh, gw, 2), dtype=np.float32)
    gt_field[: gh // 2, : gw // 2] = np.array([0.0, 0.0], dtype=np.float32)
    gt_field[: gh // 2, gw // 2 :] = np.array([4.0, 0.0], dtype=np.float32)
    gt_field[gh // 2 :, : gw // 2] = np.array([0.0, -4.0], dtype=np.float32)
    gt_field[gh // 2 :, gw // 2 :] = np.array([4.0, -4.0], dtype=np.float32)
    cur = _predict_from_block_field(_to_tensor(prev), gt_field.astype(np.int32), block).squeeze().numpy()
    return SyntheticCase(
        category="piecewise_translation",
        name="quadrant_offsets",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=gt_field,
        notes="Four quadrant-wise integer motions.",
    )


def _moving_foreground_case(h: int, w: int, block: int) -> SyntheticCase:
    bg = _make_gradient(h, w) * 0.45
    prev = bg.copy()
    cur = bg.copy()
    obj_size = 32
    x0_prev, y0_prev = 24, 40
    dx, dy = 16, -8
    x0_cur, y0_cur = x0_prev - dx, y0_prev - dy
    prev[y0_prev : y0_prev + obj_size, x0_prev : x0_prev + obj_size] = 0.92
    cur[y0_cur : y0_cur + obj_size, x0_cur : x0_cur + obj_size] = 0.92
    gh = h // block
    gw = w // block
    gt_field = np.zeros((gh, gw, 2), dtype=np.float32)
    valid = np.ones((gh, gw), dtype=bool)
    gx0_cur = x0_cur // block
    gy0_cur = y0_cur // block
    gs = obj_size // block
    gt_field[gy0_cur : gy0_cur + gs, gx0_cur : gx0_cur + gs, 0] = dx
    gt_field[gy0_cur : gy0_cur + gs, gx0_cur : gx0_cur + gs, 1] = dy
    gx0_prev = x0_prev // block
    gy0_prev = y0_prev // block
    valid[gy0_prev : gy0_prev + gs, gx0_prev : gx0_prev + gs] = False
    return SyntheticCase(
        category="moving_foreground_static_background",
        name="moving_square_on_static_bg",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=gt_field,
        valid_mask=valid,
        notes="Background should stay near zero; only moving square should carry non-zero MV.",
    )


def _aperture_case(h: int, w: int, block: int) -> SyntheticCase:
    edge = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.indices((h, w))
    edge[(xx - yy) > 0] = 0.85
    edge[(xx - yy) > 10] = 0.25
    stripes = 0.25 * _make_stripes(h, w, period=12, orientation="vertical")
    prev = np.clip(edge + stripes, 0.0, 1.0)
    dx, dy = 0.0, 4.0
    cur = _translate_integer(prev, dx=int(dx), dy=int(dy))
    return SyntheticCase(
        category="motion_boundary_aperture",
        name="diagonal_edge_plus_vertical_stripes",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=_constant_field_xy(h, w, block, dx=dx, dy=dy),
        notes="Aperture-style ambiguity; SATD should help keep field coherent.",
    )


def _occlusion_case(h: int, w: int, block: int) -> SyntheticCase:
    bg = _make_checkerboard(h, w, tile=16) * 0.35 + _make_gradient(h, w) * 0.3
    prev = bg.copy()
    cur = bg.copy()
    obj_size = 40
    x0_prev, y0_prev = 32, 40
    dx, dy = 16, 0
    x0_cur, y0_cur = x0_prev - dx, y0_prev - dy
    prev[y0_prev : y0_prev + obj_size, x0_prev : x0_prev + obj_size] = 0.95
    cur[y0_cur : y0_cur + obj_size, x0_cur : x0_cur + obj_size] = 0.95
    gh = h // block
    gw = w // block
    gt_field = np.zeros((gh, gw, 2), dtype=np.float32)
    valid = np.ones((gh, gw), dtype=bool)
    gs = obj_size // block
    gx0_cur = x0_cur // block
    gy0_cur = y0_cur // block
    gt_field[gy0_cur : gy0_cur + gs, gx0_cur : gx0_cur + gs, 0] = dx
    gt_field[gy0_cur : gy0_cur + gs, gx0_cur : gx0_cur + gs, 1] = dy
    gx0_prev = x0_prev // block
    gy0_prev = y0_prev // block
    valid[gy0_prev : gy0_prev + gs, gx0_prev : gx0_prev + gs] = False
    return SyntheticCase(
        category="occlusion_disocclusion",
        name="moving_square_reveals_checker_bg",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=gt_field,
        valid_mask=valid,
        notes="Disoccluded region ignored; residual should localize near uncovered zone.",
    )


def _static_black_case(h: int, w: int, block: int) -> SyntheticCase:
    frame = np.zeros((h, w), dtype=np.float32)
    return SyntheticCase(
        category="static_flat",
        name="all_black",
        prev=_to_tensor(frame),
        cur=_to_tensor(frame.copy()),
        gt_field_xy=_constant_field_xy(h, w, block, dx=0.0, dy=0.0),
        notes="Zero-motion tie-break sanity check.",
    )


def _static_gray_case(h: int, w: int, block: int) -> SyntheticCase:
    frame = np.full((h, w), 0.5, dtype=np.float32)
    return SyntheticCase(
        category="static_flat",
        name="all_gray",
        prev=_to_tensor(frame),
        cur=_to_tensor(frame.copy()),
        gt_field_xy=_constant_field_xy(h, w, block, dx=0.0, dy=0.0),
        notes="Flat identical frame should prefer zero MV.",
    )


def _static_gradient_case(h: int, w: int, block: int) -> SyntheticCase:
    frame = _make_gradient(h, w)
    return SyntheticCase(
        category="static_flat",
        name="static_gradient",
        prev=_to_tensor(frame),
        cur=_to_tensor(frame.copy()),
        gt_field_xy=_constant_field_xy(h, w, block, dx=0.0, dy=0.0),
        notes="Smooth static gradient checks zero preference without full ambiguity.",
    )


def _global_integer_case(h: int, w: int, block: int) -> SyntheticCase:
    prev = _make_blobs(h, w)
    dx, dy = 4.0, -3.0
    cur = _translate_integer(prev, dx=int(dx), dy=int(dy))
    return SyntheticCase(
        category="global_integer_translation",
        name="blobs_shift_4_-3",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=_constant_field_xy(h, w, block, dx=dx, dy=dy),
        notes="Clean integer translation with textured non-periodic content.",
    )


def _global_subpel_case(h: int, w: int, block: int) -> SyntheticCase:
    prev = _make_blobs(h, w)
    dx, dy = 1.5, -0.5
    cur = _translate_bilinear(prev, dx=dx, dy=dy)
    return SyntheticCase(
        category="global_subpel_translation",
        name="blobs_shift_1p5_-0p5",
        prev=_to_tensor(prev),
        cur=_to_tensor(cur),
        gt_field_xy=_constant_field_xy(h, w, block, dx=dx, dy=dy),
        notes="Subpel translation should benefit from subpel refinement.",
    )


def _texture_false_motion_case(h: int, w: int, block: int) -> SyntheticCase:
    frame = _make_noise_texture(h, w, seed=42)
    return SyntheticCase(
        category="texture_only_false_motion",
        name="static_noise_texture",
        prev=_to_tensor(frame),
        cur=_to_tensor(frame.copy()),
        gt_field_xy=_constant_field_xy(h, w, block, dx=0.0, dy=0.0),
        notes="Static high-frequency texture should still prefer zero motion.",
    )


def _masked_mean(arr: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is None:
        return float(np.mean(arr))
    vals = arr[mask]
    return float(np.mean(vals)) if vals.size > 0 else float("nan")


def _apply_mask_to_field(field: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return field
    out = field.copy()
    out[~mask] = np.nan
    return out


def _vector_corr_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None) -> float | None:
    if mask is None:
        return _vector_corr(a, b)
    aa = a[mask]
    bb = b[mask]
    if aa.size == 0 or bb.size == 0:
        return None
    aa = aa.reshape(-1)
    bb = bb.reshape(-1)
    if np.allclose(aa, aa[0]) or np.allclose(bb, bb[0]):
        return None
    rank_a = aa.tolist()
    rank_b = bb.tolist()
    from eval_virtual_codec_dpp_local_direction import _safe_spearman

    rho = _safe_spearman(rank_a, rank_b)
    return None if rho is None else float(rho)


def _field_stats_masked(field: np.ndarray, mask: np.ndarray | None) -> dict[str, float]:
    mv_l1 = np.abs(field).sum(axis=2)
    if mask is not None:
        mv_l1 = mv_l1[mask]
    return {
        "mv_l1_mean": float(np.mean(mv_l1)),
        "zero_frac": float(np.mean(mv_l1 < 0.5)),
    }


def _roughness_masked(field: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is None:
        return _field_roughness(field)
    vals = []
    if field.shape[1] > 1:
        valid = mask[:, 1:] & mask[:, :-1]
        if np.any(valid):
            vals.append(np.mean(np.abs(field[:, 1:, :] - field[:, :-1, :])[valid]))
    if field.shape[0] > 1:
        valid = mask[1:, :] & mask[:-1, :]
        if np.any(valid):
            vals.append(np.mean(np.abs(field[1:, :, :] - field[:-1, :, :])[valid]))
    return float(np.mean(vals)) if vals else 0.0


def _evaluate_case(
    case: SyntheticCase,
    codec: VirtualCodec,
    qp: int,
    block: int,
) -> dict[str, object]:
    device = codec.motion.offsets.device
    prev = case.prev.to(device)
    cur = case.cur.to(device)
    with torch.no_grad():
        exp_field, best_field, info = _vc_motion_fields(codec, cur, prev)
        motion_out = codec.motion.forward_inter(cur, prev)
        stats = _codec_stats_for_residual(codec, predicted=motion_out.predicted, current=cur, qp=qp)

    gt = case.gt_field_xy.astype(np.float32)
    mask = case.valid_mask
    epe = _epe_map(exp_field, gt)
    ang, valid_ang = _angular_error_map(exp_field, gt)
    vc_stats = _field_stats_masked(exp_field, mask)
    gt_stats = _field_stats_masked(gt, mask)
    row = {
        "category": case.category,
        "case": case.name,
        "field_rho": _vector_corr_masked(exp_field, gt, mask),
        "best_field_rho": _vector_corr_masked(best_field, gt, mask),
        "field_mae": _masked_mean(np.abs(exp_field - gt).mean(axis=2), mask),
        "best_field_mae": _masked_mean(np.abs(best_field - gt).mean(axis=2), mask),
        "epe_mean": _masked_mean(epe, mask),
        "angular_deg_mean": _masked_mean(np.degrees(ang), mask & valid_ang if mask is not None else valid_ang),
        "vc_zero_frac": vc_stats["zero_frac"],
        "gt_zero_frac": gt_stats["zero_frac"],
        "zero_gap": abs(vc_stats["zero_frac"] - gt_stats["zero_frac"]),
        "vc_mv_l1_mean": vc_stats["mv_l1_mean"],
        "gt_mv_l1_mean": gt_stats["mv_l1_mean"],
        "vc_roughness": _roughness_masked(exp_field, mask),
        "gt_roughness": _roughness_masked(gt, mask),
        "roughness_gap": abs(_roughness_masked(exp_field, mask) - _roughness_masked(gt, mask)),
        "residual_abs_mean": float(stats["residual_abs_mean"]),
        "q_hf_abs_mean": float(stats["q_hf_abs_mean"]),
        "coeff_abs_mean": float(stats["coeff_abs_mean"]),
        "mean_max_prob": float(info["mean_max_prob"]),
        "effective_support": float(info["effective_support"]),
        "valid_frac": 1.0 if mask is None else float(mask.mean()),
        "notes": case.notes,
    }
    return row


def _save_case_visual(
    case: SyntheticCase,
    row: dict[str, object],
    codec: VirtualCodec,
    out_path: Path,
) -> None:
    device = codec.motion.offsets.device
    prev = case.prev.to(device)
    cur = case.cur.to(device)
    with torch.no_grad():
        exp_field, _best_field, _info = _vc_motion_fields(codec, cur, prev)
    gt = case.gt_field_xy
    epe = _epe_map(exp_field, gt)
    diff = exp_field - gt
    image_prev = case.prev.squeeze().cpu().numpy()
    image_cur = case.cur.squeeze().cpu().numpy()
    gh, gw = gt.shape[:2]
    ys = np.arange(gh) * codec.motion.block_size + codec.motion.block_size / 2.0
    xs = np.arange(gw) * codec.motion.block_size + codec.motion.block_size / 2.0
    xx, yy = np.meshgrid(xs, ys)
    stride = max(1, int(round(max(gh, gw) / 24.0)))
    sl = (slice(None, None, stride), slice(None, None, stride))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    fig.suptitle(f"{case.category} / {case.name}")

    ax = axes[0, 0]
    ax.imshow(image_prev, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title("Prev")
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(image_cur, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title("Cur")
    ax.axis("off")

    ax = axes[0, 2]
    ax.imshow(image_cur, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(xx[sl], yy[sl], gt[..., 0][sl], gt[..., 1][sl], color="tab:green", angles="xy", scale_units="xy", scale=1.0, width=0.002)
    ax.set_title("GT field")
    ax.axis("off")

    ax = axes[1, 0]
    ax.imshow(image_cur, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(xx[sl], yy[sl], exp_field[..., 0][sl], exp_field[..., 1][sl], color="tab:blue", angles="xy", scale_units="xy", scale=1.0, width=0.002)
    ax.set_title("VC field")
    ax.axis("off")

    ax = axes[1, 1]
    im = ax.imshow(epe, cmap="inferno")
    ax.set_title(f"EPE\nfield_rho={row['field_rho']}")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 2]
    im = ax.imshow(np.linalg.norm(diff, axis=2), cmap="magma")
    ax.set_title(f"Field diff\nzero_gap={float(row['zero_gap']):.3f}")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _build_cases(h: int, w: int, block: int) -> list[SyntheticCase]:
    return [
        _static_black_case(h, w, block),
        _static_gray_case(h, w, block),
        _static_gradient_case(h, w, block),
        _global_integer_case(h, w, block),
        _global_subpel_case(h, w, block),
        _piecewise_case(h, w, block),
        _quadrant_case(h, w, block),
        _moving_foreground_case(h, w, block),
        _aperture_case(h, w, block),
        _occlusion_case(h, w, block),
        _texture_false_motion_case(h, w, block),
    ]


def _codec_from_mode(mode: str, device: torch.device, block: int) -> VirtualCodec:
    kwargs: dict[str, object] = {"block_size": block, "block_sizes": (block,)}
    if mode == "current_default":
        pass
    elif mode == "l1_integer":
        kwargs.update({"motion_cost_mode": "l1", "motion_inter_subpel_refine": False})
    elif mode == "satd_integer":
        kwargs.update({"motion_cost_mode": "satd", "motion_inter_subpel_refine": False})
    elif mode == "satd_subpel":
        kwargs.update({"motion_cost_mode": "satd", "motion_inter_subpel_refine": True})
    else:
        raise ValueError(f"unsupported mode={mode}")
    return VirtualCodec(**kwargs).to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic motion validation suite across 8 pattern classes.")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/motion_synthetic_suite"))
    parser.add_argument("--output-prefix", type=str, default="motion_synth_v1")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cases = _build_cases(args.height, args.width, args.block_size)

    modes = ["current_default", "l1_integer", "satd_integer", "satd_subpel"]
    rows: list[dict[str, object]] = []
    category_summary: dict[str, dict[str, object]] = {}

    codecs = {mode: _codec_from_mode(mode, device=device, block=args.block_size) for mode in modes}

    for case in cases:
        case_rows = []
        for mode in modes:
            row = _evaluate_case(case, codecs[mode], qp=args.qp, block=args.block_size)
            row["mode"] = mode
            rows.append(row)
            case_rows.append(row)
            if args.visualize and mode == "current_default":
                _save_case_visual(
                    case=case,
                    row=row,
                    codec=codecs[mode],
                    out_path=args.work_dir / "visuals" / f"{case.category}__{case.name}.png",
                )
        category_summary.setdefault(case.category, {"cases": []})["cases"].append(case_rows)

    category_out: dict[str, object] = {}
    for category, payload in category_summary.items():
        case_rows_nested = payload["cases"]
        mode_out: dict[str, object] = {}
        for mode in modes:
            flat = [row for case_rows in case_rows_nested for row in case_rows if row["mode"] == mode]
            mode_out[mode] = {
                "field_rho_mean": float(np.nanmean([float(r["field_rho"]) for r in flat if r["field_rho"] is not None])),
                "field_mae_mean": float(np.mean([float(r["field_mae"]) for r in flat])),
                "epe_mean": float(np.mean([float(r["epe_mean"]) for r in flat])),
                "angular_deg_mean": float(np.nanmean([float(r["angular_deg_mean"]) for r in flat if not math.isnan(float(r["angular_deg_mean"]))])),
                "zero_gap_mean": float(np.mean([float(r["zero_gap"]) for r in flat])),
                "roughness_gap_mean": float(np.mean([float(r["roughness_gap"]) for r in flat])),
                "residual_abs_mean": float(np.mean([float(r["residual_abs_mean"]) for r in flat])),
                "q_hf_abs_mean": float(np.mean([float(r["q_hf_abs_mean"]) for r in flat])),
                "mean_max_prob": float(np.mean([float(r["mean_max_prob"]) for r in flat])),
                "effective_support": float(np.mean([float(r["effective_support"]) for r in flat])),
            }
        category_out[category] = mode_out

    summary = {
        "settings": {
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "height": int(args.height),
            "width": int(args.width),
            "block_size": int(args.block_size),
            "qp": int(args.qp),
        },
        "categories": category_out,
        "num_cases": len(cases),
        "case_names": [f"{c.category}:{c.name}" for c in cases],
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.cases.csv"
    with csv_path.open("w", newline="") as f:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
