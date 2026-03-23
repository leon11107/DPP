from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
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
from dpp.virtual_codec.entropy import FactorizedEntropyModel
from eval_virtual_codec_correlation import _build_logger, _load_codec_from_checkpoint
from eval_virtual_codec_external_motion_injection import (
    _extract_x264_motion_vectors,
    _motion_vectors_to_grid,
    _predict_from_block_field_bilinear,
)


def _safe_spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    xr = np.argsort(np.argsort(x))
    yr = np.argsort(np.argsort(y))
    return float(np.corrcoef(xr, yr)[0, 1])


def _mean_abs_gap(values: list[float], targets: list[float]) -> float:
    arr_v = np.asarray(values, dtype=np.float64)
    arr_t = np.asarray(targets, dtype=np.float64)
    return float(np.mean(np.abs(arr_v - arr_t)))


def _mean_abs_log_gap(values: list[float], targets: list[float], eps: float = 1e-9) -> float:
    arr_v = np.asarray(values, dtype=np.float64)
    arr_t = np.asarray(targets, dtype=np.float64)
    return float(np.mean(np.abs(np.log(arr_v + eps) - np.log(arr_t + eps))))


def _pairwise_rank_accuracy(
    preds: list[float],
    targets: list[float],
    qps: list[int],
    *,
    eps: float = 1e-9,
) -> float:
    correct = 0
    total = 0
    for qp in sorted(set(qps)):
        idxs = [i for i, q in enumerate(qps) if q == qp]
        for i_pos in range(len(idxs)):
            i = idxs[i_pos]
            for j in idxs[i_pos + 1 :]:
                delta_t = float(targets[i]) - float(targets[j])
                if abs(delta_t) <= eps:
                    continue
                delta_p = float(preds[i]) - float(preds[j])
                correct += int(delta_t * delta_p > 0.0)
                total += 1
    if total == 0:
        return float("nan")
    return float(correct / total)


def _frame_size_420(width: int, height: int) -> int:
    return int(width * height * 3 // 2)


def _parse_fps_from_name(path: Path) -> int:
    m = re.search(r"_(\d+)p(\d+)", path.stem)
    if not m:
        raise ValueError(f"unable to parse fps from {path.name}")
    return int(m.group(2))


def _frame_count(path: Path, width: int, height: int) -> int:
    return int(path.stat().st_size // _frame_size_420(width, height))


def _read_frame_bytes(path: Path, frame_idx: int, width: int, height: int) -> bytes:
    frame_size = _frame_size_420(width, height)
    with path.open("rb") as f:
        f.seek(frame_idx * frame_size)
        data = f.read(frame_size)
    if len(data) != frame_size:
        raise RuntimeError(f"short read from {path} frame={frame_idx}")
    return data


def _load_y_tensor_from_frame_bytes(frame_bytes: bytes, width: int, height: int, *, limited_range: bool) -> torch.Tensor:
    y_size = width * height
    y = np.frombuffer(frame_bytes[:y_size], dtype=np.uint8).reshape(height, width).astype(np.float32)
    if limited_range:
        y = np.clip((y - 16.0) / 219.0, 0.0, 1.0)
    else:
        y = y / 255.0
    return torch.from_numpy(y).unsqueeze(0).unsqueeze(0)


def _choose_pair_indices(num_frames: int, count: int, *, start: int = 1, end: int | None = None) -> list[int]:
    if end is None:
        end = num_frames - 1
    start = max(1, int(start))
    end = min(int(end), num_frames - 1)
    if end < start:
        raise ValueError(f"invalid frame range start={start} end={end} for num_frames={num_frames}")
    if count <= 0:
        return []
    if count == 1:
        return [int(round((start + end) / 2))]
    vals = np.linspace(start, end, count)
    out = []
    for v in vals:
        idx = int(round(float(v)))
        if not out or idx != out[-1]:
            out.append(idx)
    return out


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _encode_pair_from_yuv_worker(
    *,
    yuv_path: str,
    width: int,
    height: int,
    fps: int,
    ref_idx: int,
    cur_idx: int,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    qp: int,
    preset: str,
    out_dir: str,
) -> tuple[str, str, int, int, int]:
    yuv = Path(yuv_path)
    out_base = f"{yuv.stem}_f{ref_idx:04d}_{cur_idx:04d}_qp{qp}"
    pair_yuv = Path(out_dir) / f"{out_base}.yuv"
    bitstream = Path(out_dir) / f"{out_base}.h264"
    frame_size = _frame_size_420(width, height)
    with yuv.open("rb") as f:
        f.seek(ref_idx * frame_size)
        ref_bytes = f.read(frame_size)
        f.seek(cur_idx * frame_size)
        cur_bytes = f.read(frame_size)
    if len(ref_bytes) != frame_size or len(cur_bytes) != frame_size:
        raise RuntimeError(f"short read while encoding {yuv.name} frames=({ref_idx},{cur_idx})")
    pair_yuv.write_bytes(ref_bytes + cur_bytes)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        str(pair_yuv),
        "-frames:v",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-qp",
        str(qp),
        "-g",
        "999",
        "-keyint_min",
        "999",
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-f",
        "h264",
        str(bitstream),
    ]
    _run(cmd)
    probe = subprocess.run(
        [
            ffprobe_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_size",
            "-of",
            "csv=p=0",
            str(bitstream),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    sizes = [int(line.strip().split(",")[0]) for line in probe.stdout.splitlines() if line.strip()]
    if len(sizes) < 2:
        raise RuntimeError(f"expected 2 frame sizes in {bitstream}, got {sizes}")
    try:
        pair_yuv.unlink()
    except FileNotFoundError:
        pass
    return str(yuv), str(bitstream), ref_idx, cur_idx, sizes[1]


@dataclass(slots=True)
class SampleSpec:
    split: str
    sequence: str
    yuv_path: Path
    fps: int
    ref_idx: int
    cur_idx: int
    qp: int


def _default_other_sequences() -> list[str]:
    return [
        "ducks_take_off_1080p50.yuv",
        "old_town_cross_1080p50.yuv",
        "pedestrian_area_1080p25.yuv",
        "sunflower_1080p25.yuv",
        "riverbed_1080p25.yuv",
        "rush_hour_1080p25.yuv",
    ]


def _build_specs(
    *,
    ori_dir: Path,
    width: int,
    height: int,
    train_yuv_name: str,
    other_yuv_names: list[str],
    calib_qps: list[int],
    eval_only_qps: list[int],
    train_pairs: int,
    holdout_pairs: int,
    other_pairs: int,
) -> list[SampleSpec]:
    specs: list[SampleSpec] = []
    train_yuv = ori_dir / train_yuv_name
    if not train_yuv.exists():
        raise FileNotFoundError(train_yuv)
    n_train = _frame_count(train_yuv, width, height)
    fps_train = _parse_fps_from_name(train_yuv)
    train_indices = _choose_pair_indices(n_train, train_pairs, start=1, end=max(1, n_train // 2 - 1))
    holdout_indices = _choose_pair_indices(n_train, holdout_pairs, start=max(2, n_train // 2), end=n_train - 1)
    for idx in train_indices:
        for qp in calib_qps:
            specs.append(SampleSpec("train", train_yuv.name, train_yuv, fps_train, idx - 1, idx, qp))
    for idx in holdout_indices:
        for qp in calib_qps:
            specs.append(SampleSpec("crowd_seen_qp", train_yuv.name, train_yuv, fps_train, idx - 1, idx, qp))
        for qp in eval_only_qps:
            specs.append(SampleSpec("crowd_unseen_qp", train_yuv.name, train_yuv, fps_train, idx - 1, idx, qp))
    for name in other_yuv_names:
        yuv = ori_dir / name
        if not yuv.exists():
            raise FileNotFoundError(yuv)
        n_frames = _frame_count(yuv, width, height)
        fps = _parse_fps_from_name(yuv)
        indices = _choose_pair_indices(n_frames, other_pairs, start=max(1, n_frames // 5), end=n_frames - 1)
        for idx in indices:
            for qp in calib_qps:
                specs.append(SampleSpec("other_seen_qp", yuv.name, yuv, fps, idx - 1, idx, qp))
            for qp in eval_only_qps:
                specs.append(SampleSpec("other_unseen_qp", yuv.name, yuv, fps, idx - 1, idx, qp))
    return specs


def _feature_row_from_entropy(
    *,
    split: str,
    sequence: str,
    ref_idx: int,
    cur_idx: int,
    qp: int,
    x264_bpp: float,
    entropy_out,
) -> dict[str, object]:
    factorized = float(entropy_out.factorized_bpp.mean().detach().cpu().item())
    hybrid = float(entropy_out.hybrid_bpp.mean().detach().cpu().item())
    nz = entropy_out.subband_nz_ratio.squeeze(0).detach().cpu().numpy().astype(np.float64)
    ge2 = entropy_out.subband_ge2_ratio.squeeze(0).detach().cpu().numpy().astype(np.float64)
    mag = entropy_out.subband_mag_mean.squeeze(0).detach().cpu().numpy().astype(np.float64)
    row: dict[str, object] = {
        "split": split,
        "sequence": sequence,
        "ref_idx": int(ref_idx),
        "cur_idx": int(cur_idx),
        "qp": int(qp),
        "x264_bpp": float(x264_bpp),
        "factorized_bpp": factorized,
        "hybrid_init_bpp": hybrid,
        "log_qstep": float(math.log(float(entropy_out.normalized.new_tensor([1.0]).item()))),  # overwritten below
    }
    for i in range(len(nz)):
        row[f"nz_{i:02d}"] = float(nz[i])
        row[f"ge2_{i:02d}"] = float(ge2[i])
        row[f"mag_{i:02d}"] = float(mag[i])
    return row


def _group_feature_means(values: torch.Tensor, group_index: torch.Tensor, group_count: int) -> torch.Tensor:
    grouped = []
    for group in range(group_count):
        mask = group_index == group
        grouped.append(values[:, mask].mean(dim=1))
    return torch.stack(grouped, dim=1)


def _build_feature_tensors(rows: list[dict[str, object]], group_index: torch.Tensor) -> dict[str, torch.Tensor]:
    factorized = torch.tensor([float(r["factorized_bpp"]) for r in rows], dtype=torch.float32)
    nz_sub = torch.tensor([[float(r[f"nz_{i:02d}"]) for i in range(16)] for r in rows], dtype=torch.float32)
    ge2_sub = torch.tensor([[float(r[f"ge2_{i:02d}"]) for i in range(16)] for r in rows], dtype=torch.float32)
    mag_sub = torch.tensor([[float(r[f"mag_{i:02d}"]) for i in range(16)] for r in rows], dtype=torch.float32)
    group_count = int(group_index.max().item()) + 1
    nz = _group_feature_means(nz_sub, group_index, group_count)
    ge2 = _group_feature_means(ge2_sub, group_index, group_count)
    mag = _group_feature_means(mag_sub, group_index, group_count)
    log_qstep = torch.tensor([float(r["log_qstep"]) for r in rows], dtype=torch.float32)
    target = torch.tensor([float(r["x264_bpp"]) for r in rows], dtype=torch.float32)
    qp = torch.tensor([int(r["qp"]) for r in rows], dtype=torch.long)
    return {
        "factorized": factorized,
        "nz": nz,
        "ge2": ge2,
        "mag": mag,
        "log_qstep": log_qstep,
        "target": target,
        "qp": qp,
    }


def _predict_from_weights(
    features: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
) -> torch.Tensor:
    base = F.softplus(params["base"]) * features["factorized"]
    occ_gate = F.softplus(params["occ_gate_bias"] + params["occ_gate_slope"] * features["log_qstep"])
    tail_gate = F.softplus(params["tail_gate_bias"] + params["tail_gate_slope"] * features["log_qstep"])
    mag_gate = F.softplus(params["mag_gate_bias"] + params["mag_gate_slope"] * features["log_qstep"])
    occ = occ_gate * (features["nz"] * F.softplus(params["occ"]).view(1, -1)).sum(dim=1)
    tail = tail_gate * (features["ge2"] * F.softplus(params["tail"]).view(1, -1)).sum(dim=1)
    mag = mag_gate * (features["mag"] * F.softplus(params["mag"]).view(1, -1)).sum(dim=1)
    qstep = params["qstep"] * features["log_qstep"]
    bias = params["bias"]
    pred = base + occ + tail + mag + qstep + bias
    return pred.clamp_min(0.0)


def _fit_hybrid_head(
    entropy: FactorizedEntropyModel,
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]] | None = None,
    *,
    steps: int,
    lr: float,
    weight_decay: float,
    loss_mode: str,
    fit_weight: float,
    rank_weight: float,
    early_stop_patience: int,
    early_stop_min_steps: int,
    log,
) -> tuple[dict[str, np.ndarray | float], dict[str, float | int]]:
    group_index = entropy.hybrid_group_index.detach().cpu()
    features = _build_feature_tensors(train_rows, group_index)
    val_features = None if val_rows is None else _build_feature_tensors(val_rows, group_index)
    params = {
        "base": torch.nn.Parameter(entropy.hybrid_base_weight.detach().cpu().clone()),
        "occ": torch.nn.Parameter(entropy.hybrid_occ_group_weights.detach().cpu().clone()),
        "tail": torch.nn.Parameter(entropy.hybrid_tail_group_weights.detach().cpu().clone()),
        "mag": torch.nn.Parameter(entropy.hybrid_mag_group_weights.detach().cpu().clone()),
        "occ_gate_bias": torch.nn.Parameter(entropy.hybrid_occ_gate_bias.detach().cpu().clone()),
        "occ_gate_slope": torch.nn.Parameter(entropy.hybrid_occ_gate_slope.detach().cpu().clone()),
        "tail_gate_bias": torch.nn.Parameter(entropy.hybrid_tail_gate_bias.detach().cpu().clone()),
        "tail_gate_slope": torch.nn.Parameter(entropy.hybrid_tail_gate_slope.detach().cpu().clone()),
        "mag_gate_bias": torch.nn.Parameter(entropy.hybrid_mag_gate_bias.detach().cpu().clone()),
        "mag_gate_slope": torch.nn.Parameter(entropy.hybrid_mag_gate_slope.detach().cpu().clone()),
        "qstep": torch.nn.Parameter(entropy.hybrid_log_qstep_weight.detach().cpu().clone()),
        "bias": torch.nn.Parameter(entropy.hybrid_bias.detach().cpu().clone()),
    }
    opt = torch.optim.Adam(list(params.values()), lr=lr)
    target = features["target"]
    best_state = {k: v.detach().cpu().clone() for k, v in params.items()}
    best_info = {
        "selected_step": 0,
        "selected_rank_acc": float("-inf"),
        "selected_rho": float("-inf"),
        "selected_log_gap": float("inf"),
        "selected_source": "train",
    }
    patience = 0

    def _snapshot() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in params.items()}

    def _evaluate(feats: dict[str, torch.Tensor], source: str) -> tuple[float, float, float]:
        with torch.no_grad():
            pred_eval = _predict_from_weights(feats, params)
        pred_list = pred_eval.detach().cpu().tolist()
        target_list = feats["target"].detach().cpu().tolist()
        qp_list = feats["qp"].detach().cpu().tolist()
        rho_eval = _safe_spearman(pred_list, target_list)
        rank_eval = _pairwise_rank_accuracy(pred_list, target_list, qp_list)
        log_gap_eval = _mean_abs_log_gap(pred_list, target_list)
        return rank_eval, rho_eval, log_gap_eval

    def _is_better(
        rank_eval: float,
        rho_eval: float,
        log_gap_eval: float,
        current_best: dict[str, float | int],
    ) -> bool:
        best_rank = float(current_best["selected_rank_acc"])
        best_rho = float(current_best["selected_rho"])
        best_gap = float(current_best["selected_log_gap"])
        if rank_eval > best_rank + 1e-6:
            return True
        if rank_eval < best_rank - 1e-6:
            return False
        if rho_eval > best_rho + 1e-6:
            return True
        if rho_eval < best_rho - 1e-6:
            return False
        return log_gap_eval < best_gap - 1e-6

    for step in range(1, steps + 1):
        opt.zero_grad()
        pred = _predict_from_weights(features, params)
        if loss_mode == "mse":
            loss_fit = F.mse_loss(pred, target)
        elif loss_mode == "log_mse":
            loss_fit = F.mse_loss(torch.log(pred.clamp_min(1e-6)), torch.log(target.clamp_min(1e-6)))
        elif loss_mode == "mixed":
            loss_fit = (
                0.5 * F.mse_loss(pred, target)
                + 0.5 * F.mse_loss(torch.log(pred.clamp_min(1e-6)), torch.log(target.clamp_min(1e-6)))
            )
        elif loss_mode == "log_huber_rank":
            loss_fit = F.smooth_l1_loss(
                torch.log(pred.clamp_min(1e-6)),
                torch.log(target.clamp_min(1e-6)),
                beta=0.2,
            )
        else:
            raise ValueError(f"unsupported loss_mode: {loss_mode}")
        rank_loss = pred.new_zeros(())
        rank_terms = 0
        for qp in torch.unique(features["qp"]).tolist():
            mask = features["qp"] == int(qp)
            pred_q = pred[mask]
            target_q = target[mask]
            if pred_q.numel() < 2:
                continue
            delta_pred = pred_q[:, None] - pred_q[None, :]
            delta_target = target_q[:, None] - target_q[None, :]
            upper = torch.triu(torch.ones_like(delta_target, dtype=torch.bool), diagonal=1)
            valid = upper & (delta_target.abs() > 1e-6)
            if not valid.any():
                continue
            sign = torch.sign(delta_target[valid])
            rank_loss = rank_loss + F.softplus(-sign * delta_pred[valid] / 0.05).mean()
            rank_terms += 1
        if rank_terms > 0:
            rank_loss = rank_loss / float(rank_terms)
        loss_reg = (
            F.softplus(params["base"]).pow(2)
            + F.softplus(params["occ"]).pow(2).mean()
            + F.softplus(params["tail"]).pow(2).mean()
            + F.softplus(params["mag"]).pow(2).mean()
            + params["occ_gate_bias"].pow(2)
            + params["occ_gate_slope"].pow(2)
            + params["tail_gate_bias"].pow(2)
            + params["tail_gate_slope"].pow(2)
            + params["mag_gate_bias"].pow(2)
            + params["mag_gate_slope"].pow(2)
            + params["qstep"].pow(2)
            + params["bias"].pow(2)
        )
        loss = float(fit_weight) * loss_fit + float(rank_weight) * rank_loss + float(weight_decay) * loss_reg
        loss.backward()
        opt.step()
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            rho = _safe_spearman(pred.detach().cpu().tolist(), target.detach().cpu().tolist())
            rank_acc = _pairwise_rank_accuracy(
                pred.detach().cpu().tolist(),
                target.detach().cpu().tolist(),
                features["qp"].detach().cpu().tolist(),
            )
            if val_features is None:
                eval_rank, eval_rho, eval_log_gap = rank_acc, rho, _mean_abs_log_gap(
                    pred.detach().cpu().tolist(),
                    target.detach().cpu().tolist(),
                )
                eval_source = "train"
            else:
                eval_rank, eval_rho, eval_log_gap = _evaluate(val_features, "val")
                eval_source = "val"
            if _is_better(eval_rank, eval_rho, eval_log_gap, best_info):
                best_state = _snapshot()
                best_info = {
                    "selected_step": int(step),
                    "selected_rank_acc": float(eval_rank),
                    "selected_rho": float(eval_rho),
                    "selected_log_gap": float(eval_log_gap),
                    "selected_source": eval_source,
                }
                patience = 0
            else:
                patience += 1
            log(
                f"fit step={step}/{steps} loss={loss.item():.6f} fit={loss_fit.item():.6f} "
                f"rank={rank_loss.item():.6f} train_rho={rho:.4f} train_rank_acc={rank_acc:.4f} "
                f"{eval_source}_rho={eval_rho:.4f} {eval_source}_rank_acc={eval_rank:.4f} "
                f"{eval_source}_log_gap={eval_log_gap:.4f}"
            )
            if val_features is not None and step >= int(early_stop_min_steps) and patience >= int(early_stop_patience):
                log(
                    f"early-stop at step={step} best_step={best_info['selected_step']} "
                    f"best_rank_acc={best_info['selected_rank_acc']:.4f} best_rho={best_info['selected_rho']:.4f}"
                )
                break
    for name, tensor in best_state.items():
        params[name].data.copy_(tensor)
    return {
        "base_weight": float(F.softplus(params["base"]).detach().cpu().item()),
        "occ_group_weights": F.softplus(params["occ"]).detach().cpu().numpy(),
        "tail_group_weights": F.softplus(params["tail"]).detach().cpu().numpy(),
        "mag_group_weights": F.softplus(params["mag"]).detach().cpu().numpy(),
        "occ_gate_bias": float(params["occ_gate_bias"].detach().cpu().item()),
        "occ_gate_slope": float(params["occ_gate_slope"].detach().cpu().item()),
        "tail_gate_bias": float(params["tail_gate_bias"].detach().cpu().item()),
        "tail_gate_slope": float(params["tail_gate_slope"].detach().cpu().item()),
        "mag_gate_bias": float(params["mag_gate_bias"].detach().cpu().item()),
        "mag_gate_slope": float(params["mag_gate_slope"].detach().cpu().item()),
        "qstep_weight": float(params["qstep"].detach().cpu().item()),
        "bias": float(params["bias"].detach().cpu().item()),
    }, best_info


def _apply_calibrated_weights(entropy: FactorizedEntropyModel, weights: dict[str, np.ndarray | float]) -> None:
    def inv_softplus(v: np.ndarray | float) -> np.ndarray | float:
        arr = np.asarray(v, dtype=np.float64)
        out = np.where(arr > 20.0, arr, np.log(np.expm1(np.maximum(arr, 1e-8))))
        if np.isscalar(v):
            return float(out)
        return out.astype(np.float32)

    entropy.hybrid_base_weight.data.copy_(torch.tensor(inv_softplus(weights["base_weight"]), dtype=torch.float32))
    entropy.hybrid_occ_group_weights.data.copy_(torch.from_numpy(inv_softplus(weights["occ_group_weights"])))
    entropy.hybrid_tail_group_weights.data.copy_(torch.from_numpy(inv_softplus(weights["tail_group_weights"])))
    entropy.hybrid_mag_group_weights.data.copy_(torch.from_numpy(inv_softplus(weights["mag_group_weights"])))
    entropy.hybrid_occ_gate_bias.data.fill_(float(weights["occ_gate_bias"]))
    entropy.hybrid_occ_gate_slope.data.fill_(float(weights["occ_gate_slope"]))
    entropy.hybrid_tail_gate_bias.data.fill_(float(weights["tail_gate_bias"]))
    entropy.hybrid_tail_gate_slope.data.fill_(float(weights["tail_gate_slope"]))
    entropy.hybrid_mag_gate_bias.data.fill_(float(weights["mag_gate_bias"]))
    entropy.hybrid_mag_gate_slope.data.fill_(float(weights["mag_gate_slope"]))
    entropy.hybrid_log_qstep_weight.data.fill_(float(weights["qstep_weight"]))
    entropy.hybrid_bias.data.fill_(float(weights["bias"]))


def _extract_current_weights(entropy: FactorizedEntropyModel) -> dict[str, np.ndarray | float]:
    return {
        "base_weight": float(F.softplus(entropy.hybrid_base_weight.detach().cpu()).item()),
        "occ_group_weights": F.softplus(entropy.hybrid_occ_group_weights.detach().cpu()).numpy(),
        "tail_group_weights": F.softplus(entropy.hybrid_tail_group_weights.detach().cpu()).numpy(),
        "mag_group_weights": F.softplus(entropy.hybrid_mag_group_weights.detach().cpu()).numpy(),
        "occ_gate_bias": float(entropy.hybrid_occ_gate_bias.detach().cpu().item()),
        "occ_gate_slope": float(entropy.hybrid_occ_gate_slope.detach().cpu().item()),
        "tail_gate_bias": float(entropy.hybrid_tail_gate_bias.detach().cpu().item()),
        "tail_gate_slope": float(entropy.hybrid_tail_gate_slope.detach().cpu().item()),
        "mag_gate_bias": float(entropy.hybrid_mag_gate_bias.detach().cpu().item()),
        "mag_gate_slope": float(entropy.hybrid_mag_gate_slope.detach().cpu().item()),
        "qstep_weight": float(entropy.hybrid_log_qstep_weight.detach().cpu().item()),
        "bias": float(entropy.hybrid_bias.detach().cpu().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate entropy head under x264 MV + subpel injection, then test pattern/QP transfer.")
    parser.add_argument("--ori-dir", type=Path, default=Path("ori"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--train-yuv", type=str, default="crowd_run_1080p50.yuv")
    parser.add_argument("--other-yuvs", nargs="*", default=_default_other_sequences())
    parser.add_argument("--calib-qps", nargs="+", type=int, default=[18, 26, 34, 42])
    parser.add_argument("--eval-only-qps", nargs="+", type=int, default=[22, 30, 38])
    parser.add_argument("--train-pairs", type=int, default=16)
    parser.add_argument("--holdout-pairs", type=int, default=8)
    parser.add_argument("--other-pairs", type=int, default=4)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/entropy_x264mv_calibration"))
    parser.add_argument("--output-prefix", type=str, default="entropy_x264mv_cal")
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--ffprobe-bin", type=str, default="ffprobe")
    parser.add_argument("--preset", type=str, default="veryslow")
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fit-steps", type=int, default=2000)
    parser.add_argument("--fit-lr", type=float, default=5e-2)
    parser.add_argument("--fit-weight-decay", type=float, default=1e-4)
    parser.add_argument("--fit-loss", type=str, choices=["mse", "log_mse", "mixed", "log_huber_rank"], default="log_huber_rank")
    parser.add_argument("--fit-weight", type=float, default=0.25)
    parser.add_argument("--rank-weight", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-min-steps", type=int, default=80)
    parser.add_argument("--skip-fit", action="store_true")
    parser.add_argument("--yuv-limited-range", action="store_true", default=True)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    bit_dir = args.work_dir / "bitstreams"
    bit_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    specs = _build_specs(
        ori_dir=args.ori_dir,
        width=args.width,
        height=args.height,
        train_yuv_name=args.train_yuv,
        other_yuv_names=list(args.other_yuvs),
        calib_qps=list(args.calib_qps),
        eval_only_qps=list(args.eval_only_qps),
        train_pairs=int(args.train_pairs),
        holdout_pairs=int(args.holdout_pairs),
        other_pairs=int(args.other_pairs),
    )
    log(
        f"samples={len(specs)} train_pairs={args.train_pairs} holdout_pairs={args.holdout_pairs} "
        f"other_pairs={args.other_pairs} calib_qps={list(args.calib_qps)} eval_only_qps={list(args.eval_only_qps)}"
    )

    encode_jobs = []
    for spec in specs:
        encode_jobs.append(
            dict(
                yuv_path=str(spec.yuv_path),
                width=int(args.width),
                height=int(args.height),
                fps=int(spec.fps),
                ref_idx=int(spec.ref_idx),
                cur_idx=int(spec.cur_idx),
                ffmpeg_bin=str(args.ffmpeg_bin),
                ffprobe_bin=str(args.ffprobe_bin),
                qp=int(spec.qp),
                preset=str(args.preset),
                out_dir=str(bit_dir),
            )
        )

    start = time.perf_counter()
    bitstream_meta: dict[tuple[str, int, int, int], tuple[Path, float]] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {ex.submit(_encode_pair_from_yuv_worker, **job): job for job in encode_jobs}
        done = 0
        for fut in as_completed(futs):
            yuv_path, bitstream, ref_idx, cur_idx, size_p = fut.result()
            key = (Path(yuv_path).name, ref_idx, cur_idx, futs[fut]["qp"])
            x264_bpp = float(size_p * 8.0 / (int(args.width) * int(args.height)))
            bitstream_meta[key] = (Path(bitstream), x264_bpp)
            done += 1
            if done == 1 or done % 20 == 0 or done == len(futs):
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (len(futs) - done)
                log(f"encode {done}/{len(futs)} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    codec = VirtualCodec(block_size=args.block_size, block_sizes=(args.block_size,)).to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda _msg: None)

    rows: list[dict[str, object]] = []
    for idx, spec in enumerate(specs, start=1):
        ref_bytes = _read_frame_bytes(spec.yuv_path, spec.ref_idx, args.width, args.height)
        cur_bytes = _read_frame_bytes(spec.yuv_path, spec.cur_idx, args.width, args.height)
        prev = _load_y_tensor_from_frame_bytes(
            ref_bytes, args.width, args.height, limited_range=bool(args.yuv_limited_range)
        ).to(device)
        cur = _load_y_tensor_from_frame_bytes(
            cur_bytes, args.width, args.height, limited_range=bool(args.yuv_limited_range)
        ).to(device)
        bitstream_path, x264_bpp = bitstream_meta[(spec.yuv_path.name, spec.ref_idx, spec.cur_idx, spec.qp)]
        width, height, mvs = _extract_x264_motion_vectors(bitstream_path)
        x264_field = _motion_vectors_to_grid(mvs, width=width, height=height, block=args.block_size)
        with torch.no_grad():
            predicted = _predict_from_block_field_bilinear(prev, x264_field, block=args.block_size)
            residual = cur - predicted
            transform = codec.transform(residual, qp=spec.qp)
            entropy = codec.entropy(transform.quantized_subbands, qstep=transform.qstep)
        row = _feature_row_from_entropy(
            split=spec.split,
            sequence=spec.sequence,
            ref_idx=spec.ref_idx,
            cur_idx=spec.cur_idx,
            qp=spec.qp,
            x264_bpp=x264_bpp,
            entropy_out=entropy,
        )
        qstep_value = float(transform.qstep.reshape(-1).mean().detach().cpu().item())
        row["log_qstep"] = float(math.log(max(qstep_value, 1e-8)))
        rows.append(row)
        if idx == 1 or idx % 40 == 0 or idx == len(specs):
            log(f"feature {idx}/{len(specs)}")

    if args.skip_fit or int(args.fit_steps) <= 0:
        weights = _extract_current_weights(codec.entropy)
        fit_selection = {
            "selected_step": 0,
            "selected_rank_acc": None,
            "selected_rho": None,
            "selected_log_gap": None,
            "selected_source": "skip_fit",
        }
    else:
        train_rows = [r for r in rows if r["split"] == "train"]
        val_rows = [r for r in rows if r["split"] == "crowd_seen_qp"]
        weights, fit_selection = _fit_hybrid_head(
            codec.entropy,
            train_rows,
            val_rows=val_rows,
            steps=int(args.fit_steps),
            lr=float(args.fit_lr),
            weight_decay=float(args.fit_weight_decay),
            loss_mode=str(args.fit_loss),
            fit_weight=float(args.fit_weight),
            rank_weight=float(args.rank_weight),
            early_stop_patience=int(args.early_stop_patience),
            early_stop_min_steps=int(args.early_stop_min_steps),
            log=log,
        )
        _apply_calibrated_weights(codec.entropy, weights)

    for row in rows:
        feats = _build_feature_tensors([row], codec.entropy.hybrid_group_index.detach().cpu())
        params = {
            "base": codec.entropy.hybrid_base_weight.detach().cpu(),
            "occ": codec.entropy.hybrid_occ_group_weights.detach().cpu(),
            "tail": codec.entropy.hybrid_tail_group_weights.detach().cpu(),
            "mag": codec.entropy.hybrid_mag_group_weights.detach().cpu(),
            "occ_gate_bias": codec.entropy.hybrid_occ_gate_bias.detach().cpu(),
            "occ_gate_slope": codec.entropy.hybrid_occ_gate_slope.detach().cpu(),
            "tail_gate_bias": codec.entropy.hybrid_tail_gate_bias.detach().cpu(),
            "tail_gate_slope": codec.entropy.hybrid_tail_gate_slope.detach().cpu(),
            "mag_gate_bias": codec.entropy.hybrid_mag_gate_bias.detach().cpu(),
            "mag_gate_slope": codec.entropy.hybrid_mag_gate_slope.detach().cpu(),
            "qstep": codec.entropy.hybrid_log_qstep_weight.detach().cpu(),
            "bias": codec.entropy.hybrid_bias.detach().cpu(),
        }
        row["hybrid_calibrated_bpp"] = float(_predict_from_weights(feats, params).item())

    by_split: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_split.setdefault(str(row["split"]), []).append(row)

    split_metrics = {}
    for split, split_rows in by_split.items():
        target = [float(r["x264_bpp"]) for r in split_rows]
        factorized = [float(r["factorized_bpp"]) for r in split_rows]
        hybrid_init = [float(r["hybrid_init_bpp"]) for r in split_rows]
        hybrid_cal = [float(r["hybrid_calibrated_bpp"]) for r in split_rows]
        split_metrics[split] = {
            "count": len(split_rows),
            "rho_factorized": _safe_spearman(factorized, target),
            "rho_hybrid_init": _safe_spearman(hybrid_init, target),
            "rho_hybrid_calibrated": _safe_spearman(hybrid_cal, target),
            "rank_acc_factorized": _pairwise_rank_accuracy(factorized, target, [int(r["qp"]) for r in split_rows]),
            "rank_acc_hybrid_init": _pairwise_rank_accuracy(hybrid_init, target, [int(r["qp"]) for r in split_rows]),
            "rank_acc_hybrid_calibrated": _pairwise_rank_accuracy(hybrid_cal, target, [int(r["qp"]) for r in split_rows]),
            "mean_abs_gap_factorized": _mean_abs_gap(factorized, target),
            "mean_abs_gap_hybrid_init": _mean_abs_gap(hybrid_init, target),
            "mean_abs_gap_hybrid_calibrated": _mean_abs_gap(hybrid_cal, target),
            "mean_abs_log_gap_factorized": _mean_abs_log_gap(factorized, target),
            "mean_abs_log_gap_hybrid_init": _mean_abs_log_gap(hybrid_init, target),
            "mean_abs_log_gap_hybrid_calibrated": _mean_abs_log_gap(hybrid_cal, target),
        }

    by_qp: dict[int, list[dict[str, object]]] = {}
    by_sequence: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_qp.setdefault(int(row["qp"]), []).append(row)
        if str(row["split"]) != "train":
            by_sequence.setdefault(str(row["sequence"]), []).append(row)

    qp_metrics = {}
    for qp, qp_rows in sorted(by_qp.items()):
        target = [float(r["x264_bpp"]) for r in qp_rows]
        qp_metrics[str(qp)] = {
            "count": len(qp_rows),
            "rho_factorized": _safe_spearman([float(r["factorized_bpp"]) for r in qp_rows], target),
            "rho_hybrid_init": _safe_spearman([float(r["hybrid_init_bpp"]) for r in qp_rows], target),
            "rho_hybrid_calibrated": _safe_spearman([float(r["hybrid_calibrated_bpp"]) for r in qp_rows], target),
        }

    sequence_metrics = {}
    for seq, seq_rows in sorted(by_sequence.items()):
        target = [float(r["x264_bpp"]) for r in seq_rows]
        sequence_metrics[seq] = {
            "count": len(seq_rows),
            "rho_factorized": _safe_spearman([float(r["factorized_bpp"]) for r in seq_rows], target),
            "rho_hybrid_init": _safe_spearman([float(r["hybrid_init_bpp"]) for r in seq_rows], target),
            "rho_hybrid_calibrated": _safe_spearman([float(r["hybrid_calibrated_bpp"]) for r in seq_rows], target),
        }

    weights_json = {
        "base_weight": float(weights["base_weight"]),
        "group_index": [int(v) for v in codec.entropy.hybrid_group_index.detach().cpu().tolist()],
        "occ_group_weights": [float(v) for v in np.asarray(weights["occ_group_weights"]).tolist()],
        "tail_group_weights": [float(v) for v in np.asarray(weights["tail_group_weights"]).tolist()],
        "mag_group_weights": [float(v) for v in np.asarray(weights["mag_group_weights"]).tolist()],
        "occ_gate_bias": float(weights["occ_gate_bias"]),
        "occ_gate_slope": float(weights["occ_gate_slope"]),
        "tail_gate_bias": float(weights["tail_gate_bias"]),
        "tail_gate_slope": float(weights["tail_gate_slope"]),
        "mag_gate_bias": float(weights["mag_gate_bias"]),
        "mag_gate_slope": float(weights["mag_gate_slope"]),
        "qstep_weight": float(weights["qstep_weight"]),
        "bias": float(weights["bias"]),
    }

    weights_path = args.work_dir / f"{args.output_prefix}.weights.json"
    weights_path.write_text(json.dumps(weights_json, indent=2))

    ckpt = torch.load(args.resume_entropy, map_location="cpu")
    if "entropy" not in ckpt:
        raise RuntimeError(f"expected 'entropy' in checkpoint {args.resume_entropy}")
    patched = dict(ckpt)
    entropy_state = dict(codec.entropy.state_dict())
    patched["entropy"] = {k: v.detach().cpu() for k, v in entropy_state.items()}
    calibrated_ckpt_path = args.work_dir / f"{args.output_prefix}.entropy_calibrated.pt"
    torch.save(patched, calibrated_ckpt_path)

    csv_path = args.work_dir / f"{args.output_prefix}.records.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "settings": {
            "ori_dir": str(args.ori_dir),
            "train_yuv": args.train_yuv,
            "other_yuvs": list(args.other_yuvs),
            "width": int(args.width),
            "height": int(args.height),
            "block_size": int(args.block_size),
            "calib_qps": list(args.calib_qps),
            "eval_only_qps": list(args.eval_only_qps),
            "train_pairs": int(args.train_pairs),
            "holdout_pairs": int(args.holdout_pairs),
            "other_pairs": int(args.other_pairs),
            "fit_steps": int(args.fit_steps),
            "fit_lr": float(args.fit_lr),
            "fit_weight_decay": float(args.fit_weight_decay),
            "fit_loss": str(args.fit_loss),
            "fit_weight": float(args.fit_weight),
            "rank_weight": float(args.rank_weight),
            "early_stop_patience": int(args.early_stop_patience),
            "early_stop_min_steps": int(args.early_stop_min_steps),
            "resume_entropy": str(args.resume_entropy),
            "calibrated_entropy_checkpoint": str(calibrated_ckpt_path),
            "weights_json": str(weights_path),
        },
        "fit_selection": fit_selection,
        "split_metrics": split_metrics,
        "qp_metrics": qp_metrics,
        "sequence_metrics": sequence_metrics,
        "outputs": {
            "records_csv": str(csv_path),
            "weights_json": str(weights_path),
            "calibrated_entropy_checkpoint": str(calibrated_ckpt_path),
        },
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
