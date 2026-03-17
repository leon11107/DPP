from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    from dpp.virtual_codec.motion import MotionPredictor
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dpp.virtual_codec.motion import MotionPredictor


def _to_luma(path: Path, block_size: int = 8) -> torch.Tensor:
    rgb = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).float() / 255.0
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    y = y.unsqueeze(0).unsqueeze(0)
    h = (y.shape[-2] // block_size) * block_size
    w = (y.shape[-1] // block_size) * block_size
    return y[:, :, :h, :w]


def _find_vimeo_pair(block_size: int = 8) -> tuple[torch.Tensor, torch.Tensor, str]:
    candidates = [
        (Path(r"E:/dataset/vimeo_triplet/sequences/00004/0008/im1.png"), Path(r"E:/dataset/vimeo_triplet/sequences/00004/0008/im2.png")),
        (Path(r"H:/dataset/vimeo_triplet/sequences/00004/0008/im1.png"), Path(r"H:/dataset/vimeo_triplet/sequences/00004/0008/im2.png")),
    ]
    for p1, p2 in candidates:
        if p1.exists() and p2.exists():
            return _to_luma(p1, block_size), _to_luma(p2, block_size), str(p1.parent)
    raise FileNotFoundError("No Vimeo pair found in E:/... or H:/...")


def _synthetic_pair(block_size: int = 8) -> tuple[torch.Tensor, torch.Tensor, str]:
    h = w = 128
    prev = torch.zeros(1, 1, h, w)
    prev[:, :, 24:88, 28:92] = 0.8
    prev[:, :, 40:56, 44:76] = 1.0
    cur = torch.zeros_like(prev)
    cur[:, :, 27:91, 31:95] = 0.8
    cur[:, :, 43:59, 47:79] = 1.0
    return prev, cur, "synthetic_shift"


def _load_pair(block_size: int = 8) -> tuple[torch.Tensor, torch.Tensor, str]:
    try:
        return _find_vimeo_pair(block_size)
    except FileNotFoundError:
        return _synthetic_pair(block_size)


def _save_gray_image(y: torch.Tensor, path: Path) -> None:
    arr = (y.squeeze().detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def run_case_a_residual_energy_reduction(
    prev: torch.Tensor,
    cur: torch.Tensor,
    *,
    block_size: int = 8,
    search_radius: int = 12,
    temperature: float = 8.0,
    hard: bool = False,
    topk: int = 0,
) -> dict[str, float | bool]:
    motion = MotionPredictor(
        block_size=block_size,
        search_radius=search_radius,
        temperature=temperature,
        hard=hard,
        topk=topk,
    )
    out = motion.forward_inter(cur, prev)
    e_orig = float(cur.abs().mean().item())
    e_res = float(out.residual.abs().mean().item())
    reduction_ratio = e_res / (e_orig + 1e-12)
    passed = bool(e_res < e_orig * 0.8)
    return {
        "energy_original": e_orig,
        "energy_residual": e_res,
        "reduction_ratio": reduction_ratio,
        "threshold_ratio": 0.8,
        "pass": passed,
    }


def run_case_b_softmax_sharpness(
    prev: torch.Tensor,
    cur: torch.Tensor,
    *,
    block_size: int = 8,
    search_radius: int = 12,
    base_temperature: float = 8.0,
    sharp_temperature: float = 32.0,
    topk: int = 0,
) -> dict[str, float | bool]:
    base = MotionPredictor(
        block_size=block_size,
        search_radius=search_radius,
        temperature=base_temperature,
        hard=False,
        topk=topk,
    )
    sharp = MotionPredictor(
        block_size=block_size,
        search_radius=search_radius,
        temperature=sharp_temperature,
        hard=False,
        topk=topk,
    )
    out_base = base.forward_inter(cur, prev)
    out_sharp = sharp.forward_inter(cur, prev)
    conf_base = float(out_base.probs.max(dim=1).values.mean().item())
    conf_sharp = float(out_sharp.probs.max(dim=1).values.mean().item())
    passed = bool(conf_sharp > conf_base and conf_sharp > 0.05)
    return {
        "base_temperature": base_temperature,
        "sharp_temperature": sharp_temperature,
        "confidence_base": conf_base,
        "confidence_sharp": conf_sharp,
        "threshold_confidence": 0.05,
        "pass": passed,
    }


def run_case_c_visual_debug(
    prev: torch.Tensor,
    cur: torch.Tensor,
    *,
    block_size: int = 8,
    search_radius: int = 12,
    temperature: float = 32.0,
    hard: bool = True,
    topk: int = 0,
    out_dir: Path = Path("artifacts/motion_predictor_debug"),
) -> dict[str, object]:
    motion = MotionPredictor(
        block_size=block_size,
        search_radius=search_radius,
        temperature=temperature,
        hard=hard,
        topk=topk,
    )
    out = motion.forward_inter(cur, prev)
    pred = out.predicted
    prev_to_cur = float(torch.abs(prev - cur).mean().item())
    pred_to_cur = float(torch.abs(pred - cur).mean().item())
    better_than_prev = bool(pred_to_cur < prev_to_cur)

    out_dir.mkdir(parents=True, exist_ok=True)
    p_prev = out_dir / "prev.png"
    p_cur = out_dir / "cur.png"
    p_pred = out_dir / "predicted.png"
    p_res = out_dir / "residual_abs.png"
    _save_gray_image(prev, p_prev)
    _save_gray_image(cur, p_cur)
    _save_gray_image(pred, p_pred)
    _save_gray_image(torch.abs(cur - pred), p_res)

    return {
        "temperature": temperature,
        "hard": hard,
        "topk": topk,
        "mae_prev_to_cur": prev_to_cur,
        "mae_pred_to_cur": pred_to_cur,
        "better_than_prev": better_than_prev,
        "saved_images": [str(p_prev), str(p_cur), str(p_pred), str(p_res)],
        "pass": better_than_prev,
    }


def test_motion_residual_energy_reduction() -> None:
    prev, cur, _ = _load_pair(block_size=8)
    report = run_case_a_residual_energy_reduction(prev, cur)
    assert bool(report["pass"]), f"Residual energy reduction failed: {report}"


def test_motion_softmax_sharpness_temperature_effect() -> None:
    prev, cur, _ = _load_pair(block_size=8)
    report = run_case_b_softmax_sharpness(prev, cur)
    assert bool(report["pass"]), f"Softmax sharpness check failed: {report}"


def test_motion_visual_prediction_is_better_than_prev() -> None:
    prev, cur, _ = _load_pair(block_size=8)
    report = run_case_c_visual_debug(prev, cur, out_dir=Path("artifacts/motion_predictor_debug_pytest"))
    assert bool(report["pass"]), f"Visual prediction check failed: {report}"


def main() -> None:
    prev, cur, source = _load_pair(block_size=8)
    case_a = run_case_a_residual_energy_reduction(prev, cur)
    case_b = run_case_b_softmax_sharpness(prev, cur)
    case_c = run_case_c_visual_debug(prev, cur)
    report = {
        "input_source": source,
        "case_a_residual_energy_reduction": case_a,
        "case_b_softmax_sharpness": case_b,
        "case_c_visual_debug": case_c,
        "all_pass": bool(case_a["pass"]) and bool(case_b["pass"]) and bool(case_c["pass"]),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
