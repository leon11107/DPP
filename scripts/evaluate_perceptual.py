from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dpp.data.koniq import KonIQ10kDataset
from dpp.models.perceptual import KonIQPerceptualModel, total_variation_distance


def corrcoef_safe(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def kendall_safe(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    try:
        from scipy.stats import kendalltau

        out = kendalltau(x, y, nan_policy="omit")
        if out.correlation is None:
            return float("nan")
        return float(out.correlation)
    except Exception:
        return float(pd.Series(x).corr(pd.Series(y), method="kendall"))


def evaluate(
    model: KonIQPerceptualModel,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    scores = torch.arange(1, 6, dtype=torch.float32, device=device).view(1, 5)
    tv_sum = 0.0
    total_samples = 0
    pred_mos_values: list[float] = []
    target_mos_values: list[float] = []

    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            target_dist = batch["distribution"].to(device)
            out = model(image)
            tv = total_variation_distance(out.probs, target_dist)
            pred_mos = (out.probs * scores).sum(dim=1)
            target_mos = (target_dist * scores).sum(dim=1)

            batch_size = int(image.shape[0])
            tv_sum += float(tv.detach().cpu()) * batch_size
            total_samples += batch_size
            pred_mos_values.extend(pred_mos.detach().cpu().tolist())
            target_mos_values.extend(target_mos.detach().cpu().tolist())

    pred = np.asarray(pred_mos_values, dtype=np.float64)
    target = np.asarray(target_mos_values, dtype=np.float64)
    mae = float(np.mean(np.abs(pred - target)))
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    plcc = corrcoef_safe(pred, target)
    srcc = float(pd.Series(pred).rank().corr(pd.Series(target).rank(), method="pearson"))
    krcc = kendall_safe(pred, target)

    return {
        "num_samples": int(total_samples),
        "tv_mean": float(tv_sum / max(total_samples, 1)),
        "mos_mae": mae,
        "mos_rmse": rmse,
        "plcc": plcc,
        "srcc": srcc,
        "krcc": krcc,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--layer-fusion", dest="layer_fusion", action="store_true")
    parser.add_argument("--no-layer-fusion", dest="layer_fusion", action="store_false")
    parser.set_defaults(layer_fusion=None)
    parser.add_argument("--tap-indices", type=int, nargs="+", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = KonIQ10kDataset(args.root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    state = torch.load(args.checkpoint, map_location="cpu")
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    ckpt_args = state.get("model_args", {}) if isinstance(state, dict) else {}
    layer_fusion = ckpt_args.get("layer_fusion", False) if args.layer_fusion is None else bool(args.layer_fusion)
    tap_indices = ckpt_args.get("tap_indices", None) if args.tap_indices is None else args.tap_indices
    model = KonIQPerceptualModel(
        pretrained=False,
        layer_fusion=bool(layer_fusion),
        tap_indices=None if tap_indices is None else tuple(int(v) for v in tap_indices),
    ).to(device)
    model.load_state_dict(weights, strict=True)

    result = {
        "checkpoint": str(args.checkpoint),
        "root": str(args.root),
        "layer_fusion": bool(layer_fusion),
        "tap_indices": None if tap_indices is None else [int(v) for v in tap_indices],
        "metrics": evaluate(model, loader, device),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
