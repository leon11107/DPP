from __future__ import annotations

import argparse
import copy
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from torchvision.transforms import CenterCrop, Compose, RandomCrop, RandomHorizontalFlip, Resize, ToTensor

from dpp.data.koniq import KonIQ10kDataset
from dpp.models.perceptual import KonIQPerceptualModel, total_variation_distance


def _serialize_args(args: argparse.Namespace) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def _split_indices(total: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("--val-ratio must be in (0, 1)")
    n_val = int(total * val_ratio)
    n_val = min(max(1, n_val), total - 1)
    indices = list(range(total))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    return train_idx, val_idx


def _srcc(pred: list[float], target: list[float]) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.size < 2 or t.size < 2:
        return float("nan")
    if np.allclose(p, p[0]) or np.allclose(t, t[0]):
        return float("nan")
    return float(pd.Series(p).rank().corr(pd.Series(t).rank(), method="pearson"))


def _evaluate(
    model: KonIQPerceptualModel,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    scores = torch.arange(1, 6, dtype=torch.float32, device=device).view(1, 5)
    total_loss = 0.0
    total_samples = 0
    pred_mos: list[float] = []
    target_mos: list[float] = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            target = batch["distribution"].to(device)
            out = model(image)
            loss = total_variation_distance(out.probs, target)
            batch_size = int(image.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            pred_mos.extend((out.probs * scores).sum(dim=1).cpu().tolist())
            target_mos.extend((target * scores).sum(dim=1).cpu().tolist())
    return {
        "loss": total_loss / max(total_samples, 1),
        "srcc": _srcc(pred_mos, target_mos),
        "samples": float(total_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/perceptual.pt"))
    parser.add_argument("--steps", type=int, default=0, help="Max optimization steps, 0 means unlimited by step.")
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--layer-fusion", action="store_true")
    parser.add_argument("--tap-indices", type=int, nargs="+", default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform = Compose(
        [
            Resize((args.resize_size, args.resize_size)),
            RandomHorizontalFlip(p=0.5),
            RandomCrop(args.image_size),
            ToTensor(),
        ]
    )
    eval_transform = Compose(
        [
            Resize((args.resize_size, args.resize_size)),
            CenterCrop(args.image_size),
            ToTensor(),
        ]
    )
    train_dataset_full = KonIQ10kDataset(args.root, image_size=args.image_size, transform=train_transform)
    val_dataset_full = KonIQ10kDataset(args.root, image_size=args.image_size, transform=eval_transform)
    train_indices, val_indices = _split_indices(len(train_dataset_full), args.val_ratio, args.seed)
    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    train_eval_dataset = Subset(
        KonIQ10kDataset(args.root, image_size=args.image_size, transform=eval_transform),
        train_indices,
    )
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    if len(train_loader) == 0:
        raise ValueError("No train batches available. Reduce --batch-size.")

    model = KonIQPerceptualModel(
        pretrained=True,
        layer_fusion=args.layer_fusion,
        tap_indices=None if args.tap_indices is None else tuple(args.tap_indices),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".train_log.jsonl")
    config_path = args.output.with_suffix(".train_config.json")
    config = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "args": _serialize_args(args),
        "device": str(device),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_fp = log_path.open("w", encoding="utf-8")
    log_fp.write(json.dumps({"type": "config", **config}) + "\n")
    log_fp.flush()

    global_step = 0
    best_srcc = float("-inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0
    try:
        for epoch in range(1, args.max_epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_samples = 0
            progress = tqdm(train_loader, desc=f"perceptual epoch {epoch}")
            for batch in progress:
                if args.steps > 0 and global_step >= args.steps:
                    break
                image = batch["image"].to(device)
                target = batch["distribution"].to(device)
                out = model(image)
                loss = total_variation_distance(out.probs, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                batch_size = int(image.shape[0])
                train_loss_sum += float(loss.item()) * batch_size
                train_samples += batch_size
                global_step += 1
                progress.set_postfix(step=global_step, train_loss=float(loss.detach()))

            if train_samples == 0:
                break
            train_loss = train_loss_sum / train_samples
            val_metrics = _evaluate(model, val_loader, device)
            train_eval_metrics = _evaluate(model, train_eval_loader, device)
            val_srcc = float(val_metrics["srcc"])
            train_srcc = float(train_eval_metrics["srcc"])
            record = {
                "type": "epoch",
                "epoch": int(epoch),
                "global_step": int(global_step),
                "train_loss": float(train_loss),
                "train_srcc": float(train_srcc),
                "val_loss": float(val_metrics["loss"]),
                "val_srcc": float(val_srcc),
            }
            print(json.dumps(record, ensure_ascii=False))
            log_fp.write(json.dumps(record) + "\n")
            log_fp.flush()

            improved = np.isfinite(val_srcc) and (val_srcc > best_srcc + args.min_delta)
            if improved:
                best_srcc = val_srcc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
                torch.save(
                    {
                        "model": best_state,
                        "model_args": {
                            "layer_fusion": bool(args.layer_fusion),
                            "tap_indices": None if args.tap_indices is None else [int(v) for v in args.tap_indices],
                        },
                        "best_epoch": int(best_epoch),
                        "best_val_srcc": float(best_srcc),
                        "global_step": int(global_step),
                        "train_indices": train_indices,
                        "val_indices": val_indices,
                    },
                    args.output,
                )
            else:
                bad_epochs += 1

            if bad_epochs >= args.patience:
                print(f"early_stop epoch={epoch} best_epoch={best_epoch} best_val_srcc={best_srcc:.6f}")
                break
            if args.steps > 0 and global_step >= args.steps:
                print(f"step_limit_reached step={global_step}")
                break
    finally:
        log_fp.close()

    model.load_state_dict(best_state, strict=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_args": {
                "layer_fusion": bool(args.layer_fusion),
                "tap_indices": None if args.tap_indices is None else [int(v) for v in args.tap_indices],
            },
            "best_epoch": int(best_epoch),
            "best_val_srcc": float(best_srcc),
            "global_step": int(global_step),
            "train_indices": train_indices,
            "val_indices": val_indices,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
