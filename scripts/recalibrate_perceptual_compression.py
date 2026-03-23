from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from dpp.models.perceptual import KonIQPerceptualModel, total_variation_distance


RECOMMENDED_SEQUENCES = (
    "crowd_run_1080p50.yuv",
    "blue_sky_1080p25.yuv",
    "ducks_take_off_1080p50.yuv",
    "old_town_cross_1080p50.yuv",
    "dinner_1080p30.yuv",
    "station2_1080p25.yuv",
)


def _parse_video_name(path: Path) -> tuple[int, int, int]:
    stem = path.stem
    if "_1080p" not in stem:
        raise ValueError(f"unsupported naming pattern for {path}")
    fps = int(stem.rsplit("p", 1)[1])
    return 1920, 1080, fps


def _resolve_ffmpeg(ffmpeg_bin: str | None) -> str:
    if ffmpeg_bin:
        return ffmpeg_bin
    bundled = "/workspace/tools/ffmpeg/ffmpeg-n8.0-latest-linux64-gpl-8.0/bin/ffmpeg"
    return bundled if Path(bundled).exists() else (shutil.which("ffmpeg") or "ffmpeg")


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(
            "command failed:\n"
            + " ".join(cmd)
            + "\nstdout:\n"
            + result.stdout
            + "\nstderr:\n"
            + result.stderr
        )


def _encode_x264(
    *,
    ffmpeg_bin: str,
    input_yuv: Path,
    output_mp4: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    crf: int,
    preset: str,
) -> None:
    if output_mp4.exists():
        return
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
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
        str(input_yuv),
        "-frames:v",
        str(num_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        str(output_mp4),
    ]
    _run(cmd)


def _decode_prepared_rgb_from_raw_yuv(
    *,
    ffmpeg_bin: str,
    input_yuv: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
) -> torch.Tensor:
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s:v",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        str(input_yuv),
        "-frames:v",
        str(num_frames),
        "-vf",
        "scale=256:256:flags=lanczos,crop=224:224",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    return _bytes_to_rgb_tensor(result.stdout, width=224, height=224, num_frames=num_frames)


def _decode_prepared_rgb_from_video(
    *,
    ffmpeg_bin: str,
    input_video: Path,
    num_frames: int,
) -> torch.Tensor:
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(input_video),
        "-frames:v",
        str(num_frames),
        "-vf",
        "scale=256:256:flags=lanczos,crop=224:224",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    return _bytes_to_rgb_tensor(result.stdout, width=224, height=224, num_frames=num_frames)


def _bytes_to_rgb_tensor(blob: bytes, *, width: int, height: int, num_frames: int) -> torch.Tensor:
    frame_bytes = width * height * 3
    expected = frame_bytes * num_frames
    if len(blob) != expected:
        raise RuntimeError(f"decoded byte size mismatch: expected={expected}, got={len(blob)}")
    tensor = torch.frombuffer(blob, dtype=torch.uint8).clone()
    tensor = tensor.view(num_frames, height, width, 3).permute(0, 3, 1, 2).float() / 255.0
    return tensor


def _load_model(checkpoint: Path, device: torch.device) -> tuple[KonIQPerceptualModel, dict[str, object]]:
    state = torch.load(checkpoint, map_location="cpu")
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    model_args = state.get("model_args", {}) if isinstance(state, dict) else {}
    model = KonIQPerceptualModel(
        pretrained=False,
        layer_fusion=bool(model_args.get("layer_fusion", False)),
        tap_indices=None
        if model_args.get("tap_indices", None) is None
        else tuple(int(v) for v in model_args["tap_indices"]),
    ).to(device)
    model.load_state_dict(weights, strict=True)
    return model, state if isinstance(state, dict) else {"model": weights, "model_args": model_args}


@dataclass
class CompressionSample:
    sequence: str
    frame_idx: int
    images: torch.Tensor  # [5,3,224,224] => orig, 18, 26, 34, 42
    teacher_orig_probs: torch.Tensor  # [5]
    teacher_orig_mos: torch.Tensor  # []


class CompressionRankingDataset(Dataset):
    def __init__(self, samples: list[CompressionSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | int]:
        item = self.samples[idx]
        return {
            "sequence": item.sequence,
            "frame_idx": item.frame_idx,
            "images": item.images,
            "teacher_orig_probs": item.teacher_orig_probs,
            "teacher_orig_mos": item.teacher_orig_mos,
        }


def _collate(batch: list[dict[str, torch.Tensor | str | int]]) -> dict[str, torch.Tensor | list[str]]:
    return {
        "sequence": [str(item["sequence"]) for item in batch],
        "frame_idx": torch.tensor([int(item["frame_idx"]) for item in batch], dtype=torch.long),
        "images": torch.stack([item["images"] for item in batch], dim=0),
        "teacher_orig_probs": torch.stack([item["teacher_orig_probs"] for item in batch], dim=0),
        "teacher_orig_mos": torch.stack([item["teacher_orig_mos"] for item in batch], dim=0),
    }


def _prepare_samples(
    *,
    checkpoint: Path,
    ori_dir: Path,
    work_dir: Path,
    ffmpeg_bin: str,
    sequences: list[str],
    crfs: list[int],
    num_frames: int,
    preset: str,
    device: torch.device,
) -> list[CompressionSample]:
    teacher, _ = _load_model(checkpoint, device)
    teacher.eval()
    samples: list[CompressionSample] = []

    for seq_name in sequences:
        src = ori_dir / seq_name
        width, height, fps = _parse_video_name(src)
        orig_frames = _decode_prepared_rgb_from_raw_yuv(
            ffmpeg_bin=ffmpeg_bin,
            input_yuv=src,
            width=width,
            height=height,
            fps=fps,
            num_frames=num_frames,
        )
        compressed_frames: list[torch.Tensor] = []
        for crf in crfs:
            mp4_path = work_dir / "encoded" / src.stem / f"x264_crf{crf:02d}.mp4"
            _encode_x264(
                ffmpeg_bin=ffmpeg_bin,
                input_yuv=src,
                output_mp4=mp4_path,
                width=width,
                height=height,
                fps=fps,
                num_frames=num_frames,
                crf=int(crf),
                preset=preset,
            )
            compressed_frames.append(
                _decode_prepared_rgb_from_video(
                    ffmpeg_bin=ffmpeg_bin,
                    input_video=mp4_path,
                    num_frames=num_frames,
                )
            )

        with torch.no_grad():
            teacher_out = teacher(orig_frames.to(device))
            teacher_probs = teacher_out.probs.detach().cpu()
            teacher_mos = teacher_out.mos.detach().cpu()

        for frame_idx in range(num_frames):
            stack = [orig_frames[frame_idx]]
            stack.extend(frames[frame_idx] for frames in compressed_frames)
            samples.append(
                CompressionSample(
                    sequence=seq_name,
                    frame_idx=frame_idx,
                    images=torch.stack(stack, dim=0).cpu(),
                    teacher_orig_probs=teacher_probs[frame_idx].clone(),
                    teacher_orig_mos=teacher_mos[frame_idx].clone(),
                )
            )
    return samples


def _adjacent_rank_loss(mos: torch.Tensor, margin: float) -> torch.Tensor:
    left = mos[:, :-1]
    right = mos[:, 1:]
    return torch.relu(float(margin) - (left - right)).mean()


def _adjacent_rank_acc(mos: torch.Tensor) -> float:
    correct = (mos[:, :-1] >= mos[:, 1:]).float().mean()
    return float(correct.detach().cpu())


def _eval(
    model: KonIQPerceptualModel,
    loader: DataLoader,
    *,
    device: torch.device,
    margin: float,
    anchor_weight: float,
) -> dict[str, float]:
    model.eval()
    rank_loss_sum = 0.0
    anchor_loss_sum = 0.0
    rank_acc_sum = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)  # [B,5,3,224,224]
            b = images.shape[0]
            flat = images.view(-1, 3, 224, 224)
            out = model(flat)
            mos = out.mos.view(b, 5)
            probs = out.probs.view(b, 5, 5)
            rank_loss = _adjacent_rank_loss(mos, margin=float(margin))
            anchor_loss = total_variation_distance(
                probs[:, 0, :],
                batch["teacher_orig_probs"].to(device),
            )
            rank_acc = _adjacent_rank_acc(mos)
            rank_loss_sum += float(rank_loss.item()) * b
            anchor_loss_sum += float(anchor_loss.item()) * b
            rank_acc_sum += float(rank_acc) * b
            total += b
    return {
        "rank_loss": rank_loss_sum / max(total, 1),
        "anchor_loss": anchor_loss_sum / max(total, 1),
        "rank_acc": rank_acc_sum / max(total, 1),
        "score": (rank_acc_sum / max(total, 1)) - float(anchor_weight) * (anchor_loss_sum / max(total, 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compression-aware monotonic recalibration for frozen KonIQ head.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/perceptual_layerfusion_best_earlystop.pt"))
    parser.add_argument("--ori-dir", type=Path, default=Path("ori"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/perceptual_recalibration_x264"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/perceptual_layerfusion_recalib_x264.pt"))
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--crfs", type=int, nargs="+", default=[18, 26, 34, 42])
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--anchor-weight", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ffmpeg-bin", type=str, default=None)
    parser.add_argument("--sequences", type=str, nargs="*", default=list(RECOMMENDED_SEQUENCES))
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ffmpeg_bin = _resolve_ffmpeg(args.ffmpeg_bin)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    samples = _prepare_samples(
        checkpoint=args.checkpoint,
        ori_dir=args.ori_dir,
        work_dir=args.work_dir,
        ffmpeg_bin=ffmpeg_bin,
        sequences=list(args.sequences),
        crfs=[int(v) for v in args.crfs],
        num_frames=int(args.num_frames),
        preset=str(args.preset),
        device=device,
    )
    dataset = CompressionRankingDataset(samples)

    val_size = max(1, int(len(dataset) * float(args.val_ratio)))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise ValueError("val-ratio too large for dataset size")
    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=_collate)

    model, state = _load_model(args.checkpoint, device)
    for param in model.backbone.parameters():
        param.requires_grad_(False)
    model.head.requires_grad_(True)
    optimizer = torch.optim.Adam(
        model.head.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    best_state = copy.deepcopy(model.state_dict())
    best_metrics = {"score": float("-inf")}
    history: list[dict[str, float | int]] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        train_rank_sum = 0.0
        train_anchor_sum = 0.0
        train_acc_sum = 0.0
        train_total = 0
        for batch in train_loader:
            images = batch["images"].to(device)
            b = images.shape[0]
            flat = images.view(-1, 3, 224, 224)
            out = model(flat)
            mos = out.mos.view(b, 5)
            probs = out.probs.view(b, 5, 5)
            rank_loss = _adjacent_rank_loss(mos, margin=float(args.margin))
            anchor_loss = total_variation_distance(
                probs[:, 0, :],
                batch["teacher_orig_probs"].to(device),
            )
            loss = rank_loss + float(args.anchor_weight) * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_rank_sum += float(rank_loss.item()) * b
            train_anchor_sum += float(anchor_loss.item()) * b
            train_acc_sum += _adjacent_rank_acc(mos) * b
            train_total += b

        train_metrics = {
            "rank_loss": train_rank_sum / max(train_total, 1),
            "anchor_loss": train_anchor_sum / max(train_total, 1),
            "rank_acc": train_acc_sum / max(train_total, 1),
        }
        val_metrics = _eval(
            model,
            val_loader,
            device=device,
            margin=float(args.margin),
            anchor_weight=float(args.anchor_weight),
        )
        record = {
            "epoch": int(epoch),
            "train_rank_loss": float(train_metrics["rank_loss"]),
            "train_anchor_loss": float(train_metrics["anchor_loss"]),
            "train_rank_acc": float(train_metrics["rank_acc"]),
            "val_rank_loss": float(val_metrics["rank_loss"]),
            "val_anchor_loss": float(val_metrics["anchor_loss"]),
            "val_rank_acc": float(val_metrics["rank_acc"]),
            "val_score": float(val_metrics["score"]),
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        if val_metrics["score"] > best_metrics["score"]:
            best_metrics = dict(val_metrics)
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state, strict=True)
    out_state = dict(state)
    out_state["model"] = model.state_dict()
    out_state["compression_recalibration"] = {
        "source_checkpoint": str(args.checkpoint),
        "sequences": list(args.sequences),
        "num_frames": int(args.num_frames),
        "crfs": [int(v) for v in args.crfs],
        "margin": float(args.margin),
        "anchor_weight": float(args.anchor_weight),
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "best_val_score": float(best_metrics["score"]),
        "best_val_rank_acc": float(best_metrics["rank_acc"]),
        "best_val_anchor_loss": float(best_metrics["anchor_loss"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_state, args.output)

    summary = {
        "output": str(args.output),
        "best_metrics": best_metrics,
        "history": history,
        "num_train_samples": int(train_size),
        "num_val_samples": int(val_size),
    }
    summary_path = args.work_dir / "compression_recalibration.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
