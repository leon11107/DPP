from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

from dpp.models.preprocessor import DPPPreprocessor
from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)


@dataclass(slots=True)
class PairItem:
    index: int
    group: str
    image_path: Path
    reference_path: Path


def load_preprocessor(
    checkpoint: Path,
    device: torch.device,
    residual_strength_override: float | None = None,
) -> DPPPreprocessor | None:
    state = torch.load(checkpoint, map_location="cpu")
    if state.get("bypass_preprocessor", False) or "preprocessor" not in state:
        return None
    residual_strength = (
        residual_strength_override
        if residual_strength_override is not None
        else float(state.get("residual_strength", 1.0))
    )
    model = DPPPreprocessor(
        residual_mode=state.get("residual_mode", True),
        residual_strength=residual_strength,
    )
    model.load_state_dict(state["preprocessor"], strict=True)
    model.eval()
    return model.to(device)


def load_gray_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)


def save_gray_tensor(tensor: torch.Tensor, path: Path) -> None:
    arr = (tensor.squeeze().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path)


def build_vimeo_pairs(source_list: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    base_dir = source_list.parent.parent
    for line in source_list.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        cur = (base_dir / line).resolve() if not Path(line).is_absolute() else Path(line)
        if cur.name != "im2.png":
            raise ValueError(f"expected im2.png in source list, got {cur}")
        prev = cur.with_name("im1.png")
        if not cur.exists() or not prev.exists():
            raise FileNotFoundError(f"missing pair: {prev} / {cur}")
        pairs.append((prev, cur))
    return pairs


def generate_variant_items(
    *,
    pairs: list[tuple[Path, Path]],
    checkpoint: Path,
    strengths: list[float],
    out_dir: Path,
    device: torch.device,
    log,
) -> tuple[dict[float, list[PairItem]], dict[float, dict[int, float]]]:
    variant_items: dict[float, list[PairItem]] = {}
    diff_by_strength: dict[float, dict[int, float]] = {}
    for strength in strengths:
        pre = load_preprocessor(checkpoint, device=device, residual_strength_override=strength)
        items: list[PairItem] = []
        diffs: dict[int, float] = {}
        strength_dir = out_dir / f"s{strength:g}"
        log(f"generate variant strength={strength:g}")
        with torch.no_grad():
            for idx, (prev_path, cur_path) in enumerate(pairs):
                prev = load_gray_tensor(prev_path, device=device)
                cur = load_gray_tensor(cur_path, device=device)
                prev_out = prev if pre is None else pre(prev).clamp(0.0, 1.0)
                cur_out = cur if pre is None else pre(cur).clamp(0.0, 1.0)
                prev_png = strength_dir / f"{idx:04d}_ref.png"
                cur_png = strength_dir / f"{idx:04d}_cur.png"
                save_gray_tensor(prev_out.cpu(), prev_png)
                save_gray_tensor(cur_out.cpu(), cur_png)
                diff = torch.cat((prev_out - prev, cur_out - cur), dim=0).abs().mean().item()
                diffs[idx] = float(diff)
                items.append(PairItem(index=idx, group="vimeo", image_path=cur_png, reference_path=prev_png))
        variant_items[float(strength)] = items
        diff_by_strength[float(strength)] = diffs
    return variant_items, diff_by_strength


def collect_vc_stats(
    *,
    codec: VirtualCodec,
    items: list[PairItem],
    qp: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, float]]:
    cur = torch.stack(
        [torch.from_numpy(np.asarray(Image.open(item.image_path).convert("L"), dtype=np.float32) / 255.0) for item in items],
        dim=0,
    ).unsqueeze(1)
    ref = torch.stack(
        [torch.from_numpy(np.asarray(Image.open(item.reference_path).convert("L"), dtype=np.float32) / 255.0) for item in items],
        dim=0,
    ).unsqueeze(1)
    loader = DataLoader(TensorDataset(cur, ref), batch_size=batch_size, shuffle=False, num_workers=0)
    rows: list[dict[str, float]] = []
    codec.eval()
    codec.entropy.eval()
    offset = 0
    with torch.no_grad():
        for batch, refs in loader:
            batch = batch.to(device)
            refs = refs.to(device)
            out = codec(current=batch, previous=refs, qp=qp, mode="inter")
            probs = out.motion.probs.detach()
            offsets = out.motion.offsets.detach().to(probs.device).float()
            offset_cost = offsets.abs().sum(dim=1)
            argmax_idx = probs.argmax(dim=1)
            mv_cost = offset_cost[argmax_idx].float().mean(dim=1)
            for i in range(batch.shape[0]):
                rows.append(
                    {
                        "index": float(items[offset + i].index),
                        "coeff_bpp": float(out.entropy.bpp[i].cpu().item()),
                        "mv_cost": float(mv_cost[i].cpu().item()),
                    }
                )
            offset += batch.shape[0]
    return rows


def _safe_spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2:
        return None
    rho, _ = spearmanr(xs, ys)
    rho = float(rho)
    if np.isnan(rho):
        return None
    return rho


def sign_agreement(xs: list[float], ys: list[float], eps: float = 1e-6) -> dict[str, float]:
    keep = [(x, y) for x, y in zip(xs, ys) if abs(y) > eps]
    if not keep:
        return {"agreement": float("nan"), "count": 0.0}
    agree = [float((x > eps and y > eps) or (x < -eps and y < -eps) or (abs(x) <= eps and abs(y) <= eps)) for x, y in keep]
    return {"agreement": float(np.mean(agree)), "count": float(len(keep))}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate local DPP rate direction: coeff-only VC vs hybrid-rate VC around a real DPP checkpoint."
    )
    parser.add_argument("--source-list", type=Path, default=Path("artifacts/vimeo50_source_list.txt"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="DPP checkpoint with preprocessor.")
    parser.add_argument("--resume-entropy", type=Path, required=True, help="Virtual codec entropy checkpoint.")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_dpp_local_direction"))
    parser.add_argument("--output-prefix", type=str, default="dpp_local")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    log(f"loaded vimeo pairs: {len(pairs)}")
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=[float(s) for s in args.strengths],
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    x264_bpp_by_strength: dict[float, dict[int, float]] = {}
    vc_rows_by_strength: dict[float, dict[int, dict[str, float]]] = {}
    codec = VirtualCodec().to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    for strength, items in variant_items.items():
        log(f"x264 encode strength={strength:g}")
        x264_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_s{strength:g}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        x264_bpp_by_strength[strength] = {
            int(item.index): float(
                x264_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        vc_rows = collect_vc_stats(
            codec=codec,
            items=items,
            qp=args.qp,
            batch_size=args.batch_size,
            device=device,
        )
        vc_rows_by_strength[strength] = {int(row["index"]): row for row in vc_rows}

    base_strength = float(args.strengths[0])
    base_x264 = x264_bpp_by_strength[base_strength]
    base_vc = vc_rows_by_strength[base_strength]

    results: list[dict[str, object]] = []
    for strength in [float(s) for s in args.strengths[1:]]:
        cur_x264 = x264_bpp_by_strength[strength]
        cur_vc = vc_rows_by_strength[strength]
        x264_delta = [float(cur_x264[idx] - base_x264[idx]) for idx in sorted(base_x264.keys())]
        coeff_delta = [float(cur_vc[idx]["coeff_bpp"] - base_vc[idx]["coeff_bpp"]) for idx in sorted(base_x264.keys())]
        hybrid_delta = [
            float(
                (cur_vc[idx]["coeff_bpp"] + args.alpha * cur_vc[idx]["mv_cost"])
                - (base_vc[idx]["coeff_bpp"] + args.alpha * base_vc[idx]["mv_cost"])
            )
            for idx in sorted(base_x264.keys())
        ]
        dpp_abs = [float(diff_by_strength[strength][idx]) for idx in sorted(base_x264.keys())]
        row = {
            "strength": float(strength),
            "mean_dpp_abs_diff": float(np.mean(dpp_abs)),
            "mean_x264_delta_bpp": float(np.mean(x264_delta)),
            "mean_coeff_delta_bpp": float(np.mean(coeff_delta)),
            "mean_hybrid_delta_bpp": float(np.mean(hybrid_delta)),
            "rho_coeff_delta_vs_x264": _safe_spearman(coeff_delta, x264_delta),
            "rho_hybrid_delta_vs_x264": _safe_spearman(hybrid_delta, x264_delta),
        }
        coeff_sign = sign_agreement(coeff_delta, x264_delta)
        hybrid_sign = sign_agreement(hybrid_delta, x264_delta)
        row["coeff_sign_agreement"] = float(coeff_sign["agreement"])
        row["coeff_sign_count"] = int(coeff_sign["count"])
        row["hybrid_sign_agreement"] = float(hybrid_sign["agreement"])
        row["hybrid_sign_count"] = int(hybrid_sign["count"])
        results.append(row)
        log(
            f"strength={strength:g} dpp_abs={row['mean_dpp_abs_diff']:.6f} "
            f"rho_coeff={row['rho_coeff_delta_vs_x264']} "
            f"rho_hybrid={row['rho_hybrid_delta_vs_x264']}"
        )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": [float(s) for s in args.strengths],
            "qp": int(args.qp),
            "crf": int(args.crf),
            "alpha": float(args.alpha),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "results": results,
    }
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
