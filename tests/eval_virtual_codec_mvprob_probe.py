from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_dpp_local_direction import (
    _safe_spearman,
    build_vimeo_pairs,
    generate_variant_items,
    sign_agreement,
)


def _load_gray(path: Path) -> torch.Tensor:
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _config_specs() -> list[tuple[str, dict[str, object]]]:
    return [
        ("current_default", {}),
        ("soft_top9", {"motion_hard": False, "motion_topk": 9}),
    ]


def _collect_inter_stats(
    *,
    codec: VirtualCodec,
    items: list,
    qp: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> dict[int, dict[str, float]]:
    cur = torch.stack([_load_gray(item.image_path) for item in items], dim=0)
    ref = torch.stack([_load_gray(item.reference_path) for item in items], dim=0)
    loader = DataLoader(TensorDataset(cur, ref), batch_size=batch_size, shuffle=False, num_workers=0)
    rows: dict[int, dict[str, float]] = {}
    offset = 0
    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for batch, refs in loader:
            batch = batch.to(device)
            refs = refs.to(device)
            out = codec(current=batch, previous=refs, qp=qp, mode="inter", block_size=block_size)
            probs = out.motion.probs.detach()
            max_prob = probs.max(dim=1).values.mean(dim=1)
            entropy = -(probs.clamp_min(1e-9) * probs.clamp_min(1e-9).log()).sum(dim=1).mean(dim=1)
            eff_support = entropy.exp()
            top2 = probs.topk(k=min(2, probs.shape[1]), dim=1).values
            if top2.shape[1] >= 2:
                top1_margin = (top2[:, 0] - top2[:, 1]).mean(dim=1)
            else:
                top1_margin = top2[:, 0].mean(dim=1)
            support_1e3 = (probs > 1e-3).float().sum(dim=1).mean(dim=1)

            offsets = out.motion.offsets.to(device=probs.device, dtype=probs.dtype)
            exp_offsets = (probs.unsqueeze(-1) * offsets.view(1, offsets.shape[0], 1, 2)).sum(dim=1)
            mv_expected_l1 = exp_offsets.abs().sum(dim=-1).mean(dim=1)
            best_idx = probs.argmax(dim=1)
            best_offsets = offsets[best_idx]
            zero_mv_frac = (best_offsets.abs().sum(dim=-1) == 0).float().mean(dim=1)
            coeff_bpp = out.entropy.bpp.detach()

            for i in range(batch.shape[0]):
                item = items[offset + i]
                rows[int(item.index)] = {
                    "coeff_bpp": float(coeff_bpp[i].cpu().item()),
                    "mean_max_prob": float(max_prob[i].cpu().item()),
                    "mean_entropy": float(entropy[i].cpu().item()),
                    "effective_support": float(eff_support[i].cpu().item()),
                    "top1_margin": float(top1_margin[i].cpu().item()),
                    "support_gt_1e3": float(support_1e3[i].cpu().item()),
                    "mv_expected_l1": float(mv_expected_l1[i].cpu().item()),
                    "zero_mv_frac": float(zero_mv_frac[i].cpu().item()),
                }
            offset += batch.shape[0]
    return rows


def _summary(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    sign = sign_agreement(xs, ys)
    return {
        "rho": _safe_spearman(xs, ys),
        "sign_agreement": float(sign["agreement"]),
        "sign_count": int(sign["count"]),
        "mean_feature": float(np.mean(xs)),
        "mean_target": float(np.mean(ys)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Probe whether inter motion probabilities are too uniform around a real DPP checkpoint, "
            "and compare current default vs hard=false, topk=9."
        )
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_mvprob_probe"))
    parser.add_argument("--output-prefix", type=str, default="mvprob_probe")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    strengths = [float(v) for v in args.strengths]
    pairs = build_vimeo_pairs(args.source_list)
    log(f"loaded pairs: {len(pairs)}")
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=strengths,
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    x264_by_strength: dict[float, dict[int, float]] = {}
    for strength, items in variant_items.items():
        log(f"x264 encode strength={strength:g}")
        inter_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_inter_s{strength:g}",
            keep_bitstreams=False,
            vc_mode="inter",
            log=log,
        )
        x264_by_strength[strength] = {
            int(item.index): float(
                inter_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }

    config_results: list[dict[str, object]] = []
    csv_rows: list[dict[str, object]] = []
    for name, cfg in _config_specs():
        log(f"probe config={name}")
        codec = VirtualCodec(
            block_size=args.block_size,
            block_sizes=(args.block_size,),
            **cfg,
        ).to(device).eval()
        _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

        stats_by_strength: dict[float, dict[int, dict[str, float]]] = {}
        for strength, items in variant_items.items():
            stats_by_strength[strength] = _collect_inter_stats(
                codec=codec,
                items=items,
                qp=args.qp,
                batch_size=args.batch_size,
                block_size=args.block_size,
                device=device,
            )

        base_strength = strengths[0]
        base_stats = stats_by_strength[base_strength]
        idxs = sorted(base_stats.keys())
        identity = {
            "mean_max_prob": float(np.mean([base_stats[idx]["mean_max_prob"] for idx in idxs])),
            "mean_entropy": float(np.mean([base_stats[idx]["mean_entropy"] for idx in idxs])),
            "effective_support": float(np.mean([base_stats[idx]["effective_support"] for idx in idxs])),
            "top1_margin": float(np.mean([base_stats[idx]["top1_margin"] for idx in idxs])),
            "support_gt_1e3": float(np.mean([base_stats[idx]["support_gt_1e3"] for idx in idxs])),
            "mv_expected_l1": float(np.mean([base_stats[idx]["mv_expected_l1"] for idx in idxs])),
            "zero_mv_frac": float(np.mean([base_stats[idx]["zero_mv_frac"] for idx in idxs])),
            "coeff_bpp": float(np.mean([base_stats[idx]["coeff_bpp"] for idx in idxs])),
        }

        deltas: dict[str, dict[str, float | None]] = {}
        for strength in strengths[1:]:
            target = [x264_by_strength[strength][idx] - x264_by_strength[base_strength][idx] for idx in idxs]
            for key in ("coeff_bpp", "mean_max_prob", "mean_entropy", "effective_support", "top1_margin", "mv_expected_l1", "zero_mv_frac"):
                xs = [stats_by_strength[strength][idx][key] - base_stats[idx][key] for idx in idxs]
                row = _summary(xs, target)
                row["mean_abs_diff"] = float(np.mean(list(diff_by_strength[strength].values())))
                deltas[f"s{strength:g}_{key}"] = row
                csv_rows.append(
                    {
                        "config": name,
                        "strength": float(strength),
                        "feature": key,
                        **row,
                    }
                )

        # Aggregate over strengths for the most relevant features.
        aggregate = {}
        for key in ("coeff_bpp", "mean_max_prob", "mean_entropy", "effective_support", "top1_margin", "mv_expected_l1", "zero_mv_frac"):
            rhos = [
                deltas[f"s{strength:g}_{key}"]["rho"]
                for strength in strengths[1:]
                if deltas[f"s{strength:g}_{key}"]["rho"] is not None
            ]
            aggregate[key] = {
                "mean_strength_rho": None if len(rhos) == 0 else float(np.mean(rhos)),
            }

        config_results.append(
            {
                "name": name,
                "params": cfg,
                "identity": identity,
                "aggregate": aggregate,
                "per_strength": deltas,
            }
        )
        log(
            f"config={name} maxp={identity['mean_max_prob']:.4f} ent={identity['mean_entropy']:.4f} "
            f"eff={identity['effective_support']:.2f} margin={identity['top1_margin']:.4f} "
            f"rho_coeff={aggregate['coeff_bpp']['mean_strength_rho']} rho_maxp={aggregate['mean_max_prob']['mean_strength_rho']}"
        )

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": strengths,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "block_size": int(args.block_size),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
            "batch_size": int(args.batch_size),
        },
        "configs": config_results,
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        fieldnames = sorted({k for row in csv_rows for k in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
