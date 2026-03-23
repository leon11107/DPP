from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.rate_surrogate import extract_structured_rate_features
from eval_virtual_codec_correlation import (
    _build_logger,
    _encoded_frame_shape,
    _load_codec_from_checkpoint,
    _resolve_ffprobe,
    compute_x264_bytes,
)
from eval_virtual_codec_dpp_local_direction import (
    PairItem,
    _safe_spearman,
    build_vimeo_pairs,
    generate_variant_items,
    sign_agreement,
)


def _block_mae_map(x: torch.Tensor, block_size: int) -> torch.Tensor:
    blocks = F.unfold(x.abs(), kernel_size=block_size, stride=block_size)
    return blocks.mean(dim=1)


def _motion_roughness(best_offsets: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    # best_offsets: [B, L, 2]
    offset_map = best_offsets.view(best_offsets.shape[0], grid_h, grid_w, 2)
    rough = torch.zeros(best_offsets.shape[0], grid_h, grid_w, device=best_offsets.device, dtype=best_offsets.dtype)
    if grid_w > 1:
        rough[:, :, 1:] += (offset_map[:, :, 1:, :] - offset_map[:, :, :-1, :]).abs().sum(dim=-1)
        rough[:, :, :-1] += (offset_map[:, :, 1:, :] - offset_map[:, :, :-1, :]).abs().sum(dim=-1)
    if grid_h > 1:
        rough[:, 1:, :] += (offset_map[:, 1:, :, :] - offset_map[:, :-1, :, :]).abs().sum(dim=-1)
        rough[:, :-1, :] += (offset_map[:, 1:, :, :] - offset_map[:, :-1, :, :]).abs().sum(dim=-1)
    return rough.mean(dim=(1, 2))


def _collect_mode_bs_stats(
    *,
    codec: VirtualCodec,
    items: list[PairItem],
    qp: int,
    device: torch.device,
    mode: str,
    block_size: int,
) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    codec.eval()
    codec.entropy.eval()
    with torch.no_grad():
        for item in items:
            cur = torch.from_numpy(
                np.asarray(torchvision_read_gray(item.image_path), dtype=np.float32)
            ).unsqueeze(0).unsqueeze(0).to(device)
            ref = torch.from_numpy(
                np.asarray(torchvision_read_gray(item.reference_path), dtype=np.float32)
            ).unsqueeze(0).unsqueeze(0).to(device)
            previous = ref if mode == "inter" else None
            out = codec(current=cur, previous=previous, qp=qp, mode=mode, block_size=block_size)
            actual_block_size = int(codec.motion.block_size)
            feats = extract_structured_rate_features(out).to_dict()
            block_mae = _block_mae_map(out.motion.residual, block_size=actual_block_size)
            block_zero_1 = (block_mae < (1.0 / 255.0)).float().mean(dim=1)
            block_zero_2 = (block_mae < (2.0 / 255.0)).float().mean(dim=1)
            probs = out.motion.probs
            offsets = out.motion.offsets.to(device=probs.device, dtype=probs.dtype)
            best_idx = probs.argmax(dim=1)
            best_offsets = offsets[best_idx]
            mv_l1 = best_offsets.abs().sum(dim=-1)
            zero_mv_frac = (mv_l1 == 0).float().mean(dim=1)
            skip_like_1 = ((mv_l1 == 0) & (block_mae < (1.0 / 255.0))).float().mean(dim=1)
            skip_like_2 = ((mv_l1 == 0) & (block_mae < (2.0 / 255.0))).float().mean(dim=1)
            roughness = _motion_roughness(
                best_offsets,
                cur.shape[-2] // actual_block_size,
                cur.shape[-1] // actual_block_size,
            )
            rows[int(item.index)] = {
                "coeff_bpp": float(feats["coeff_bpp"][0].cpu().item()),
                "mv_expected_l1": float(feats["mv_expected_l1"][0].cpu().item()),
                "q_hf_abs_mean": float(feats["q_hf_abs_mean"][0].cpu().item()),
                "q_nz_soft_ratio": float(feats["q_nz_soft_ratio"][0].cpu().item()),
                "q_ge2_soft_ratio": float(feats["q_ge2_soft_ratio"][0].cpu().item()),
                "residual_abs_mean": float(feats["residual_abs_mean"][0].cpu().item()),
                "zero_mv_frac": float(zero_mv_frac[0].cpu().item()) if mode == "inter" else 0.0,
                "skip_like_ratio_1": float(skip_like_1[0].cpu().item()) if mode == "inter" else 0.0,
                "skip_like_ratio_2": float(skip_like_2[0].cpu().item()) if mode == "inter" else 0.0,
                "block_zero_ratio_1": float(block_zero_1[0].cpu().item()),
                "block_zero_ratio_2": float(block_zero_2[0].cpu().item()),
                "motion_roughness": float(roughness[0].cpu().item()) if mode == "inter" else 0.0,
                "actual_block_size": float(actual_block_size),
            }
    return rows


def torchvision_read_gray(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _min_over_bs(stats_by_bs: dict[int, dict[str, float]], key: str) -> tuple[float, int]:
    best_bs = min(stats_by_bs, key=lambda bs: stats_by_bs[bs][key])
    return float(stats_by_bs[best_bs][key]), int(best_bs)


def _max_over_bs(stats_by_bs: dict[int, dict[str, float]], key: str) -> tuple[float, int]:
    best_bs = max(stats_by_bs, key=lambda bs: stats_by_bs[bs][key])
    return float(stats_by_bs[best_bs][key]), int(best_bs)


def aggregate_decision_proxies(
    *,
    per_mode_bs: dict[str, dict[int, dict[int, dict[str, float]]]],
    block_sizes: list[int],
) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    indices = sorted(next(iter(per_mode_bs["inter"].values())).keys())
    for idx in indices:
        inter_stats = {bs: per_mode_bs["inter"][bs][idx] for bs in block_sizes}
        intra_stats = {bs: per_mode_bs["intra"][bs][idx] for bs in block_sizes}

        inter_best_coeff, inter_best_coeff_bs = _min_over_bs(inter_stats, "coeff_bpp")
        intra_best_coeff, intra_best_coeff_bs = _min_over_bs(intra_stats, "coeff_bpp")
        inter_best_res, inter_best_res_bs = _min_over_bs(inter_stats, "residual_abs_mean")
        intra_best_res, intra_best_res_bs = _min_over_bs(intra_stats, "residual_abs_mean")
        inter_best_qhf, inter_best_qhf_bs = _min_over_bs(inter_stats, "q_hf_abs_mean")
        intra_best_qhf, intra_best_qhf_bs = _min_over_bs(intra_stats, "q_hf_abs_mean")
        inter_best_qnz, inter_best_qnz_bs = _min_over_bs(inter_stats, "q_nz_soft_ratio")
        intra_best_qnz, intra_best_qnz_bs = _min_over_bs(intra_stats, "q_nz_soft_ratio")

        best_skip_like_1, best_skip_bs_1 = _max_over_bs(inter_stats, "skip_like_ratio_1")
        best_skip_like_2, best_skip_bs_2 = _max_over_bs(inter_stats, "skip_like_ratio_2")
        best_zero_mv, best_zero_mv_bs = _max_over_bs(inter_stats, "zero_mv_frac")
        best_block_zero_1, best_block_zero_bs_1 = _max_over_bs(inter_stats, "block_zero_ratio_1")
        best_block_zero_2, best_block_zero_bs_2 = _max_over_bs(inter_stats, "block_zero_ratio_2")

        out[idx] = {
            "inter_best_coeff_bpp": inter_best_coeff,
            "intra_best_coeff_bpp": intra_best_coeff,
            "mode_gap_coeff_bpp": intra_best_coeff - inter_best_coeff,
            "inter_best_residual_abs_mean": inter_best_res,
            "intra_best_residual_abs_mean": intra_best_res,
            "mode_gap_residual_abs_mean": intra_best_res - inter_best_res,
            "inter_best_qhf_abs_mean": inter_best_qhf,
            "intra_best_qhf_abs_mean": intra_best_qhf,
            "mode_gap_qhf_abs_mean": intra_best_qhf - inter_best_qhf,
            "inter_best_qnz_soft_ratio": inter_best_qnz,
            "intra_best_qnz_soft_ratio": intra_best_qnz,
            "mode_gap_qnz_soft_ratio": intra_best_qnz - inter_best_qnz,
            "inter_partition_coeff_range": float(max(v["coeff_bpp"] for v in inter_stats.values()) - min(v["coeff_bpp"] for v in inter_stats.values())),
            "intra_partition_coeff_range": float(max(v["coeff_bpp"] for v in intra_stats.values()) - min(v["coeff_bpp"] for v in intra_stats.values())),
            "inter_partition_residual_range": float(max(v["residual_abs_mean"] for v in inter_stats.values()) - min(v["residual_abs_mean"] for v in inter_stats.values())),
            "intra_partition_residual_range": float(max(v["residual_abs_mean"] for v in intra_stats.values()) - min(v["residual_abs_mean"] for v in intra_stats.values())),
            "inter_partition_qhf_range": float(max(v["q_hf_abs_mean"] for v in inter_stats.values()) - min(v["q_hf_abs_mean"] for v in inter_stats.values())),
            "intra_partition_qhf_range": float(max(v["q_hf_abs_mean"] for v in intra_stats.values()) - min(v["q_hf_abs_mean"] for v in intra_stats.values())),
            "inter_best_skip_like_ratio_1": best_skip_like_1,
            "inter_best_skip_like_ratio_2": best_skip_like_2,
            "inter_best_zero_mv_frac": best_zero_mv,
            "inter_best_block_zero_ratio_1": best_block_zero_1,
            "inter_best_block_zero_ratio_2": best_block_zero_2,
            "inter_best_motion_roughness": float(min(v["motion_roughness"] for v in inter_stats.values())),
            "inter_best_coeff_bs": float(inter_best_coeff_bs),
            "intra_best_coeff_bs": float(intra_best_coeff_bs),
            "inter_best_res_bs": float(inter_best_res_bs),
            "intra_best_res_bs": float(intra_best_res_bs),
            "inter_best_qhf_bs": float(inter_best_qhf_bs),
            "intra_best_qhf_bs": float(intra_best_qhf_bs),
            "inter_best_qnz_bs": float(inter_best_qnz_bs),
            "intra_best_qnz_bs": float(intra_best_qnz_bs),
            "inter_best_skip_bs_1": float(best_skip_bs_1),
            "inter_best_skip_bs_2": float(best_skip_bs_2),
            "inter_best_zero_mv_bs": float(best_zero_mv_bs),
            "inter_best_block_zero_bs_1": float(best_block_zero_bs_1),
            "inter_best_block_zero_bs_2": float(best_block_zero_bs_2),
        }
    return out


def _summary_row(
    *,
    feature_name: str,
    xs: list[float],
    ys: list[float],
) -> dict[str, float | None]:
    sign = sign_agreement(xs, ys)
    return {
        "feature": feature_name,
        "rho": _safe_spearman(xs, ys),
        "sign_agreement": float(sign["agreement"]),
        "sign_count": int(sign["count"]),
        "mean_feature": float(np.mean(xs)),
        "mean_target": float(np.mean(ys)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Probe whether x264 local-rate behavior is better explained by mode/partition/skip "
            "decision proxies than by simple stage features."
        )
    )
    parser.add_argument("--source-list", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume-entropy", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/vc_decision_proxy"))
    parser.add_argument("--output-prefix", type=str, default="decision_proxy")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--ffmpeg-bin", type=str, default="ffmpeg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    ffprobe_bin = _resolve_ffprobe(args.ffmpeg_bin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device}")

    pairs = build_vimeo_pairs(args.source_list)
    log(f"loaded pairs: {len(pairs)}")
    strengths = [float(s) for s in args.strengths]
    block_sizes = [int(v) for v in args.block_sizes]
    variant_items, diff_by_strength = generate_variant_items(
        pairs=pairs,
        checkpoint=args.checkpoint,
        strengths=strengths,
        out_dir=args.work_dir / "variants",
        device=device,
        log=log,
    )

    codec = VirtualCodec(block_size=8, block_sizes=tuple(sorted(set(block_sizes)))).to(device).eval()
    _load_codec_from_checkpoint(codec, args.resume_entropy, log=lambda msg: None)

    x264_inter_by_strength: dict[float, dict[int, float]] = {}
    x264_intra_by_strength: dict[float, dict[int, float]] = {}
    proxy_by_strength: dict[float, dict[int, dict[str, float]]] = {}

    for strength, items in variant_items.items():
        log(f"x264 encode inter strength={strength:g}")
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
        log(f"x264 encode intra strength={strength:g}")
        intra_bytes = compute_x264_bytes(
            items=items,
            ffmpeg_bin=args.ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            crf=args.crf,
            preset="veryslow",
            workers=max(1, int(args.workers)),
            bitstream_dir=args.work_dir / f"x264_intra_s{strength:g}",
            keep_bitstreams=False,
            vc_mode="intra",
            log=log,
        )
        x264_inter_by_strength[strength] = {
            int(item.index): float(
                inter_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        x264_intra_by_strength[strength] = {
            int(item.index): float(
                intra_bytes[int(item.index)] * 8.0 / (_encoded_frame_shape(item.image_path)[0] * _encoded_frame_shape(item.image_path)[1])
            )
            for item in items
        }
        per_mode_bs: dict[str, dict[int, dict[int, dict[str, float]]]] = {"inter": {}, "intra": {}}
        for mode in ("inter", "intra"):
            for bs in block_sizes:
                log(f"collect vc stats strength={strength:g} mode={mode} bs={bs}")
                per_mode_bs[mode][bs] = _collect_mode_bs_stats(
                    codec=codec,
                    items=items,
                    qp=args.qp,
                    device=device,
                    mode=mode,
                    block_size=bs,
                )
        proxy_by_strength[strength] = aggregate_decision_proxies(per_mode_bs=per_mode_bs, block_sizes=block_sizes)

    feature_names = sorted(next(iter(proxy_by_strength[strengths[0]].values())).keys())
    identity_results: list[dict[str, float | None | str]] = []
    base_inter = x264_inter_by_strength[strengths[0]]
    base_intra = x264_intra_by_strength[strengths[0]]
    x264_mode_gap = [float(base_intra[idx] - base_inter[idx]) for idx in sorted(base_inter.keys())]
    for feature_name in feature_names:
        xs = [float(proxy_by_strength[strengths[0]][idx][feature_name]) for idx in sorted(base_inter.keys())]
        row = _summary_row(feature_name=feature_name, xs=xs, ys=x264_mode_gap)
        identity_results.append({"analysis": "identity_mode_gap", **row})
        log(f"identity_mode_gap feature={feature_name} rho={row['rho']} sign={row['sign_agreement']}")

    delta_results: list[dict[str, float | None | str]] = []
    base_proxy = proxy_by_strength[strengths[0]]
    for strength in strengths[1:]:
        cur_inter = x264_inter_by_strength[strength]
        target = [float(cur_inter[idx] - base_inter[idx]) for idx in sorted(base_inter.keys())]
        for feature_name in feature_names:
            xs = [
                float(proxy_by_strength[strength][idx][feature_name] - base_proxy[idx][feature_name])
                for idx in sorted(base_inter.keys())
            ]
            row = _summary_row(feature_name=feature_name, xs=xs, ys=target)
            delta_results.append({"analysis": f"local_inter_delta_s{strength:g}", "strength": float(strength), **row})
            log(f"local_inter_delta strength={strength:g} feature={feature_name} rho={row['rho']} sign={row['sign_agreement']}")

    aggregate: dict[str, dict[str, float | None]] = {}
    for feature_name in feature_names:
        rhos = [
            float(row["rho"])
            for row in delta_results
            if row["feature"] == feature_name and row["rho"] is not None
        ]
        aggregate[feature_name] = {
            "mean_local_delta_rho": float(np.mean(rhos)) if rhos else None,
        }

    summary = {
        "settings": {
            "source_list": str(args.source_list),
            "checkpoint": str(args.checkpoint),
            "resume_entropy": str(args.resume_entropy),
            "work_dir": str(args.work_dir),
            "output_prefix": args.output_prefix,
            "strengths": strengths,
            "block_sizes": block_sizes,
            "qp": int(args.qp),
            "crf": int(args.crf),
            "ffmpeg_bin": args.ffmpeg_bin,
            "ffprobe_bin": ffprobe_bin,
            "workers": int(args.workers),
        },
        "identity_mode_gap_results": identity_results,
        "local_delta_results": delta_results,
        "aggregate": aggregate,
        "mean_abs_diff_by_strength": {
            f"{strength:g}": float(np.mean(list(diff_by_strength[strength].values()))) for strength in strengths
        },
    }

    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    csv_rows = identity_results + delta_results
    csv_path = args.work_dir / f"{args.output_prefix}.results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in csv_rows for k in row.keys()}))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
