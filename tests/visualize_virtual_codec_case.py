from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dpp.virtual_codec.codec import VirtualCodec
from eval_virtual_codec_correlation import (
    _load_codec_from_checkpoint,
    _load_image_tensor,
    prepare_abc_images,
)


def save_luma(path: Path, tensor: torch.Tensor, normalize: bool = False) -> None:
    array = tensor.detach().squeeze().cpu().numpy().astype(np.float32)
    if normalize:
        array = array - array.min()
        array = array / max(float(array.max()), 1e-8)
    array = np.clip(array, 0.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((array * 255.0).round().astype(np.uint8), mode="L").save(path)


def save_signed_map(path: Path, tensor: torch.Tensor) -> None:
    array = tensor.detach().squeeze().cpu().numpy().astype(np.float32)
    scale = max(float(np.max(np.abs(array))), 1e-8)
    array = np.clip(array / scale, -1.0, 1.0)
    rgb = np.zeros((*array.shape, 3), dtype=np.uint8)
    pos = np.clip(array, 0.0, 1.0)
    neg = np.clip(-array, 0.0, 1.0)
    rgb[..., 0] = (pos * 255.0).round().astype(np.uint8)
    rgb[..., 1] = ((1.0 - np.maximum(pos, neg)) * 64.0).round().astype(np.uint8)
    rgb[..., 2] = (neg * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path)


def upsample_block_map(block_map: torch.Tensor, block_size: int) -> torch.Tensor:
    return block_map.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)


def draw_motion_vectors(
    background_path: Path,
    block_size: int,
    probs: torch.Tensor,
    offsets: torch.Tensor,
    output_path: Path,
    *,
    arrow_scale: float = 2.0,
    draw_every: int = 2,
) -> dict[str, float]:
    image = Image.open(background_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    frame_h, frame_w = image.height, image.width
    blocks_h = frame_h // block_size
    blocks_w = frame_w // block_size
    best_idx = probs[0].argmax(dim=0)
    best_offsets = offsets[best_idx].to(dtype=torch.float32).cpu().numpy()
    if blocks_h * blocks_w != best_offsets.shape[0]:
        raise ValueError("block count mismatch for motion visualization")
    for by in range(0, blocks_h, max(1, draw_every)):
        for bx in range(0, blocks_w, max(1, draw_every)):
            bidx = by * blocks_w + bx
            dy, dx = best_offsets[bidx]
            x0 = bx * block_size + block_size / 2.0
            y0 = by * block_size + block_size / 2.0
            x1 = x0 + float(dx) * arrow_scale
            y1 = y0 + float(dy) * arrow_scale
            draw.line((x0, y0, x1, y1), fill=(255, 64, 64), width=1)
            r = 1.5
            draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=(64, 255, 64))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    best_offsets_t = torch.from_numpy(best_offsets)
    mv_l1 = best_offsets_t.abs().sum(dim=1).float()
    return {
        "mv_l1_mean": float(mv_l1.mean().item()),
        "zero_mv_frac": float((mv_l1 == 0).float().mean().item()),
    }


def mode_report(
    *,
    mode: str,
    codec: VirtualCodec,
    cur_y: torch.Tensor,
    ref_y: torch.Tensor,
    cur_path: Path,
    ref_path: Path,
    out_dir: Path,
    qp: int,
) -> dict[str, object]:
    previous = ref_y if mode == "inter" else None
    codec_out = codec(cur_y, previous=previous, qp=qp, mode=mode)
    background = ref_path if mode == "inter" else cur_path
    motion_stats = draw_motion_vectors(
        background,
        block_size=int(codec.motion.block_size),
        probs=codec_out.motion.probs.detach().cpu(),
        offsets=codec_out.motion.offsets.detach().cpu(),
        output_path=out_dir / f"{mode}_motion_vectors.png",
    )
    predicted = codec_out.motion.predicted.detach()
    residual_abs = codec_out.motion.residual.detach().abs()
    baseline_abs = (cur_y - ref_y).abs() if mode == "inter" else cur_y.abs()
    q_abs = codec_out.transform.quantized_subbands.detach().abs()
    q_zero_ratio_map = (q_abs < 0.5).float().mean(dim=1, keepdim=True)
    q_hf_abs_map = q_abs[:, 1:].mean(dim=1, keepdim=True)
    q_dc_abs_map = q_abs[:, 0:1]

    save_luma(out_dir / f"{mode}_predicted.png", predicted)
    save_luma(out_dir / f"{mode}_residual_abs.png", residual_abs, normalize=True)
    save_luma(out_dir / f"{mode}_baseline_abs.png", baseline_abs, normalize=True)
    save_luma(
        out_dir / f"{mode}_qzero_map.png",
        upsample_block_map(q_zero_ratio_map, block_size=4)[..., : cur_y.shape[-2], : cur_y.shape[-1]],
    )
    save_luma(
        out_dir / f"{mode}_qhf_map.png",
        upsample_block_map(q_hf_abs_map, block_size=4)[..., : cur_y.shape[-2], : cur_y.shape[-1]],
        normalize=True,
    )
    save_luma(
        out_dir / f"{mode}_qdc_map.png",
        upsample_block_map(q_dc_abs_map, block_size=4)[..., : cur_y.shape[-2], : cur_y.shape[-1]],
        normalize=True,
    )

    return {
        "virtual_bpp": float(codec_out.entropy.bpp.mean().item()),
        "residual_abs_mean": float(residual_abs.mean().item()),
        "baseline_abs_mean": float(baseline_abs.mean().item()),
        "prediction_gain_abs": float(1.0 - residual_abs.mean().item() / max(float(baseline_abs.mean().item()), 1e-9)),
        "q_zero_ratio": float(q_zero_ratio_map.mean().item()),
        "q_hf_abs_mean": float(q_hf_abs_map.mean().item()),
        "q_dc_abs_mean": float(q_dc_abs_map.mean().item()),
        **motion_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a single Virtual Codec case for intra/inter comparison.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/virtual_codec_case_vis"))
    parser.add_argument("--output-prefix", type=str, default="case")
    parser.add_argument("--resume-entropy", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-per-group", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blur-radius", type=float, default=1.5)
    parser.add_argument("--noise-sigma", type=float, default=0.08)
    parser.add_argument("--qp", type=int, default=18)
    parser.add_argument("--case-index", type=int, default=28)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.work_dir / "prepared"
    items = prepare_abc_images(
        source_dir=args.source_dir,
        out_dir=prepared_dir,
        num_per_group=args.num_per_group,
        blur_radius=args.blur_radius,
        noise_sigma=args.noise_sigma,
        seed=args.seed,
        resize=None,
        vc_mode="inter",
        log=lambda msg: None,
    )
    item = next((it for it in items if int(it.index) == int(args.case_index)), None)
    if item is None:
        raise ValueError(f"case-index {args.case_index} not found")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = VirtualCodec().to(device).eval()
    if args.checkpoint is not None:
        _load_codec_from_checkpoint(codec, args.checkpoint, lambda msg: None)
    if args.resume_entropy is not None:
        _load_codec_from_checkpoint(codec, args.resume_entropy, lambda msg: None)

    cur_y = _load_image_tensor(item.image_path).unsqueeze(0).to(device)
    ref_y = _load_image_tensor(item.reference_path).unsqueeze(0).to(device)

    case_dir = args.work_dir / f"{args.output_prefix}_{args.case_index:04d}"
    case_dir.mkdir(parents=True, exist_ok=True)
    Image.open(item.image_path).save(case_dir / "current.png")
    Image.open(item.reference_path).save(case_dir / "reference.png")

    with torch.no_grad():
        intra = mode_report(
            mode="intra",
            codec=codec,
            cur_y=cur_y,
            ref_y=ref_y,
            cur_path=item.image_path,
            ref_path=item.reference_path,
            out_dir=case_dir,
            qp=args.qp,
        )
        inter = mode_report(
            mode="inter",
            codec=codec,
            cur_y=cur_y,
            ref_y=ref_y,
            cur_path=item.image_path,
            ref_path=item.reference_path,
            out_dir=case_dir,
            qp=args.qp,
        )
        inter_out = codec(cur_y, previous=ref_y, qp=args.qp, mode="inter")
        intra_out = codec(cur_y, previous=None, qp=args.qp, mode="intra")
        residual_diff = inter_out.motion.residual.detach().abs() - intra_out.motion.residual.detach().abs()
        save_signed_map(case_dir / "residual_abs_diff_inter_minus_intra.png", residual_diff)
        q_hf_inter = inter_out.transform.quantized_subbands.detach().abs()[:, 1:].mean(dim=1, keepdim=True)
        q_hf_intra = intra_out.transform.quantized_subbands.detach().abs()[:, 1:].mean(dim=1, keepdim=True)
        hf_diff = upsample_block_map(q_hf_inter - q_hf_intra, block_size=4)[..., : cur_y.shape[-2], : cur_y.shape[-1]]
        save_signed_map(case_dir / "qhf_diff_inter_minus_intra.png", hf_diff)
        q_zero_inter = (inter_out.transform.quantized_subbands.detach().abs() < 0.5).float().mean(dim=1, keepdim=True)
        q_zero_intra = (intra_out.transform.quantized_subbands.detach().abs() < 0.5).float().mean(dim=1, keepdim=True)
        qzero_diff = upsample_block_map(q_zero_inter - q_zero_intra, block_size=4)[..., : cur_y.shape[-2], : cur_y.shape[-1]]
        save_signed_map(case_dir / "qzero_diff_inter_minus_intra.png", qzero_diff)

    report = {
        "case_index": int(item.index),
        "group": item.group,
        "source_path": item.source_path,
        "current_path": str(item.image_path),
        "reference_path": str(item.reference_path),
        "qp": int(args.qp),
        "intra": intra,
        "inter": inter,
        "outputs": {
            "case_dir": str(case_dir),
            "current_png": str(case_dir / "current.png"),
            "reference_png": str(case_dir / "reference.png"),
            "intra_motion_vectors": str(case_dir / "intra_motion_vectors.png"),
            "inter_motion_vectors": str(case_dir / "inter_motion_vectors.png"),
            "intra_residual_abs": str(case_dir / "intra_residual_abs.png"),
            "inter_residual_abs": str(case_dir / "inter_residual_abs.png"),
            "residual_abs_diff_inter_minus_intra": str(case_dir / "residual_abs_diff_inter_minus_intra.png"),
            "intra_qhf_map": str(case_dir / "intra_qhf_map.png"),
            "inter_qhf_map": str(case_dir / "inter_qhf_map.png"),
            "qhf_diff_inter_minus_intra": str(case_dir / "qhf_diff_inter_minus_intra.png"),
            "intra_qzero_map": str(case_dir / "intra_qzero_map.png"),
            "inter_qzero_map": str(case_dir / "inter_qzero_map.png"),
            "qzero_diff_inter_minus_intra": str(case_dir / "qzero_diff_inter_minus_intra.png"),
        },
    }
    report_path = case_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
