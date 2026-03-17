from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from dpp.models.perceptual import KonIQPerceptualModel, total_variation_distance
from dpp.models.preprocessor import DPPPreprocessor
from dpp.virtual_codec.codec import VirtualCodec
from dpp.virtual_codec.motion import MotionPredictor


def load_luma_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)


def load_rgb_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def mos_distribution_from_luma(luma: torch.Tensor, sigma: float = 0.75) -> torch.Tensor:
    mean_luma = float(luma.mean().detach().cpu().item())
    score = 1.0 + 4.0 * mean_luma
    bins = torch.arange(1, 6, dtype=luma.dtype, device=luma.device)
    logits = -0.5 * ((bins - score) / sigma) ** 2
    probs = torch.softmax(logits, dim=0)
    return probs.unsqueeze(0)


def save_luma_tensor(tensor: torch.Tensor, output_path: Path) -> None:
    img = (tensor.detach().squeeze().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="L").save(output_path)


def fit_entropy_model(
    codec: VirtualCodec,
    quantized_subbands: torch.Tensor,
    steps: int,
    lr: float,
    rel_tol: float,
    patience: int,
) -> dict[str, float | int | bool]:
    codec.entropy.train()
    optimizer = torch.optim.Adam(codec.entropy.parameters(), lr=lr)
    start_loss = None
    prev_loss = None
    no_improve = 0
    ran_steps = 0
    converged = False
    final_loss = 0.0
    for step in range(max(1, steps)):
        out = codec.entropy(quantized_subbands)
        loss = out.rate_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        cur = float(loss.detach().cpu())
        if start_loss is None:
            start_loss = cur
        final_loss = cur
        ran_steps = step + 1
        if prev_loss is not None:
            rel = abs(prev_loss - cur) / max(abs(prev_loss), 1e-8)
            if rel < rel_tol:
                no_improve += 1
            else:
                no_improve = 0
            if no_improve >= max(1, patience):
                converged = True
                break
        prev_loss = cur
    return {
        "entropy_fit_steps_run": int(ran_steps),
        "entropy_fit_start_rate_loss": float(0.0 if start_loss is None else start_loss),
        "entropy_fit_final_rate_loss": float(final_loss),
        "entropy_fit_converged": bool(converged),
    }


def estimate_block_rate_map(codec: VirtualCodec, quantized_subbands: torch.Tensor) -> torch.Tensor:
    codec.entropy.eval()
    with torch.no_grad():
        z = codec.entropy.divisive_normalize(quantized_subbands)
        b, c, h, w = z.shape
        values = z.permute(0, 2, 3, 1).reshape(-1, c, 1)
        probs = codec.entropy._likelihood(values).reshape(b, h, w, c).permute(0, 3, 1, 2)
        bits = -torch.log2(probs.clamp_min(1e-9))
        return bits.sum(dim=1, keepdim=True)


def upsample_block_map(block_map: torch.Tensor, block_size: int) -> torch.Tensor:
    return block_map.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1)


def aggregate_rate_map_4x4_to_16x16(block_rate_map: torch.Tensor) -> torch.Tensor:
    b, c, h, w = block_rate_map.shape
    pad_h = (-h) % 4
    pad_w = (-w) % 4
    if pad_h > 0 or pad_w > 0:
        block_rate_map = F.pad(block_rate_map, (0, pad_w, 0, pad_h), mode="replicate")
    _, _, hp, wp = block_rate_map.shape
    return block_rate_map.reshape(b, c, hp // 4, 4, wp // 4, 4).sum(dim=(3, 5))


def draw_motion_vectors(
    prev_path: Path,
    motion: MotionPredictor,
    probs: torch.Tensor,
    offsets: torch.Tensor,
    output_path: Path,
    arrow_scale: float = 2.0,
    draw_every: int = 1,
) -> None:
    prev_img = Image.open(prev_path).convert("RGB")
    draw = ImageDraw.Draw(prev_img)
    block = int(motion.block_size)
    # Derive spatial block layout from frame shape and block size.
    frame_h, frame_w = prev_img.height, prev_img.width
    blocks_h = frame_h // block
    blocks_w = frame_w // block
    if blocks_h * blocks_w != probs.shape[-1]:
        raise ValueError("block count mismatch between motion probs and frame size")

    best_idx = probs[0].argmax(dim=0)
    best_offsets = offsets[best_idx].to(dtype=torch.float32).cpu().numpy()  # [N,2] dy,dx

    for by in range(0, blocks_h, max(1, draw_every)):
        for bx in range(0, blocks_w, max(1, draw_every)):
            bidx = by * blocks_w + bx
            dy, dx = best_offsets[bidx]
            x0 = bx * block + block / 2.0
            y0 = by * block + block / 2.0
            x1 = x0 + float(dx) * arrow_scale
            y1 = y0 + float(dy) * arrow_scale
            draw.line((x0, y0, x1, y1), fill=(255, 64, 64), width=1)
            r = 1.5
            draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=(64, 255, 64))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prev_img.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mv-prev",
        type=Path,
        default=Path(r"H:/dataset/vimeo_triplet/sequences/00004/0008/im1.png"),
    )
    parser.add_argument(
        "--mv-cur",
        type=Path,
        default=Path(r"H:/dataset/vimeo_triplet/sequences/00004/0008/im2.png"),
    )
    parser.add_argument(
        "--mv-output",
        type=Path,
        default=Path("artifacts/mv_vis_00004_0008_im2_on_im1.png"),
    )
    parser.add_argument(
        "--mv-comp-output",
        type=Path,
        default=Path("artifacts/mv_comp_00004_0008_im2_from_im1.png"),
    )
    parser.add_argument(
        "--mv-residual-output",
        type=Path,
        default=Path("artifacts/mv_residual_00004_0008_im2_minus_comp.png"),
    )
    parser.add_argument(
        "--mv-cur-prev-diff-output",
        type=Path,
        default=Path("artifacts/mv_diff_00004_0008_im2_minus_im1.png"),
    )
    parser.add_argument(
        "--intra-mv-output",
        type=Path,
        default=Path("artifacts/mv_intra_vis_00004_0008_im2_on_im2.png"),
    )
    parser.add_argument(
        "--intra-mv-comp-output",
        type=Path,
        default=Path("artifacts/mv_intra_comp_00004_0008_im2_from_im2.png"),
    )
    parser.add_argument(
        "--intra-mv-residual-output",
        type=Path,
        default=Path("artifacts/mv_intra_residual_00004_0008_im2_minus_comp.png"),
    )
    parser.add_argument("--mv-arrow-scale", type=float, default=2.0)
    parser.add_argument("--mv-draw-every", type=int, default=2)
    parser.add_argument("--search-radius", type=int, default=12)
    parser.add_argument("--qp", type=int, default=30)
    parser.add_argument("--entropy-fit-steps", type=int, default=5000)
    parser.add_argument("--entropy-fit-lr", type=float, default=1e-3)
    parser.add_argument("--entropy-fit-rel-tol", type=float, default=1e-4)
    parser.add_argument("--entropy-fit-patience", type=int, default=25)
    parser.add_argument(
        "--rate-map-output",
        type=Path,
        default=Path("artifacts/rate_map_00004_0008_im2_inter.png"),
    )
    parser.add_argument(
        "--intra-rate-map-output",
        type=Path,
        default=Path("artifacts/rate_map_00004_0008_im2_intra.png"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {
        "input_prev": str(args.mv_prev),
        "input_cur": str(args.mv_cur),
    }
    if not args.mv_prev.exists() or not args.mv_cur.exists():
        report["mv_visualization"] = None
        report["mv_error"] = "mv-prev or mv-cur path does not exist"
        print(json.dumps(report, indent=2))
        return

    prev_luma = load_luma_tensor(args.mv_prev, device)
    cur_luma = load_luma_tensor(args.mv_cur, device)
    cur_rgb = load_rgb_tensor(args.mv_cur, device)

    # inter 
    motion = MotionPredictor(block_size=8, search_radius=args.search_radius, hard=True, topk=0, temperature=4, motion_bias=0.0).to(device)
    motion_cur = cur_luma.clone().requires_grad_(True)
    motion_out = motion.forward_inter(motion_cur, prev_luma)
    motion_loss = motion_out.residual.square().mean()
    motion_loss.backward()
    report["motion_bp"] = bool(motion_cur.grad is not None)
    report["motion_alignment_mae"] = float(motion_out.residual.abs().mean().detach().cpu())
    report["motion_alignment_mse"] = float(motion_out.residual.square().mean().detach().cpu())

    motion_intra_cur = cur_luma.clone().requires_grad_(True)
    motion_intra_out = motion.forward_intra(motion_intra_cur)
    motion_intra_loss = motion_intra_out.residual.square().mean()
    motion_intra_loss.backward()
    report["motion_intra_bp"] = bool(motion_intra_cur.grad is not None)
    report["motion_intra_alignment_mae"] = float(motion_intra_out.residual.abs().mean().detach().cpu())
    report["motion_intra_alignment_mse"] = float(motion_intra_out.residual.square().mean().detach().cpu())
    
    codec = VirtualCodec(search_radius=args.search_radius).to(device)
    codec.train()
    codec_cur = cur_luma.clone().requires_grad_(True)
    codec_out = codec(codec_cur, previous=prev_luma, qp=args.qp, mode="inter")
    total = codec_out.reconstructed.mean() + codec_out.entropy.rate_loss
    total.backward()
    report["codec_bp"] = bool(codec_cur.grad is not None)
    report["entropy_rate"] = float(codec_out.entropy.rate_loss.detach().cpu())

    preprocessor = DPPPreprocessor().to(device)
    x = cur_luma.clone().requires_grad_(True)
    y = preprocessor(x)
    y.mean().backward()
    report["preprocessor_bp"] = bool(x.grad is not None)

    perceptual = KonIQPerceptualModel(pretrained=False).to(device)
    rgb = cur_rgb.clone().requires_grad_(True)
    target = mos_distribution_from_luma(cur_luma)
    out = perceptual(rgb)
    p_loss = total_variation_distance(out.probs, target)
    p_loss.backward()
    report["perceptual_bp"] = bool(rgb.grad is not None)
    report["perceptual_prob_sum"] = float(out.probs[0].sum().detach().cpu())
    report["perceptual_tv_loss"] = float(p_loss.detach().cpu())

    mv_out = motion_out
    draw_motion_vectors(
        prev_path=args.mv_prev,
        motion=motion,
        probs=mv_out.probs.detach().cpu(),
        offsets=mv_out.offsets.detach().cpu(),
        output_path=args.mv_output,
        arrow_scale=args.mv_arrow_scale,
        draw_every=args.mv_draw_every,
    )
    save_luma_tensor(mv_out.predicted, args.mv_comp_output)
    cur_prev_diff = (cur_luma - prev_luma).abs()
    save_luma_tensor(cur_prev_diff, args.mv_cur_prev_diff_output)
    residual_abs = (cur_luma - mv_out.predicted).abs()
    residual_vis = residual_abs / residual_abs.amax().clamp_min(1e-8)
    save_luma_tensor(residual_vis, args.mv_residual_output)
    best_idx = mv_out.probs[0].argmax(dim=0)
    best_offsets = mv_out.offsets[best_idx].to(dtype=torch.float32)
    report["mv_visualization"] = str(args.mv_output)
    report["mv_compensation"] = str(args.mv_comp_output)
    report["mv_cur_prev_diff"] = str(args.mv_cur_prev_diff_output)
    report["mv_residual_visualization"] = str(args.mv_residual_output)
    report["mv_blocks"] = int(best_offsets.shape[0])
    report["mv_mean_abs_dy"] = float(best_offsets[:, 0].abs().mean().cpu())
    report["mv_mean_abs_dx"] = float(best_offsets[:, 1].abs().mean().cpu())
    report["mv_compensated_mae"] = float((cur_luma - mv_out.predicted).abs().mean().detach().cpu())
    report["mv_compensated_mse"] = float((cur_luma - mv_out.predicted).square().mean().detach().cpu())
    report["mv_cur_prev_mae"] = float((cur_luma - prev_luma).abs().mean().cpu())

    intra_mv_out = motion_intra_out
    draw_motion_vectors(
        prev_path=args.mv_cur,
        motion=motion,
        probs=intra_mv_out.probs.detach().cpu(),
        offsets=intra_mv_out.offsets.detach().cpu(),
        output_path=args.intra_mv_output,
        arrow_scale=args.mv_arrow_scale,
        draw_every=args.mv_draw_every,
    )
    save_luma_tensor(intra_mv_out.predicted, args.intra_mv_comp_output)
    intra_residual_abs = (cur_luma - intra_mv_out.predicted).abs()
    intra_residual_vis = intra_residual_abs / intra_residual_abs.amax().clamp_min(1e-8)
    save_luma_tensor(intra_residual_vis, args.intra_mv_residual_output)
    intra_best_idx = intra_mv_out.probs[0].argmax(dim=0)
    intra_best_offsets = intra_mv_out.offsets[intra_best_idx].to(dtype=torch.float32)
    report["intra_mv_visualization"] = str(args.intra_mv_output)
    report["intra_mv_compensation"] = str(args.intra_mv_comp_output)
    report["intra_mv_residual_visualization"] = str(args.intra_mv_residual_output)
    report["intra_mv_blocks"] = int(intra_best_offsets.shape[0])
    report["intra_mv_mean_abs_dy"] = float(intra_best_offsets[:, 0].abs().mean().cpu())
    report["intra_mv_mean_abs_dx"] = float(intra_best_offsets[:, 1].abs().mean().cpu())
    report["intra_mv_compensated_mae"] = float((cur_luma - intra_mv_out.predicted).abs().mean().detach().cpu())
    report["intra_mv_compensated_mse"] = float((cur_luma - intra_mv_out.predicted).square().mean().detach().cpu())

    with torch.no_grad():
        fitted_motion_inter = codec.motion.forward_inter(cur_luma, prev_luma)
        fitted_transform_inter = codec.transform(fitted_motion_inter.residual, qp=args.qp)
        fitted_motion_intra = codec.motion.forward_intra(cur_luma)
        fitted_transform_intra = codec.transform(fitted_motion_intra.residual, qp=args.qp)
        fit_subbands = torch.cat(
            [
                fitted_transform_inter.quantized_subbands.detach(),
                fitted_transform_intra.quantized_subbands.detach(),
            ],
            dim=0,
        )
    report.update(
        fit_entropy_model(
            codec=codec,
            quantized_subbands=fit_subbands,
            steps=args.entropy_fit_steps,
            lr=args.entropy_fit_lr,
            rel_tol=args.entropy_fit_rel_tol,
            patience=args.entropy_fit_patience,
        )
    )
    inter_block_rate_map = estimate_block_rate_map(codec, fitted_transform_inter.quantized_subbands.detach())
    inter_macro_rate_map = aggregate_rate_map_4x4_to_16x16(inter_block_rate_map)
    report["inter_rate_unit"] = "16x16"
    report["inter_rate_map_h16"] = int(inter_macro_rate_map.shape[-2])
    report["inter_rate_map_w16"] = int(inter_macro_rate_map.shape[-1])
    report["inter_rate_map_mean_bits"] = float(inter_macro_rate_map.mean().cpu())
    report["inter_rate_map_max_bits"] = float(inter_macro_rate_map.max().cpu())
    inter_normalized = inter_macro_rate_map - inter_macro_rate_map.amin(dim=(-2, -1), keepdim=True)
    inter_normalized = inter_normalized / inter_normalized.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    inter_full_rate_map = upsample_block_map(inter_normalized, block_size=16)
    inter_full_rate_map = inter_full_rate_map[..., : cur_luma.shape[-2], : cur_luma.shape[-1]]
    save_luma_tensor(inter_full_rate_map, args.rate_map_output)
    report["inter_rate_map_visualization"] = str(args.rate_map_output)
    report["rate_map_visualization"] = str(args.rate_map_output)

    intra_block_rate_map = estimate_block_rate_map(codec, fitted_transform_intra.quantized_subbands.detach())
    intra_macro_rate_map = aggregate_rate_map_4x4_to_16x16(intra_block_rate_map)
    report["intra_rate_unit"] = "16x16"
    report["intra_rate_map_h16"] = int(intra_macro_rate_map.shape[-2])
    report["intra_rate_map_w16"] = int(intra_macro_rate_map.shape[-1])
    report["intra_rate_map_mean_bits"] = float(intra_macro_rate_map.mean().cpu())
    report["intra_rate_map_max_bits"] = float(intra_macro_rate_map.max().cpu())
    intra_normalized = intra_macro_rate_map - intra_macro_rate_map.amin(dim=(-2, -1), keepdim=True)
    intra_normalized = intra_normalized / intra_normalized.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    intra_full_rate_map = upsample_block_map(intra_normalized, block_size=16)
    intra_full_rate_map = intra_full_rate_map[..., : cur_luma.shape[-2], : cur_luma.shape[-1]]
    save_luma_tensor(intra_full_rate_map, args.intra_rate_map_output)
    report["intra_rate_map_visualization"] = str(args.intra_rate_map_output)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
