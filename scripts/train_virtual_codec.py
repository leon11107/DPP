from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dpp.data.vimeo import VimeoTripletDataset
from dpp.losses import fidelity_loss
from dpp.virtual_codec.codec import VirtualCodec


def lambda_for_qp(lambda_rate: float, qp: int, schedule: str, base_qp: int, qp_step: float) -> float:
    if schedule == "qp_exp":
        return float(lambda_rate * (2.0 ** ((qp - base_qp) / qp_step)))
    return float(lambda_rate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vimeo-root", type=Path, default=Path(r"H:/dataset/vimeo_triplet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/virtual_codec_last.pt"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-rate", type=float, default=0.01)
    parser.add_argument("--lambda-rate-schedule", choices=("constant", "qp_exp"), default="constant")
    parser.add_argument("--lambda-base-qp", type=int, default=22)
    parser.add_argument("--lambda-qp-step", type=float, default=3.0)
    parser.add_argument("--search-radius", type=int, default=6)
    parser.add_argument("--motion-temperature", type=float, default=8.0)
    parser.add_argument("--motion-topk", type=int, default=9)
    parser.add_argument("--motion-bias", type=float, default=0.15)
    parser.add_argument("--motion-hard", action="store_true")
    parser.add_argument("--intra-period", type=int, default=100)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = VimeoTripletDataset(args.vimeo_root, split="train")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    codec = VirtualCodec(
        search_radius=args.search_radius,
        motion_temperature=args.motion_temperature,
        motion_hard=args.motion_hard,
        motion_topk=args.motion_topk,
        motion_bias=args.motion_bias,
    ).to(device)
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu")
        codec.load_state_dict(state["codec"], strict=False)

    optimizer = torch.optim.Adam(codec.parameters(), lr=args.lr)
    qps = (18, 22, 26, 30, 34, 38, 42)

    step = 0
    progress = tqdm(total=args.steps, desc="virtual_codec")
    while step < args.steps:
        for batch in loader:
            cur_y = batch["cur_y"].to(device)
            prev_y = batch["prev_y"].to(device)
            qp = random.choice(qps)
            use_intra = args.intra_period > 0 and ((step + 1) % args.intra_period == 0)
            if use_intra:
                out = codec(cur_y, qp=qp, mode="intra")
                pred_mode = "intra"
            else:
                out = codec(cur_y, previous=prev_y, qp=qp, mode="inter")
                pred_mode = "inter"
            loss_f = fidelity_loss(cur_y, out.reconstructed, metric="ms_ssim")
            loss_r = out.entropy.rate_loss
            lambda_eff = lambda_for_qp(
                args.lambda_rate,
                qp,
                args.lambda_rate_schedule,
                args.lambda_base_qp,
                args.lambda_qp_step,
            )
            loss = loss_f + lambda_eff * loss_r

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            step += 1
            progress.update(1)
            progress.set_postfix(
                loss=float(loss.detach()),
                fidelity=float(loss_f.detach()),
                rate=float(loss_r.detach()),
                lambda_eff=lambda_eff,
                qp=qp,
                mode=pred_mode,
            )
            if step >= args.steps:
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"codec": codec.state_dict(), "intra_period": args.intra_period}, args.output)


if __name__ == "__main__":
    main()
