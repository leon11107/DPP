from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dpp.models.preprocessor import DPPPreprocessor
from tests.eval_paper42_rd import create_dpp_yuv


def load_preprocessor(checkpoint: Path, device: torch.device) -> DPPPreprocessor:
    state = torch.load(checkpoint, map_location="cpu")
    model = DPPPreprocessor(
        residual_mode=bool(state.get("residual_mode", True)),
        residual_strength=float(state.get("residual_strength", 1.0)),
    )
    model.load_state_dict(state["preprocessor"], strict=True)
    model.eval()
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=20)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = load_preprocessor(args.checkpoint, device)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, object]] = {}
    for seq in manifest["sequences"]:
        name = str(seq["name"])
        src = Path(seq["path"])
        width = int(seq["width"])
        height = int(seq["height"])
        dpp_path = args.work_dir / f"{name}_dpp.yuv"
        create_dpp_yuv(
            input_path=src,
            output_path=dpp_path,
            width=width,
            height=height,
            num_frames=int(args.num_frames),
            preprocessor=preprocessor,
            device=device,
            yuv_limited_range=bool(manifest.get("yuv_limited_range", True)),
        )

        frame_bytes = width * height * 3 // 2
        total_bytes = frame_bytes * int(args.num_frames)
        src_bytes = src.read_bytes()[:total_bytes]
        dpp_bytes = dpp_path.read_bytes()[:total_bytes]
        same_count = sum(1 for x, y in zip(src_bytes, dpp_bytes) if x == y)
        diff_count = len(src_bytes) - same_count
        summary[name] = {
            "src_yuv": str(src),
            "dpp_yuv": str(dpp_path),
            "same_bytes_first_n_frames": bool(src_bytes == dpp_bytes),
            "num_frames": int(args.num_frames),
            "diff_bytes": int(diff_count),
        }

    summary_path = args.work_dir / "identity_probe_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
