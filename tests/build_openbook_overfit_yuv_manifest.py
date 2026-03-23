from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a raw-YUV open-book manifest from local `ori/*.yuv` sequences.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/openbook_overfit_multi4_yuv_manifest.json"),
    )
    parser.add_argument("--pairs-per-seq", type=int, default=10)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--sequences", nargs="*", default=None)
    args = parser.parse_args()

    seq_names = list(args.sequences) if args.sequences else [
        "crowd_run_1080p50.yuv",
        "blue_sky_1080p25.yuv",
        "ducks_take_off_1080p50.yuv",
        "old_town_cross_1080p50.yuv",
    ]
    sequences: list[dict[str, object]] = []
    for filename in seq_names:
        path = REPO_ROOT / "ori" / filename
        pairs = [
            [args.start_frame + i, args.start_frame + i + 1]
            for i in range(int(args.pairs_per_seq))
        ]
        sequences.append(
            {
                "name": path.stem,
                "path": str(path.resolve()),
                "width": 1920,
                "height": 1080,
                "frame_pairs": pairs,
            }
        )
    payload = {
        "type": "raw_yuv_openbook",
        "yuv_limited_range": True,
        "sequences": sequences,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(args.output)
    print(json.dumps({"sequences": [s["name"] for s in sequences], "pairs_per_seq": int(args.pairs_per_seq)}, indent=2))


if __name__ == "__main__":
    main()
