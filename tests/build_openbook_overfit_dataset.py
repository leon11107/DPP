from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _build_from_pair_dir(
    *,
    seq_name: str,
    pair_dir: Path,
    count: int,
    out_root: Path,
    rels: list[str],
) -> None:
    for idx in range(count):
        src_pair = pair_dir / seq_name / f"{idx:03d}"
        if not src_pair.exists():
            break
        rel = f"{seq_name}/{idx:03d}"
        dst_pair = out_root / "sequences" / rel
        _link_or_copy(src_pair / "im1.png", dst_pair / "im1.png")
        _link_or_copy(src_pair / "im2.png", dst_pair / "im2.png")
        rels.append(rel)


def _build_from_frame_dir(
    *,
    seq_name: str,
    frames_dir: Path,
    count: int,
    out_root: Path,
    rels: list[str],
) -> None:
    frames = sorted(frames_dir.glob("*.png"))
    usable = max(0, min(count, len(frames) - 1))
    for idx in range(usable):
        rel = f"{seq_name}/{idx:03d}"
        dst_pair = out_root / "sequences" / rel
        _link_or_copy(frames[idx], dst_pair / "im1.png")
        _link_or_copy(frames[idx + 1], dst_pair / "im2.png")
        rels.append(rel)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a small Vimeo-style open-book overfit dataset from selected local sequences.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/openbook_overfit_multi4_vimeo"),
    )
    parser.add_argument("--pairs-per-seq", type=int, default=10)
    args = parser.parse_args()

    out_root = args.output_root
    if out_root.exists():
        shutil.rmtree(out_root)
    (out_root / "sequences").mkdir(parents=True, exist_ok=True)

    rels: list[str] = []
    pair_root = REPO_ROOT / "artifacts" / "motion_pattern_pairs" / "pairs"
    crowd_frames = REPO_ROOT / "artifacts" / "openbook_crowdrun_vimeo" / "frames"

    _build_from_frame_dir(
        seq_name="crowd_run",
        frames_dir=crowd_frames,
        count=int(args.pairs_per_seq),
        out_root=out_root,
        rels=rels,
    )
    for seq_name in ("blue_sky", "ducks_take_off", "old_town_cross"):
        _build_from_pair_dir(
            seq_name=seq_name,
            pair_dir=pair_root,
            count=int(args.pairs_per_seq),
            out_root=out_root,
            rels=rels,
        )

    train_list = out_root / "tri_trainlist.txt"
    test_list = out_root / "tri_testlist.txt"
    payload = "\n".join(rels) + "\n"
    train_list.write_text(payload, encoding="utf-8")
    test_list.write_text(payload, encoding="utf-8")

    print(
        f"built {len(rels)} pairs at {out_root}\n"
        f"sequences={sorted({rel.split('/')[0] for rel in rels})}\n"
        f"pairs_per_seq={args.pairs_per_seq}"
    )


if __name__ == "__main__":
    main()
