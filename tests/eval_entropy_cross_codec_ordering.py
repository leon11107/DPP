from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_virtual_codec_correlation import _build_logger


def _safe_spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    xr = np.argsort(np.argsort(x))
    yr = np.argsort(np.argsort(y))
    return float(np.corrcoef(xr, yr)[0, 1])


def _pairwise_rank_accuracy(preds: list[float], targets: list[float], qps: list[int], eps: float = 1e-9) -> float:
    correct = 0
    total = 0
    for qp in sorted(set(qps)):
        idxs = [i for i, q in enumerate(qps) if q == qp]
        for pos, i in enumerate(idxs):
            for j in idxs[pos + 1 :]:
                dt = float(targets[i]) - float(targets[j])
                if abs(dt) <= eps:
                    continue
                dp = float(preds[i]) - float(preds[j])
                correct += int(dt * dp > 0.0)
                total += 1
    if total == 0:
        return float("nan")
    return float(correct / total)


def _mean_abs_log_gap(values: list[float], targets: list[float], eps: float = 1e-9) -> float:
    arr_v = np.asarray(values, dtype=np.float64)
    arr_t = np.asarray(targets, dtype=np.float64)
    return float(np.mean(np.abs(np.log(arr_v + eps) - np.log(arr_t + eps))))


def _frame_size_420(width: int, height: int) -> int:
    return int(width * height * 3 // 2)


def _parse_fps_from_name(name: str) -> int:
    m = re.search(r"_(\d+)p(\d+)", Path(name).stem)
    if not m:
        raise ValueError(f"unable to parse fps from {name}")
    return int(m.group(2))


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _encode_pair_for_codec_worker(
    *,
    codec_name: str,
    yuv_path: str,
    width: int,
    height: int,
    fps: int,
    ref_idx: int,
    cur_idx: int,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    qp: int,
    x265_preset: str,
    av1_cpu_used: int,
    out_dir: str,
) -> tuple[str, str, int, int, int, float]:
    yuv = Path(yuv_path)
    out_base = f"{codec_name}_{yuv.stem}_f{ref_idx:04d}_{cur_idx:04d}_q{qp}"
    pair_yuv = Path(out_dir) / f"{out_base}.yuv"
    frame_size = _frame_size_420(width, height)
    with yuv.open("rb") as f:
        f.seek(ref_idx * frame_size)
        ref_bytes = f.read(frame_size)
        f.seek(cur_idx * frame_size)
        cur_bytes = f.read(frame_size)
    if len(ref_bytes) != frame_size or len(cur_bytes) != frame_size:
        raise RuntimeError(f"short read while encoding {yuv.name} frames=({ref_idx},{cur_idx})")
    pair_yuv.write_bytes(ref_bytes + cur_bytes)

    if codec_name == "x265":
        bitstream = Path(out_dir) / f"{out_base}.hevc"
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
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
            str(pair_yuv),
            "-frames:v",
            "2",
            "-c:v",
            "libx265",
            "-preset",
            x265_preset,
            "-x265-params",
            f"qp={qp}:keyint=999:min-keyint=999:scenecut=0:bframes=0",
            "-f",
            "hevc",
            str(bitstream),
        ]
    elif codec_name == "av1":
        bitstream = Path(out_dir) / f"{out_base}.ivf"
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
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
            str(pair_yuv),
            "-frames:v",
            "2",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            str(av1_cpu_used),
            "-row-mt",
            "1",
            "-tiles",
            "2x1",
            "-lag-in-frames",
            "0",
            "-auto-alt-ref",
            "0",
            "-g",
            "999",
            "-b:v",
            "0",
            "-crf",
            str(qp),
            "-f",
            "ivf",
            str(bitstream),
        ]
    else:
        raise ValueError(f"unsupported codec_name: {codec_name}")

    _run(cmd)
    probe = subprocess.run(
        [
            ffprobe_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_size",
            "-of",
            "csv=p=0",
            str(bitstream),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    sizes = [int(line.strip().split(",")[0]) for line in probe.stdout.splitlines() if line.strip()]
    if len(sizes) < 2:
        raise RuntimeError(f"expected 2 frame sizes in {bitstream}, got {sizes}")
    try:
        pair_yuv.unlink()
    except FileNotFoundError:
        pass
    bpp = float(sizes[1] * 8.0 / (width * height))
    return codec_name, yuv.name, ref_idx, cur_idx, qp, bpp


def _summarize(rows: list[dict[str, object]], target_key: str) -> dict[str, object]:
    split_metrics: dict[str, dict[str, float | int]] = {}
    by_split: dict[str, list[dict[str, object]]] = {}
    by_qp: dict[int, list[dict[str, object]]] = {}
    by_sequence: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_split.setdefault(str(row["split"]), []).append(row)
        by_qp.setdefault(int(row["qp"]), []).append(row)
        if str(row["split"]) != "train":
            by_sequence.setdefault(str(row["sequence"]), []).append(row)

    for split, split_rows in by_split.items():
        target = [float(r[target_key]) for r in split_rows]
        qps = [int(r["qp"]) for r in split_rows]
        factorized = [float(r["factorized_bpp"]) for r in split_rows]
        hybrid_init = [float(r["hybrid_init_bpp"]) for r in split_rows]
        hybrid_cal = [float(r["hybrid_calibrated_bpp"]) for r in split_rows]
        split_metrics[split] = {
            "count": len(split_rows),
            "rho_factorized": _safe_spearman(factorized, target),
            "rho_hybrid_init": _safe_spearman(hybrid_init, target),
            "rho_hybrid_calibrated": _safe_spearman(hybrid_cal, target),
            "rank_acc_factorized": _pairwise_rank_accuracy(factorized, target, qps),
            "rank_acc_hybrid_init": _pairwise_rank_accuracy(hybrid_init, target, qps),
            "rank_acc_hybrid_calibrated": _pairwise_rank_accuracy(hybrid_cal, target, qps),
            "mean_abs_log_gap_factorized": _mean_abs_log_gap(factorized, target),
            "mean_abs_log_gap_hybrid_init": _mean_abs_log_gap(hybrid_init, target),
            "mean_abs_log_gap_hybrid_calibrated": _mean_abs_log_gap(hybrid_cal, target),
        }

    qp_metrics: dict[str, dict[str, float | int]] = {}
    for qp, qp_rows in sorted(by_qp.items()):
        target = [float(r[target_key]) for r in qp_rows]
        qp_metrics[str(qp)] = {
            "count": len(qp_rows),
            "rho_factorized": _safe_spearman([float(r["factorized_bpp"]) for r in qp_rows], target),
            "rho_hybrid_init": _safe_spearman([float(r["hybrid_init_bpp"]) for r in qp_rows], target),
            "rho_hybrid_calibrated": _safe_spearman([float(r["hybrid_calibrated_bpp"]) for r in qp_rows], target),
        }

    sequence_metrics: dict[str, dict[str, float | int]] = {}
    for seq, seq_rows in sorted(by_sequence.items()):
        target = [float(r[target_key]) for r in seq_rows]
        sequence_metrics[seq] = {
            "count": len(seq_rows),
            "rho_factorized": _safe_spearman([float(r["factorized_bpp"]) for r in seq_rows], target),
            "rho_hybrid_init": _safe_spearman([float(r["hybrid_init_bpp"]) for r in seq_rows], target),
            "rho_hybrid_calibrated": _safe_spearman([float(r["hybrid_calibrated_bpp"]) for r in seq_rows], target),
        }
    return {
        "split_metrics": split_metrics,
        "qp_metrics": qp_metrics,
        "sequence_metrics": sequence_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check shared ordering of entropy surrogate against x265/AV1 under fixed x264-MV+subpel features.")
    parser.add_argument("--records-csv", type=Path, default=Path("artifacts/entropy_x264mv_calibration_v4/calib_v4_rank_lr5e3.records.csv"))
    parser.add_argument("--ori-dir", type=Path, default=Path("ori"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--codecs", nargs="+", choices=["x265", "av1"], default=["x265", "av1"])
    parser.add_argument("--ffmpeg-bin", type=str, default="/workspace/tools/ffmpeg/ffmpeg-n8.0-latest-linux64-gpl-8.0/bin/ffmpeg")
    parser.add_argument("--ffprobe-bin", type=str, default="/workspace/tools/ffmpeg/ffmpeg-n8.0-latest-linux64-gpl-8.0/bin/ffprobe")
    parser.add_argument("--x265-preset", type=str, default="medium")
    parser.add_argument("--av1-cpu-used", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/entropy_cross_codec_ordering"))
    parser.add_argument("--output-prefix", type=str, default="cross_codec")
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    log = _build_logger(args.log_path, args.quiet)
    rows = list(csv.DictReader(args.records_csv.open()))
    if not rows:
        raise RuntimeError(f"no rows in {args.records_csv}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    bit_dir = args.work_dir / "bitstreams"
    bit_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for row in rows:
        seq = str(row["sequence"])
        fps = _parse_fps_from_name(seq)
        yuv_path = args.ori_dir / seq
        if not yuv_path.exists():
            raise FileNotFoundError(yuv_path)
        for codec_name in args.codecs:
            jobs.append(
                dict(
                    codec_name=codec_name,
                    yuv_path=str(yuv_path),
                    width=int(args.width),
                    height=int(args.height),
                    fps=int(fps),
                    ref_idx=int(row["ref_idx"]),
                    cur_idx=int(row["cur_idx"]),
                    ffmpeg_bin=str(args.ffmpeg_bin),
                    ffprobe_bin=str(args.ffprobe_bin),
                    qp=int(row["qp"]),
                    x265_preset=str(args.x265_preset),
                    av1_cpu_used=int(args.av1_cpu_used),
                    out_dir=str(bit_dir),
                )
            )

    log(f"records={len(rows)} codecs={list(args.codecs)} jobs={len(jobs)}")
    start = time.perf_counter()
    targets: dict[tuple[str, str, int, int, int], float] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {ex.submit(_encode_pair_for_codec_worker, **job): job for job in jobs}
        done = 0
        for fut in as_completed(futs):
            codec_name, seq, ref_idx, cur_idx, qp, bpp = fut.result()
            targets[(codec_name, seq, ref_idx, cur_idx, qp)] = bpp
            done += 1
            if done == 1 or done % 40 == 0 or done == len(futs):
                elapsed = time.perf_counter() - start
                eta = elapsed / done * (len(futs) - done)
                log(f"encode {done}/{len(futs)} elapsed={elapsed:.1f}s eta={eta:.1f}s")

    summary = {
        "settings": {
            "records_csv": str(args.records_csv),
            "ori_dir": str(args.ori_dir),
            "width": int(args.width),
            "height": int(args.height),
            "codecs": list(args.codecs),
            "x265_preset": str(args.x265_preset),
            "av1_cpu_used": int(args.av1_cpu_used),
            "workers": int(args.workers),
        },
        "codec_metrics": {},
    }

    csv_rows = []
    for row in rows:
        out = dict(row)
        for codec_name in args.codecs:
            out[f"{codec_name}_bpp"] = float(
                targets[(codec_name, str(row["sequence"]), int(row["ref_idx"]), int(row["cur_idx"]), int(row["qp"]))]
            )
        csv_rows.append(out)

    for codec_name in args.codecs:
        metrics = _summarize(csv_rows, f"{codec_name}_bpp")
        summary["codec_metrics"][codec_name] = metrics

    csv_path = args.work_dir / f"{args.output_prefix}.records.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary["outputs"] = {"records_csv": str(csv_path)}
    summary_path = args.work_dir / f"{args.output_prefix}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
