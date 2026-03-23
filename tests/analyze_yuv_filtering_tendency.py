#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_y_frame(fp, width: int, height: int) -> np.ndarray | None:
    y_size = width * height
    uv_size = y_size // 2
    y = fp.read(y_size)
    if len(y) != y_size:
        return None
    uv = fp.read(uv_size)
    if len(uv) != uv_size:
        return None
    return np.frombuffer(y, dtype=np.uint8).reshape(height, width).astype(np.float32)


def frame_stats(frame: np.ndarray) -> dict[str, float]:
    dy = np.diff(frame, axis=0)
    dx = np.diff(frame, axis=1)
    grad_mag = np.sqrt(dx[:-1, :] ** 2 + dy[:, :-1] ** 2)
    lap = (
        -4.0 * frame[1:-1, 1:-1]
        + frame[:-2, 1:-1]
        + frame[2:, 1:-1]
        + frame[1:-1, :-2]
        + frame[1:-1, 2:]
    )

    centered = frame - frame.mean()
    spec = np.fft.rfft2(centered)
    power = np.abs(spec) ** 2
    fy = np.fft.fftfreq(frame.shape[0])
    fx = np.fft.rfftfreq(frame.shape[1])
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    radius = np.sqrt(xx * xx + yy * yy)
    hf_mask = radius >= 0.20
    total_power = float(power.sum()) + 1e-12
    hf_ratio = float(power[hf_mask].sum() / total_power)

    return {
        "mean": float(frame.mean()),
        "std": float(frame.std()),
        "grad_mean": float(grad_mag.mean()),
        "lap_mean": float(np.abs(lap).mean()),
        "hf_ratio": hf_ratio,
    }


def analyze_sequence(path: Path, width: int, height: int, num_frames: int) -> dict[str, Any]:
    per_frame: list[dict[str, float]] = []
    temporal_mae: list[float] = []
    prev: np.ndarray | None = None

    with path.open("rb") as fp:
        for _ in range(num_frames):
            frame = read_y_frame(fp, width, height)
            if frame is None:
                break
            per_frame.append(frame_stats(frame))
            if prev is not None:
                temporal_mae.append(float(np.mean(np.abs(frame - prev))))
            prev = frame

    if not per_frame:
        raise RuntimeError(f"no frames read from {path}")

    summary: dict[str, Any] = {
        "path": str(path),
        "frames_analyzed": len(per_frame),
    }
    for key in per_frame[0].keys():
        values = np.array([row[key] for row in per_frame], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    if temporal_mae:
        t = np.array(temporal_mae, dtype=np.float64)
        summary["temporal_mae"] = {
            "mean": float(t.mean()),
            "std": float(t.std()),
            "min": float(t.min()),
            "max": float(t.max()),
        }
    else:
        summary["temporal_mae"] = None
    return summary


def compare(input_summary: dict[str, Any], other_summary: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "path": other_summary["path"],
        "frames_analyzed": other_summary["frames_analyzed"],
    }
    for key in ("std", "grad_mean", "lap_mean", "hf_ratio"):
        base = input_summary[key]["mean"]
        val = other_summary[key]["mean"]
        out[key] = {
            "input_mean": float(base),
            "other_mean": float(val),
            "delta": float(val - base),
            "ratio": float(val / (base + 1e-12)),
        }
    if input_summary["temporal_mae"] and other_summary["temporal_mae"]:
        base = input_summary["temporal_mae"]["mean"]
        val = other_summary["temporal_mae"]["mean"]
        out["temporal_mae"] = {
            "input_mean": float(base),
            "other_mean": float(val),
            "delta": float(val - base),
            "ratio": float(val / (base + 1e-12)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze whether DPP YUV tends to smooth or sharpen.")
    parser.add_argument("--input-yuv", required=True)
    parser.add_argument("--compare-yuv", nargs="+", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    input_path = Path(args.input_yuv)
    compare_paths = [Path(p) for p in args.compare_yuv]
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_summary = analyze_sequence(input_path, args.width, args.height, args.num_frames)
    compare_summaries = [
        analyze_sequence(path, args.width, args.height, args.num_frames)
        for path in compare_paths
    ]
    payload = {
        "input": input_summary,
        "compare": compare_summaries,
        "comparisons_vs_input": [compare(input_summary, row) for row in compare_summaries],
    }
    output_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
