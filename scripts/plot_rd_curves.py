from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _safe_name(name: str) -> str:
    return name.replace("\\", "_").replace("/", "_").replace(":", "_")


def _extract_series(per_qp: list[dict[str, float]], prefix: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    rates = np.array([float(row[f"{prefix}_rate"]) for row in per_qp], dtype=np.float64)
    values = np.array([float(row[f"{prefix}_{metric}"]) for row in per_qp], dtype=np.float64)
    order = np.argsort(rates)
    return rates[order], values[order]


def _plot_pair(
    per_qp: list[dict[str, float]],
    title: str,
    out_path: Path,
    use_log_rate: bool,
    dpi: int,
) -> None:
    x264_rate_psnr, x264_psnr = _extract_series(per_qp, "x264", "psnr")
    vc_rate_psnr, vc_psnr = _extract_series(per_qp, "virtual", "psnr")
    x264_rate_ssim, x264_ssim = _extract_series(per_qp, "x264", "ssim")
    vc_rate_ssim, vc_ssim = _extract_series(per_qp, "virtual", "ssim")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(x264_rate_psnr, x264_psnr, marker="o", linewidth=1.8, label="x264")
    axes[0].plot(vc_rate_psnr, vc_psnr, marker="s", linewidth=1.8, label="virtual_codec")
    axes[0].set_title("RD Curve (PSNR)")
    axes[0].set_xlabel("Rate (bpp)")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(x264_rate_ssim, x264_ssim, marker="o", linewidth=1.8, label="x264")
    axes[1].plot(vc_rate_ssim, vc_ssim, marker="s", linewidth=1.8, label="virtual_codec")
    axes[1].set_title("RD Curve (SSIM)")
    axes[1].set_xlabel("Rate (bpp)")
    axes[1].set_ylabel("SSIM")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    if use_log_rate:
        axes[0].set_xscale("log")
        axes[1].set_xscale("log")

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _build_average_per_qp(sequences: list[dict[str, Any]]) -> list[dict[str, float]]:
    qp_to_rows: dict[int, list[dict[str, Any]]] = {}
    for seq in sequences:
        for row in seq["per_qp"]:
            qp = int(row["qp"])
            qp_to_rows.setdefault(qp, []).append(row)

    avg_rows: list[dict[str, float]] = []
    for qp in sorted(qp_to_rows.keys()):
        rows = qp_to_rows[qp]
        avg_rows.append(
            {
                "qp": float(qp),
                "x264_rate": float(np.mean([float(r["x264_rate"]) for r in rows])),
                "x264_psnr": float(np.mean([float(r["x264_psnr"]) for r in rows])),
                "x264_ssim": float(np.mean([float(r["x264_ssim"]) for r in rows])),
                "virtual_rate": float(np.mean([float(r["virtual_rate"]) for r in rows])),
                "virtual_psnr": float(np.mean([float(r["virtual_psnr"]) for r in rows])),
                "virtual_ssim": float(np.mean([float(r["virtual_ssim"]) for r in rows])),
            }
        )
    return avg_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="JSON output from evaluate_virtual_codec")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rd_plots"))
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--log-rate-axis", action="store_true")
    parser.add_argument("--plot-average", action="store_true")
    args = parser.parse_args()

    obj = json.loads(args.input.read_text(encoding="utf-8-sig"))

    if "per_qp" in obj:
        seq_name = obj.get("sequence", args.input.stem)
        out_file = args.output_dir / f"rd_{_safe_name(str(seq_name))}.png"
        _plot_pair(
            per_qp=obj["per_qp"],
            title=f"Virtual Codec vs x264 | {seq_name}",
            out_path=out_file,
            use_log_rate=args.log_rate_axis,
            dpi=args.dpi,
        )
        print(str(out_file))
        return

    if "sequences" in obj:
        sequences = obj["sequences"]
        written = []
        for seq in sequences:
            seq_name = str(seq.get("sequence", "sequence"))
            out_file = args.output_dir / f"rd_{_safe_name(seq_name)}.png"
            _plot_pair(
                per_qp=seq["per_qp"],
                title=f"Virtual Codec vs x264 | {seq_name}",
                out_path=out_file,
                use_log_rate=args.log_rate_axis,
                dpi=args.dpi,
            )
            written.append(str(out_file))

        if args.plot_average and sequences:
            avg_rows = _build_average_per_qp(sequences)
            avg_file = args.output_dir / "rd_average.png"
            _plot_pair(
                per_qp=avg_rows,
                title="Virtual Codec vs x264 | Average",
                out_path=avg_file,
                use_log_rate=args.log_rate_axis,
                dpi=args.dpi,
            )
            written.append(str(avg_file))

        print(json.dumps({"written": written}, indent=2))
        return

    raise ValueError("Unsupported JSON format. Expected `per_qp` or `sequences`.")


if __name__ == "__main__":
    main()
