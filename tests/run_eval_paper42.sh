#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
EXTRA_ARGS=()
if [[ -n "${FFMPEG_BIN:-}" ]]; then
  EXTRA_ARGS+=(--ffmpeg-bin "${FFMPEG_BIN}")
fi
if [[ -n "${FFPROBE_BIN:-}" ]]; then
  EXTRA_ARGS+=(--ffprobe-bin "${FFPROBE_BIN}")
fi
if [[ -n "${LOG_PATH:-}" ]]; then
  EXTRA_ARGS+=(--log-path "${LOG_PATH}")
fi
if [[ -n "${PROGRESS_INTERVAL:-}" ]]; then
  EXTRA_ARGS+=(--progress-interval "${PROGRESS_INTERVAL}")
fi
if [[ "${QUIET:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--quiet)
fi

"${PYTHON_BIN}" tests/eval_paper42_rd.py \
  --input-yuv artifacts/paper42_inputs/blue_sky_1080p25_100f.yuv \
  --width 1920 \
  --height 1080 \
  --fps 25 \
  --num-frames 100 \
  --checkpoint artifacts/dpp_40000_residual_val_20260319_1023.pt \
  --work-dir artifacts/paper42_eval_tests \
  --out-prefix default \
  --crfs 18 22 26 30 34 38 42 \
  --heights 1080 720 540 432 360 288 216 144 \
  --preset veryslow \
  --tune ssim \
  --encoder-threads 1 \
  --jobs 4 \
  --yuv-limited-range \
  "${EXTRA_ARGS[@]}" \
  "$@"
