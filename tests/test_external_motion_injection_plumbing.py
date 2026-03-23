from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
for p in (ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_virtual_codec_external_motion_injection import (
    _clip_field,
    _clip_field_float,
    _predict_from_block_field,
    _predict_from_block_field_bilinear,
    _round_field,
)


def _make_uniform_current(prev: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    h, w = prev.shape[-2:]
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    src_y = np.clip(ys + dy, 0, h - 1)
    src_x = np.clip(xs + dx, 0, w - 1)
    return prev[..., src_y, src_x]


def _make_block_current(prev: torch.Tensor, offsets_hw2: np.ndarray, block: int) -> torch.Tensor:
    if prev.shape[0] != 1 or prev.shape[1] != 1:
        raise ValueError("test helper expects shape [1,1,H,W]")
    gh, gw, _ = offsets_hw2.shape
    h = gh * block
    w = gw * block
    out = torch.empty_like(prev)
    prev_np = prev.squeeze(0).squeeze(0).cpu().numpy()
    out_np = np.empty((h, w), dtype=np.float32)
    for gy in range(gh):
        for gx in range(gw):
            dx = int(offsets_hw2[gy, gx, 0])
            dy = int(offsets_hw2[gy, gx, 1])
            y0 = gy * block
            x0 = gx * block
            for yy in range(block):
                for xx in range(block):
                    sy = min(max(y0 + yy + dy, 0), h - 1)
                    sx = min(max(x0 + xx + dx, 0), w - 1)
                    out_np[y0 + yy, x0 + xx] = prev_np[sy, sx]
    out[0, 0] = torch.from_numpy(out_np)
    return out


def test_external_motion_uniform_translation_exact() -> None:
    torch.manual_seed(0)
    h = w = 64
    block = 8
    prev = torch.rand(1, 1, h, w)
    for dx, dy in [(3, -2), (-4, 5), (0, 0), (7, 7), (-8, -8)]:
        field = np.zeros((h // block, w // block, 2), dtype=np.int32)
        field[..., 0] = dx
        field[..., 1] = dy
        cur = _make_uniform_current(prev, dx=dx, dy=dy)
        pred = _predict_from_block_field(prev, field, block)
        err = (cur - pred).abs()
        assert float(err.max()) == 0.0, (dx, dy, float(err.max()))


def test_external_motion_block_grouping_exact() -> None:
    torch.manual_seed(1)
    h = w = 32
    block = 8
    prev = torch.rand(1, 1, h, w)
    field = np.array(
        [
            [[0, 0], [2, 0], [-3, 1], [1, -2]],
            [[-1, 3], [0, 0], [2, -1], [-2, -2]],
            [[4, 0], [-4, 0], [1, 2], [0, -3]],
            [[-1, -1], [3, 3], [0, 0], [-3, 2]],
        ],
        dtype=np.int32,
    )
    cur = _make_block_current(prev, field, block=block)
    pred = _predict_from_block_field(prev, field, block)
    err = (cur - pred).abs()
    assert float(err.max()) == 0.0, float(err.max())


def test_round_and_clip_field_are_stable() -> None:
    field = np.array(
        [
            [[12.49, -12.49], [12.50, -12.50], [15.2, -18.8]],
            [[-0.51, 0.49], [3.6, -4.4], [-13.0, 13.0]],
        ],
        dtype=np.float32,
    )
    rounded = _round_field(field)
    clipped = _clip_field(rounded, radius=12)
    expected_rounded = np.array(
        [
            [[12, -12], [12, -12], [15, -19]],
            [[-1, 0], [4, -4], [-13, 13]],
        ],
        dtype=np.int32,
    )
    expected_clipped = np.array(
        [
            [[12, -12], [12, -12], [12, -12]],
            [[-1, 0], [4, -4], [-12, 12]],
        ],
        dtype=np.int32,
    )
    assert np.array_equal(rounded, expected_rounded)
    assert np.array_equal(clipped, expected_clipped)


def test_external_motion_fractional_translation_bilinear_exact() -> None:
    torch.manual_seed(2)
    h = w = 64
    block = 8
    prev = torch.rand(1, 1, h, w)
    field = np.zeros((h // block, w // block, 2), dtype=np.float32)
    field[..., 0] = 1.25
    field[..., 1] = -0.5
    cur = _predict_from_block_field_bilinear(prev, field, block)
    pred = _predict_from_block_field_bilinear(prev, field, block)
    err = (cur - pred).abs()
    assert float(err.max()) == 0.0, float(err.max())
    rounded = _round_field(field)
    pred_int = _predict_from_block_field(prev, rounded, block)
    assert float((cur - pred_int).abs().mean()) > 1e-5


def test_clip_field_float_is_stable() -> None:
    field = np.array([[[12.25, -12.75], [15.5, -18.5], [-13.25, 13.25]]], dtype=np.float32)
    clipped = _clip_field_float(field, radius=12)
    expected = np.array([[[12.0, -12.0], [12.0, -12.0], [-12.0, 12.0]]], dtype=np.float32)
    assert np.allclose(clipped, expected)


def main() -> None:
    test_external_motion_uniform_translation_exact()
    test_external_motion_block_grouping_exact()
    test_round_and_clip_field_are_stable()
    test_external_motion_fractional_translation_bilinear_exact()
    test_clip_field_float_is_stable()
    print("all external motion injection plumbing tests passed")


if __name__ == "__main__":
    main()
