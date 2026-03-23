from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class RawYUVPairItem:
    name: str
    path: Path
    width: int
    height: int
    prev_frame: int
    cur_frame: int


class RawYUVCropPairDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        *,
        crop_sizes: tuple[int, ...] = (192, 256, 384, 512),
        yuv_limited_range: bool = True,
        emit_rgb: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Raw-YUV manifest not found: {self.manifest_path}")
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.crop_sizes = crop_sizes
        self.yuv_limited_range = bool(yuv_limited_range)
        self.emit_rgb = bool(emit_rgb)
        self.items: list[RawYUVPairItem] = []
        for seq in payload.get("sequences", []):
            path = Path(seq["path"])
            width = int(seq["width"])
            height = int(seq["height"])
            name = str(seq.get("name", path.stem))
            for prev_frame, cur_frame in seq.get("frame_pairs", []):
                self.items.append(
                    RawYUVPairItem(
                        name=name,
                        path=path,
                        width=width,
                        height=height,
                        prev_frame=int(prev_frame),
                        cur_frame=int(cur_frame),
                    )
                )

    def __len__(self) -> int:
        return len(self.items)

    def _frame_y(self, item: RawYUVPairItem, frame_idx: int) -> torch.Tensor:
        y_size = item.width * item.height
        frame_bytes = y_size * 3 // 2
        offset = frame_idx * frame_bytes
        with item.path.open("rb") as fh:
            fh.seek(offset)
            y_raw = fh.read(y_size)
        if len(y_raw) != y_size:
            raise RuntimeError(f"short read: {item.path} frame={frame_idx}")
        y = (
            torch.from_numpy(np.frombuffer(y_raw, dtype=np.uint8).copy())
            .view(1, item.height, item.width)
            .float()
            / 255.0
        )
        if self.yuv_limited_range:
            y = ((y * 255.0 - 16.0) / 219.0).clamp(0.0, 1.0)
        return y

    def _crop(self, prev: torch.Tensor, cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = random.choice(self.crop_sizes)
        _, h, w = cur.shape
        size = min(size, h, w)
        top = random.randint(0, h - size)
        left = random.randint(0, w - size)
        sl = slice(top, top + size)
        sc = slice(left, left + size)
        return prev[:, sl, sc], cur[:, sl, sc]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.items[idx]
        prev_y = self._frame_y(item, item.prev_frame)
        cur_y = self._frame_y(item, item.cur_frame)
        prev_y, cur_y = self._crop(prev_y, cur_y)
        sample: dict[str, torch.Tensor] = {
            "prev_y": prev_y,
            "cur_y": cur_y,
        }
        if self.emit_rgb:
            sample["prev_rgb"] = prev_y.repeat(3, 1, 1)
            sample["cur_rgb"] = cur_y.repeat(3, 1, 1)
        return sample
