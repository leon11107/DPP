from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from dpp.utils.color import rgb_to_yuv


class VimeoTripletDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        crop_sizes: tuple[int, ...] = (192, 256, 384, 512),
    ) -> None:
        self.root = Path(root)
        list_name = "tri_trainlist.txt" if split == "train" else "tri_testlist.txt"
        list_path = self.root / list_name
        if not list_path.exists():
            raise FileNotFoundError(f"Vimeo list not found: {list_path}")
        self.items = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.crop_sizes = crop_sizes

    def __len__(self) -> int:
        return len(self.items)

    def _load_rgb(self, path: Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        return pil_to_tensor(image).float() / 255.0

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
        rel = self.items[idx]
        seq_dir = self.root / "sequences" / rel
        prev = self._load_rgb(seq_dir / "im1.png")
        cur = self._load_rgb(seq_dir / "im2.png")
        prev, cur = self._crop(prev, cur)
        prev_yuv = rgb_to_yuv(prev.unsqueeze(0)).squeeze(0)
        cur_yuv = rgb_to_yuv(cur.unsqueeze(0)).squeeze(0)
        return {
            "prev_rgb": prev,
            "cur_rgb": cur,
            "prev_y": prev_yuv[0:1],
            "cur_y": cur_yuv[0:1],
        }
