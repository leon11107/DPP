from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, ToTensor


class KonIQ10kDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        image_size: int = 224,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"KonIQ root not found: {self.root}")
        csv_candidates = [
            self.root / "koniq10k_scores_and_distributions.csv",
            self.root / "koniq10k_scores.csv",
            self.root / "scores.csv",
        ]
        csv_path = next((path for path in csv_candidates if path.exists()), None)
        if csv_path is None:
            raise FileNotFoundError(f"No KonIQ metadata CSV found under {self.root}")
        self.df = pd.read_csv(csv_path)
        self.image_column = next(col for col in self.df.columns if "image" in col.lower())
        self.transform = transform or Compose(
            [
                Resize((image_size, image_size)),
                ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def _distribution(self, row: pd.Series) -> torch.Tensor:
        dist_cols = [col for col in row.index if col.lower().startswith("c") and str(col)[1:].isdigit()]
        if len(dist_cols) == 5:
            dist = torch.tensor(row[dist_cols].to_numpy(dtype="float32"))
            return dist / dist.sum().clamp_min(1e-6)
        mos_col = next(col for col in row.index if "mos" in col.lower())
        mos = float(row[mos_col])
        centers = torch.arange(1, 6, dtype=torch.float32)
        dist = torch.exp(-0.5 * ((centers - mos) / 0.6) ** 2)
        return dist / dist.sum()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        image_rel = str(row[self.image_column])
        image_path = self.root / image_rel
        if not image_path.exists():
            image_path = self.root / "images" / image_rel
        if not image_path.exists():
            image_path = self.root / "1024x768" / image_rel
        image = Image.open(image_path).convert("RGB")
        return {
            "image": self.transform(image),
            "distribution": self._distribution(row),
        }
