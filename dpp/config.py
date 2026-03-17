from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_QPS = (18, 22, 26, 30, 34, 38, 42)
BASE_QSTEP = (0.625, 0.6875, 0.8125, 0.875, 1.0, 1.125)
DEFAULT_CROP_SIZES = (192, 256, 384, 512)


@dataclass(slots=True)
class DataPaths:
    vimeo_root: Path = Path(r"H:/dataset/vimeo_triplet")
    koniq_root: Path = Path(r"H:/dataset/koniq10k_1024x768")
    work_dir: Path = Path("artifacts")


@dataclass(slots=True)
class TrainingConfig:
    batch_size: int = 4
    steps: int = 5_000
    lr: float = 1e-4
    alpha: float = 0.0
    beta: float = 1.0
    gamma: float = 0.01
    lambda_rate: float = 0.01
    qps: tuple[int, ...] = field(default_factory=lambda: DEFAULT_QPS)
    crop_sizes: tuple[int, ...] = field(default_factory=lambda: DEFAULT_CROP_SIZES)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
