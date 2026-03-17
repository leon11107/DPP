from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(ref: np.ndarray, pred: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(ref, pred, data_range=1.0))


def ssim(ref: np.ndarray, pred: np.ndarray) -> float:
    channel_axis = -1 if ref.ndim == 3 else None
    return float(structural_similarity(ref, pred, data_range=1.0, channel_axis=channel_axis))


def bd_rate(
    anchor_rate: np.ndarray,
    anchor_metric: np.ndarray,
    test_rate: np.ndarray,
    test_metric: np.ndarray,
) -> float:
    anchor_rate = np.asarray(anchor_rate, dtype=np.float64)
    anchor_metric = np.asarray(anchor_metric, dtype=np.float64)
    test_rate = np.asarray(test_rate, dtype=np.float64)
    test_metric = np.asarray(test_metric, dtype=np.float64)
    def _prepare(rate: np.ndarray, metric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(metric)
        metric = metric[order]
        rate = rate[order]
        unique_metric, unique_idx = np.unique(metric, return_index=True)
        return rate[unique_idx], unique_metric

    anchor_rate, anchor_metric = _prepare(anchor_rate, anchor_metric)
    test_rate, test_metric = _prepare(test_rate, test_metric)
    lo = max(anchor_metric.min(), test_metric.min())
    hi = min(anchor_metric.max(), test_metric.max())
    if hi <= lo:
        raise ValueError("metric ranges do not overlap enough for BD-rate")
    anchor_curve = PchipInterpolator(anchor_metric, np.log(anchor_rate))
    test_curve = PchipInterpolator(test_metric, np.log(test_rate))
    grid = np.linspace(lo, hi, 200)
    avg = (test_curve(grid) - anchor_curve(grid)).mean()
    return float((np.exp(avg) - 1.0) * 100.0)


def bd_metric(
    anchor_rate: np.ndarray,
    anchor_metric: np.ndarray,
    test_rate: np.ndarray,
    test_metric: np.ndarray,
) -> float:
    anchor_rate = np.asarray(anchor_rate, dtype=np.float64)
    anchor_metric = np.asarray(anchor_metric, dtype=np.float64)
    test_rate = np.asarray(test_rate, dtype=np.float64)
    test_metric = np.asarray(test_metric, dtype=np.float64)

    def _prepare(rate: np.ndarray, metric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(rate)
        rate = rate[order]
        metric = metric[order]
        unique_rate, unique_idx = np.unique(rate, return_index=True)
        return unique_rate, metric[unique_idx]

    anchor_rate, anchor_metric = _prepare(anchor_rate, anchor_metric)
    test_rate, test_metric = _prepare(test_rate, test_metric)
    anchor_log_rate = np.log(anchor_rate)
    test_log_rate = np.log(test_rate)
    lo = max(anchor_log_rate.min(), test_log_rate.min())
    hi = min(anchor_log_rate.max(), test_log_rate.max())
    if hi <= lo:
        raise ValueError("rate ranges do not overlap enough for BD-metric")
    anchor_curve = PchipInterpolator(anchor_log_rate, anchor_metric)
    test_curve = PchipInterpolator(test_log_rate, test_metric)
    grid = np.linspace(lo, hi, 200)
    avg = (test_curve(grid) - anchor_curve(grid)).mean()
    return float(avg)
