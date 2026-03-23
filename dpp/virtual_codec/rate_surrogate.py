from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import json

import numpy as np
import torch
from scipy.optimize import nnls

from .codec import CodecOutput


FEATURE_NAMES = (
    "coeff_bpp",
    "mv_expected_l1",
    "q_hf_abs_mean",
    "q_nz_soft_ratio",
    "q_ge2_soft_ratio",
    "residual_abs_mean",
)

DEFAULT_FEATURE_SCALES = {
    "coeff_bpp": 1.0,
    "mv_expected_l1": 1.0,
    "q_hf_abs_mean": 1.0,
    "q_nz_soft_ratio": 16.0,
    "q_ge2_soft_ratio": 32.0,
    "residual_abs_mean": 255.0,
}


@dataclass(slots=True)
class StructuredRateFeatures:
    coeff_bpp: torch.Tensor
    mv_expected_l1: torch.Tensor
    q_hf_abs_mean: torch.Tensor
    q_nz_soft_ratio: torch.Tensor
    q_ge2_soft_ratio: torch.Tensor
    residual_abs_mean: torch.Tensor

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {
            "coeff_bpp": self.coeff_bpp,
            "mv_expected_l1": self.mv_expected_l1,
            "q_hf_abs_mean": self.q_hf_abs_mean,
            "q_nz_soft_ratio": self.q_nz_soft_ratio,
            "q_ge2_soft_ratio": self.q_ge2_soft_ratio,
            "residual_abs_mean": self.residual_abs_mean,
        }


@dataclass(slots=True)
class StructuredRateSurrogate:
    bias: float
    weights: dict[str, float]
    scales: dict[str, float]
    transform: str = "additive_nnls"
    objective: str = "absolute"

    def to_dict(self) -> dict[str, object]:
        return {
            "transform": self.transform,
            "objective": self.objective,
            "bias": float(self.bias),
            "weights": {name: float(self.weights[name]) for name in FEATURE_NAMES},
            "scales": {name: float(self.scales[name]) for name in FEATURE_NAMES},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "StructuredRateSurrogate":
        weights = data.get("weights")
        scales = data.get("scales")
        if not isinstance(weights, Mapping) or not isinstance(scales, Mapping):
            raise ValueError("surrogate dict must contain mapping weights/scales")
        return cls(
            bias=float(data.get("bias", 0.0)),
            weights={name: float(weights.get(name, 0.0)) for name in FEATURE_NAMES},
            scales={name: float(scales.get(name, DEFAULT_FEATURE_SCALES[name])) for name in FEATURE_NAMES},
            transform=str(data.get("transform", "additive_nnls")),
            objective=str(data.get("objective", "absolute")),
        )


def extract_structured_rate_features(
    codec_out: CodecOutput,
    *,
    nz_threshold: float = 0.5,
    ge2_threshold: float = 2.0,
    sigmoid_slope: float = 8.0,
) -> StructuredRateFeatures:
    q_abs = codec_out.transform.quantized_subbands.abs()
    coeff_bpp = (
        codec_out.entropy.factorized_bpp
        if hasattr(codec_out.entropy, "factorized_bpp")
        else codec_out.entropy.bpp
    )

    if codec_out.motion.expected_field is not None:
        mv_expected_l1 = codec_out.motion.expected_field.abs().sum(dim=-1).mean(dim=(1, 2))
    else:
        probs = codec_out.motion.probs
        offsets = codec_out.motion.offsets.to(device=probs.device, dtype=probs.dtype)
        offset_cost = offsets.abs().sum(dim=1).view(1, -1, 1)
        mv_expected_l1 = (probs * offset_cost).sum(dim=1).mean(dim=1)

    hf = q_abs[:, 1:] if q_abs.shape[1] > 1 else q_abs
    q_hf_abs_mean = hf.mean(dim=(1, 2, 3))
    q_nz_soft_ratio = torch.sigmoid(sigmoid_slope * (q_abs - nz_threshold)).mean(dim=(1, 2, 3))
    q_ge2_soft_ratio = torch.sigmoid(sigmoid_slope * (q_abs - ge2_threshold)).mean(dim=(1, 2, 3))
    residual_abs_mean = codec_out.motion.residual.abs().mean(dim=(1, 2, 3))

    return StructuredRateFeatures(
        coeff_bpp=coeff_bpp,
        mv_expected_l1=mv_expected_l1,
        q_hf_abs_mean=q_hf_abs_mean,
        q_nz_soft_ratio=q_nz_soft_ratio,
        q_ge2_soft_ratio=q_ge2_soft_ratio,
        residual_abs_mean=residual_abs_mean,
    )


def _as_numpy_columns(
    feature_records: list[Mapping[str, float]],
    *,
    scales: Mapping[str, float] | None = None,
    transform: str = "additive_nnls",
) -> np.ndarray:
    used_scales = DEFAULT_FEATURE_SCALES if scales is None else scales
    cols = []
    for name in FEATURE_NAMES:
        scale = float(used_scales[name])
        vals = np.asarray([float(record[name]) for record in feature_records], dtype=np.float64)
        vals = np.clip(vals, a_min=0.0, a_max=None)
        if transform == "additive_nnls":
            cols.append(vals * scale)
        elif transform == "log1p_nnls":
            cols.append(np.log1p(vals * scale))
        else:
            raise ValueError(f"unsupported transform: {transform}")
    return np.stack(cols, axis=1)


def fit_structured_rate_surrogate(
    feature_records: list[Mapping[str, float]],
    target_bpp: list[float],
    *,
    scales: Mapping[str, float] | None = None,
    transform: str = "additive_nnls",
) -> StructuredRateSurrogate:
    if len(feature_records) == 0:
        raise ValueError("at least one feature record is required")
    if len(feature_records) != len(target_bpp):
        raise ValueError("feature_records and target_bpp must have the same length")

    used_scales = {
        name: float((DEFAULT_FEATURE_SCALES if scales is None else scales)[name]) for name in FEATURE_NAMES
    }
    x = _as_numpy_columns(feature_records, scales=used_scales, transform=transform)
    y_raw = np.clip(np.asarray(target_bpp, dtype=np.float64), a_min=0.0, a_max=None)
    if transform == "additive_nnls":
        y = y_raw
    elif transform == "log1p_nnls":
        y = np.log1p(y_raw)
    else:
        raise ValueError(f"unsupported transform: {transform}")
    design = np.concatenate([np.ones((x.shape[0], 1), dtype=np.float64), x], axis=1)
    coeffs, _ = nnls(design, y)
    return StructuredRateSurrogate(
        bias=float(coeffs[0]),
        weights={name: float(coeffs[i + 1]) for i, name in enumerate(FEATURE_NAMES)},
        scales=used_scales,
        transform=transform,
    )


def surrogate_bpp_from_features(
    features: StructuredRateFeatures | Mapping[str, torch.Tensor],
    surrogate: StructuredRateSurrogate,
) -> torch.Tensor:
    feat_dict = features.to_dict() if isinstance(features, StructuredRateFeatures) else dict(features)
    sample = next(iter(feat_dict.values()))
    out = torch.full_like(sample, float(surrogate.bias))
    for name in FEATURE_NAMES:
        scale = float(surrogate.scales[name])
        weight = float(surrogate.weights[name])
        value = feat_dict[name].clamp_min(0.0) * scale
        if surrogate.transform == "additive_nnls":
            out = out + weight * value
        elif surrogate.transform == "log1p_nnls":
            out = out + weight * torch.log1p(value)
        else:
            raise ValueError(f"unsupported transform: {surrogate.transform}")
    if surrogate.transform == "additive_nnls":
        return out.clamp_min(0.0)
    return torch.expm1(out).clamp_min(0.0)


def surrogate_bpp_from_record(
    feature_record: Mapping[str, float],
    surrogate: StructuredRateSurrogate,
) -> float:
    out = float(surrogate.bias)
    for name in FEATURE_NAMES:
        scale = float(surrogate.scales[name])
        weight = float(surrogate.weights[name])
        value = max(0.0, float(feature_record[name]))
        if surrogate.transform == "additive_nnls":
            out += weight * (value * scale)
        elif surrogate.transform == "log1p_nnls":
            out += weight * float(np.log1p(value * scale))
        else:
            raise ValueError(f"unsupported transform: {surrogate.transform}")
    if surrogate.transform == "additive_nnls":
        return float(max(0.0, out))
    return float(np.expm1(out))


DEFAULT_DELTA_ANCHORED_SURROGATE = StructuredRateSurrogate(
    bias=0.0,
    weights={
        "coeff_bpp": 0.0,
        "mv_expected_l1": 0.012678296210406908,
        "q_hf_abs_mean": 0.06213005145146815,
        "q_nz_soft_ratio": 0.0,
        "q_ge2_soft_ratio": 0.0,
        "residual_abs_mean": 0.0,
    },
    scales=dict(DEFAULT_FEATURE_SCALES),
    transform="additive_nnls",
)

DEFAULT_ABSOLUTE_ADDITIVE_SURROGATE = StructuredRateSurrogate(
    bias=0.0,
    weights={
        "coeff_bpp": 0.0,
        "mv_expected_l1": 0.0,
        "q_hf_abs_mean": 0.06292069322716118,
        "q_nz_soft_ratio": 0.0,
        "q_ge2_soft_ratio": 0.0,
        "residual_abs_mean": 0.0,
    },
    scales=dict(DEFAULT_FEATURE_SCALES),
    transform="additive_nnls",
)

DEFAULT_ABSOLUTE_LOG1P_SURROGATE = StructuredRateSurrogate(
    bias=0.0,
    weights={
        "coeff_bpp": 0.0,
        "mv_expected_l1": 0.0,
        "q_hf_abs_mean": 0.13772347821202433,
        "q_nz_soft_ratio": 0.0,
        "q_ge2_soft_ratio": 0.0,
        "residual_abs_mean": 0.0,
    },
    scales=dict(DEFAULT_FEATURE_SCALES),
    transform="log1p_nnls",
)

DEFAULT_CODEC_AGNOSTIC_SURROGATE = StructuredRateSurrogate(
    bias=0.0,
    weights={
        "coeff_bpp": 0.0,
        "mv_expected_l1": 0.03929403852168153,
        "q_hf_abs_mean": 0.07100603455403329,
        "q_nz_soft_ratio": 0.0,
        "q_ge2_soft_ratio": 0.0,
        "residual_abs_mean": 0.0,
    },
    scales=dict(DEFAULT_FEATURE_SCALES),
    transform="additive_nnls",
)

DEFAULT_CODEC_AGNOSTIC_DELTA_SURROGATE = StructuredRateSurrogate(
    bias=0.0,
    weights={
        "coeff_bpp": 0.0,
        "mv_expected_l1": 0.03929403852168153,
        "q_hf_abs_mean": 0.07100603455403329,
        "q_nz_soft_ratio": 0.0,
        "q_ge2_soft_ratio": 0.0,
        "residual_abs_mean": 0.0,
    },
    scales=dict(DEFAULT_FEATURE_SCALES),
    transform="additive_nnls",
    objective="delta_anchor",
)

DEFAULT_CODEC_AGNOSTIC_DELTA_PCT_SURROGATE = StructuredRateSurrogate(
    bias=0.0,
    weights={
        "coeff_bpp": 0.0,
        "mv_expected_l1": 0.03929403852168153,
        "q_hf_abs_mean": 0.07100603455403329,
        "q_nz_soft_ratio": 0.0,
        "q_ge2_soft_ratio": 0.0,
        "residual_abs_mean": 0.0,
    },
    scales=dict(DEFAULT_FEATURE_SCALES),
    transform="additive_nnls",
    objective="delta_anchor_percent_relu",
)

NAMED_SURROGATES = {
    "delta_anchored": DEFAULT_DELTA_ANCHORED_SURROGATE,
    "absolute_additive": DEFAULT_ABSOLUTE_ADDITIVE_SURROGATE,
    "absolute_log1p": DEFAULT_ABSOLUTE_LOG1P_SURROGATE,
    "codec_agnostic": DEFAULT_CODEC_AGNOSTIC_SURROGATE,
    "codec_agnostic_delta": DEFAULT_CODEC_AGNOSTIC_DELTA_SURROGATE,
    "codec_agnostic_delta_pct": DEFAULT_CODEC_AGNOSTIC_DELTA_PCT_SURROGATE,
}


def load_named_or_json_surrogate(name: str, json_path: Path | None = None) -> StructuredRateSurrogate:
    if json_path is not None:
        data = json.loads(json_path.read_text())
        return StructuredRateSurrogate.from_dict(data)
    try:
        surrogate = NAMED_SURROGATES[name]
    except KeyError as exc:
        allowed = ", ".join(sorted(NAMED_SURROGATES))
        raise ValueError(f"unknown structured surrogate '{name}', expected one of: {allowed}") from exc
    return StructuredRateSurrogate.from_dict(surrogate.to_dict())
