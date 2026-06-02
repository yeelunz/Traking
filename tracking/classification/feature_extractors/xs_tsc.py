"""TSCXS: TSC vX with interpretable rhythm and path-efficiency motion channels.

Full TSCXS uses four channels:
0  csa_t
1  cumulative_displacement_ratio_t
2  instantaneous_path_efficiency_t
3  deep_soft_prob_t
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import FEATURE_EXTRACTOR_REGISTRY
from .v3lite import _condition_dense, _condition_sparse, _interp_channel
from .v6 import scale_predictions_to_cm
from .vx_tsc import (
    N_DEEP_TEX_EMBED_VX_HEAD,
    N_DEEP_TEX_VX,
    N_GEOMETRY_VX,
    N_MOTION_VX,
    _TimeSeriesVXBase,
)

N_GEOMETRY_XS = N_GEOMETRY_VX
N_MOTION_XS = N_MOTION_VX
N_DEEP_TEX_XS = N_DEEP_TEX_VX
N_DEEP_TEX_EMBED_XS_HEAD = N_DEEP_TEX_EMBED_VX_HEAD
N_TS_CHANNELS_XS = N_GEOMETRY_XS + N_MOTION_XS + N_DEEP_TEX_XS


def _extract_ts_channels_xs(
    samples: Sequence[FramePrediction],
    *,
    n_steps: int = 256,
    interp_method: str = "pchip",
    include_geometry: bool = True,
    include_motion: bool = True,
    include_texture: bool = True,
) -> np.ndarray:
    n_ch = (
        (N_GEOMETRY_XS if include_geometry else 0)
        + (N_MOTION_XS if include_motion else 0)
        + (N_DEEP_TEX_XS if include_texture else 0)
    )
    if not samples or n_ch == 0:
        return np.zeros((max(n_ch, 1), int(n_steps)), dtype=np.float32)

    ordered = sorted(samples, key=lambda s: int(s.frame_index))
    frames = np.asarray([int(s.frame_index) for s in ordered], dtype=np.int64)
    bboxes = np.asarray([s.bbox for s in ordered], dtype=np.float64).reshape(-1, 4)
    csa = np.zeros((len(ordered),), dtype=np.float64)
    for i, sample in enumerate(ordered):
        area = 0.0
        if sample.segmentation and sample.segmentation.stats:
            area = float(getattr(sample.segmentation.stats, "area_px", 0.0) or 0.0)
        if area <= 0.0:
            area = max(float(sample.bbox[2]), 0.0) * max(float(sample.bbox[3]), 0.0)
        csa[i] = area

    total_frames = int(max(1, int(frames[-1]) + 1))
    t_all = np.arange(total_frames, dtype=np.float64)
    t_known = frames.astype(np.float64)
    cx = _condition_dense(_interp_channel(t_known, _condition_sparse(bboxes[:, 0] + bboxes[:, 2] / 2.0), t_all, interp_method))
    cy = _condition_dense(_interp_channel(t_known, _condition_sparse(bboxes[:, 1] + bboxes[:, 3] / 2.0), t_all, interp_method))
    csa_full = _condition_dense(_interp_channel(t_known, _condition_sparse(csa), t_all, interp_method))

    displacement = np.zeros((total_frames,), dtype=np.float64)
    if total_frames > 1:
        displacement[1:] = np.hypot(np.diff(cx), np.diff(cy))
    cumulative_path = np.cumsum(displacement)
    total_path = float(cumulative_path[-1]) if cumulative_path.size else 0.0
    cumulative_ratio = cumulative_path / max(total_path, 1e-9)
    distance_from_start = np.hypot(cx - cx[0], cy - cy[0])
    instantaneous_efficiency = distance_from_start / np.maximum(cumulative_path, 1e-9)
    instantaneous_efficiency[0] = 0.0

    timeline = np.zeros((total_frames, n_ch), dtype=np.float64)
    ch = 0
    if include_geometry:
        timeline[:, ch] = csa_full
        ch += 1
    if include_motion:
        timeline[:, ch] = cumulative_ratio
        timeline[:, ch + 1] = instantaneous_efficiency
        ch += 2
    if include_texture:
        ch += 1

    np.nan_to_num(timeline, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    idx = np.round(np.linspace(0, total_frames - 1, int(n_steps))).astype(int)
    return timeline[np.clip(idx, 0, total_frames - 1), :].T.astype(np.float32)


class _TimeSeriesXSBase(_TimeSeriesVXBase):
    name = "TimeSeriesXSFeatures"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params=params)
        self._video_keys = [f"tsxs_{i:04d}" for i in range(self._flat_len)]
        self._subject_keys = list(self._video_keys)

    def extract_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str] = None,
    ) -> Dict[str, float]:
        scaled_samples = scale_predictions_to_cm(samples, self._resolve_depth_scale(video_path))
        ts_base = _extract_ts_channels_xs(
            scaled_samples,
            n_steps=self._n_steps,
            interp_method=self._interp_method,
            include_geometry=self.INCLUDE_GEOMETRY,
            include_motion=self.INCLUDE_MOTION,
            include_texture=self.INCLUDE_TEXTURE,
        )
        if self.INCLUDE_TEXTURE:
            tex_raw = self._extract_texture_ts(samples, video_path, self._n_steps)
            if tex_raw.ndim == 2 and tex_raw.shape[1] > self._texture_embedding_dim:
                ts_base[self._deep_start, : min(self._n_steps, tex_raw.shape[0])] = tex_raw[
                    : min(self._n_steps, tex_raw.shape[0]), self._texture_embedding_dim
                ]
        return OrderedDict((key, float(value)) for key, value in zip(self._video_keys, ts_base.flatten(order="C")))


class TimeSeriesXSFeatureExtractor(_TimeSeriesXSBase):
    pass


class TimeSeriesXSGDFeatureExtractor(_TimeSeriesXSBase):
    INCLUDE_MOTION = False


class TimeSeriesXSGMFeatureExtractor(_TimeSeriesXSBase):
    INCLUDE_TEXTURE = False


class TimeSeriesXSDMFeatureExtractor(_TimeSeriesXSBase):
    INCLUDE_GEOMETRY = False


class TimeSeriesXSGFeatureExtractor(_TimeSeriesXSBase):
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


class TimeSeriesXSDFeatureExtractor(_TimeSeriesXSBase):
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


class TimeSeriesXSMFeatureExtractor(_TimeSeriesXSBase):
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False


_VARIANTS: List[tuple] = [
    ("", TimeSeriesXSFeatureExtractor),
    ("_gd", TimeSeriesXSGDFeatureExtractor),
    ("_gm", TimeSeriesXSGMFeatureExtractor),
    ("_dm", TimeSeriesXSDMFeatureExtractor),
    ("_g", TimeSeriesXSGFeatureExtractor),
    ("_d", TimeSeriesXSDFeatureExtractor),
    ("_m", TimeSeriesXSMFeatureExtractor),
]
_STEPS = [("", 256), ("_32", 32), ("_64", 64), ("_128", 128), ("_512", 512)]


def _register_all_variants() -> None:
    for variant, base_cls in _VARIANTS:
        for step_suffix, n_steps in _STEPS:
            cls = type(f"{base_cls.__name__}_{n_steps}", (base_cls,), {"_default_n_steps": n_steps})
            FEATURE_EXTRACTOR_REGISTRY[f"tsc_xs{variant}{step_suffix}"] = cls
            FEATURE_EXTRACTOR_REGISTRY[f"tsc_xs{variant.upper()}{step_suffix}"] = cls
    FEATURE_EXTRACTOR_REGISTRY["tscxs"] = FEATURE_EXTRACTOR_REGISTRY["tsc_xs"]


_register_all_variants()

__all__ = ["N_DEEP_TEX_EMBED_XS_HEAD", "N_TS_CHANNELS_XS", "_extract_ts_channels_xs"]
