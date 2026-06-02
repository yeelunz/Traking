"""TSC vX feature extractor family.

Full vX uses 4 channels:
0  csa_t                         calibrated CSA in cm^2
1  displacement_t                calibrated centroid step distance in cm
2  cumulative_displacement_ratio cumulative path length / total path length
3  deep_soft_prob_t              frame-wise P(disease) from the texture head
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import FEATURE_EXTRACTOR_REGISTRY
from .v3lite import _condition_dense, _condition_sparse, _interp_channel
from .v3pro_tsc import N_TEX_CHANNELS_V3PRO, TimeSeriesV3ProFeatureExtractor
from .v6 import (
    lookup_depth_scale_from_table,
    resolve_depth_scale_for_video,
    scale_predictions_to_cm,
)

logger = logging.getLogger(__name__)

N_GEOMETRY_VX = 1
N_MOTION_VX = 2
N_DEEP_TEX_VX = 1
N_TS_CHANNELS_VX = N_GEOMETRY_VX + N_MOTION_VX + N_DEEP_TEX_VX

# The extractor only emits the soft probability, but the texture pretrain head
# still needs a projection width internally.
N_DEEP_TEX_EMBED_VX_HEAD = 5


def _extract_ts_channels_vx(
    samples: Sequence[FramePrediction],
    *,
    n_steps: int = 256,
    interp_method: str = "pchip",
    include_geometry: bool = True,
    include_motion: bool = True,
    include_texture: bool = True,
) -> np.ndarray:
    n_geo = N_GEOMETRY_VX if include_geometry else 0
    n_mot = N_MOTION_VX if include_motion else 0
    n_tex = N_DEEP_TEX_VX if include_texture else 0
    n_ch = n_geo + n_mot + n_tex
    if not samples or n_ch == 0:
        return np.zeros((max(n_ch, 1), int(n_steps)), dtype=np.float32)

    ordered = sorted(samples, key=lambda s: int(s.frame_index))
    frame_indices = np.asarray([int(s.frame_index) for s in ordered], dtype=np.int64)
    bboxes = np.asarray([s.bbox for s in ordered], dtype=np.float64).reshape(-1, 4)

    csa_sparse = np.zeros((len(ordered),), dtype=np.float64)
    for i, sample in enumerate(ordered):
        bw = max(float(sample.bbox[2]), 0.0)
        bh = max(float(sample.bbox[3]), 0.0)
        area = 0.0
        if sample.segmentation and sample.segmentation.stats:
            stats = sample.segmentation.stats
            area = float(getattr(stats, "area_px", 0.0) or 0.0)
        if area <= 0.0:
            area = float(bw * bh)
        csa_sparse[i] = area

    cx_sparse = bboxes[:, 0] + bboxes[:, 2] / 2.0
    cy_sparse = bboxes[:, 1] + bboxes[:, 3] / 2.0
    cx_sparse = _condition_sparse(cx_sparse)
    cy_sparse = _condition_sparse(cy_sparse)
    csa_sparse = _condition_sparse(csa_sparse)

    total_frames = int(max(1, int(frame_indices[-1]) + 1))
    t_all = np.arange(total_frames, dtype=np.float64)
    t_known = frame_indices.astype(np.float64)
    cx_full = _condition_dense(_interp_channel(t_known, cx_sparse, t_all, interp_method))
    cy_full = _condition_dense(_interp_channel(t_known, cy_sparse, t_all, interp_method))
    csa_full = _condition_dense(_interp_channel(t_known, csa_sparse, t_all, interp_method))

    displacement = np.zeros((total_frames,), dtype=np.float64)
    if total_frames > 1:
        dx = np.diff(cx_full)
        dy = np.diff(cy_full)
        displacement[1:] = np.sqrt(dx * dx + dy * dy)

    cumulative_path = np.cumsum(displacement)
    total_path = float(cumulative_path[-1]) if cumulative_path.size else 0.0
    if np.isfinite(total_path) and total_path > 1e-9:
        cumulative_ratio = cumulative_path / total_path
    else:
        cumulative_ratio = np.zeros_like(cumulative_path)

    timeline = np.zeros((total_frames, n_ch), dtype=np.float64)
    ch = 0
    if include_geometry:
        timeline[:, ch] = csa_full
        ch += 1
    if include_motion:
        timeline[:, ch] = displacement
        ch += 1
        timeline[:, ch] = cumulative_ratio
        ch += 1
    if include_texture:
        ch += N_DEEP_TEX_VX

    np.nan_to_num(timeline, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    resample_idx = np.round(np.linspace(0, total_frames - 1, int(n_steps))).astype(int)
    resample_idx = np.clip(resample_idx, 0, total_frames - 1)
    return timeline[resample_idx, :].T.astype(np.float32)


class _TimeSeriesVXBase(TimeSeriesV3ProFeatureExtractor):
    INCLUDE_GEOMETRY: bool = True
    INCLUDE_TEXTURE: bool = True
    INCLUDE_MOTION: bool = True

    name = "TimeSeriesVXFeatures"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        raw_cfg = dict(params or {})
        parent_cfg = dict(raw_cfg)
        parent_cfg.setdefault("texture_dim", N_TEX_CHANNELS_V3PRO)
        super().__init__(params=parent_cfg)

        raw_lookup = raw_cfg.get("depth_scale_lookup")
        self._depth_scale_lookup: Dict[str, Any] = dict(raw_lookup) if isinstance(raw_lookup, dict) else {}
        self._depth_scale_lookup_strict = bool(
            raw_cfg.get("depth_scale_lookup_strict", bool(self._depth_scale_lookup))
        )
        self._n_steps = int(raw_cfg.get("n_steps", getattr(self, "_default_n_steps", 256)))

        self._n_geo = N_GEOMETRY_VX if self.INCLUDE_GEOMETRY else 0
        self._n_mot = N_MOTION_VX if self.INCLUDE_MOTION else 0
        self._n_tex = N_DEEP_TEX_VX if self.INCLUDE_TEXTURE else 0
        self._n_channels = self._n_geo + self._n_mot + self._n_tex
        if self._n_channels == 0:
            raise ValueError("tsc_vx: at least one channel group must be included")

        self._texture_embedding_dim = int(raw_cfg.get("texture_embedding_dim_for_head", N_DEEP_TEX_EMBED_VX_HEAD))
        if self.INCLUDE_TEXTURE:
            self._texture_dim = self._texture_embedding_dim + N_DEEP_TEX_VX

        self._deep_start = self._n_geo + self._n_mot
        self._flat_len = self._n_channels * self._n_steps
        self._video_keys = [f"tsvx_{i:04d}" for i in range(self._flat_len)]
        self._subject_keys = list(self._video_keys)

    def _resolve_depth_scale(self, video_path: Optional[str]) -> Any:
        depth_scale = lookup_depth_scale_from_table(video_path, self._depth_scale_lookup)
        if depth_scale is None and not self._depth_scale_lookup_strict:
            depth_scale = resolve_depth_scale_for_video(video_path)
        return depth_scale

    def extract_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str] = None,
    ) -> Dict[str, float]:
        depth_scale = self._resolve_depth_scale(video_path)
        scaled_samples = scale_predictions_to_cm(samples, depth_scale)
        ts_base = _extract_ts_channels_vx(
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

        flat = ts_base.flatten(order="C")
        feat: Dict[str, float] = OrderedDict()
        for i, value in enumerate(flat):
            feat[f"tsvx_{i:04d}"] = float(value)
        feat["_ts_n_vars"] = float(self._n_channels)
        feat["_ts_n_timesteps"] = float(self._n_steps)
        return feat

    def finalize_batch(
        self,
        features_list: Sequence[Dict[str, float]],
        *,
        fit: bool = True,
    ) -> Sequence[Dict[str, float]]:
        if not features_list:
            return []
        mats = np.zeros((len(features_list), self._n_channels, self._n_steps), dtype=np.float64)
        for i, feat in enumerate(features_list):
            vec = np.asarray([feat.get(k, 0.0) for k in self._video_keys], dtype=np.float64)
            mats[i] = vec.reshape(self._n_channels, self._n_steps)

        if fit:
            self._channel_mean = mats.mean(axis=(0, 2))
            self._channel_std = mats.std(axis=(0, 2))
            self._channel_std = np.where(self._channel_std < 1e-9, 1.0, self._channel_std)
            if self.INCLUDE_TEXTURE:
                self._channel_mean[self._deep_start] = 0.0
                self._channel_std[self._deep_start] = 1.0
        else:
            if self._channel_mean is None or self._channel_std is None:
                raise RuntimeError(
                    "Global channel scaler is not fitted. finalize_batch(fit=True) must run on training first."
                )

        mean = self._channel_mean.reshape(1, self._n_channels, 1)
        std = self._channel_std.reshape(1, self._n_channels, 1)
        mats = (mats - mean) / std
        np.nan_to_num(mats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        out: List[Dict[str, float]] = []
        for i in range(len(features_list)):
            flat = mats[i].reshape(-1)
            cleaned: Dict[str, float] = OrderedDict()
            for j, key in enumerate(self._video_keys):
                cleaned[key] = float(flat[j])
            out.append(cleaned)
        return out


class TimeSeriesVXFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXFeatures"


class TimeSeriesVXGDFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXGDFeatures"
    INCLUDE_MOTION = False


class TimeSeriesVXGMFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXGMFeatures"
    INCLUDE_TEXTURE = False


class TimeSeriesVXDMFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXDMFeatures"
    INCLUDE_GEOMETRY = False


class TimeSeriesVXGFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXGFeatures"
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


class TimeSeriesVXDFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXDFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


class TimeSeriesVXMFeatureExtractor(_TimeSeriesVXBase):
    name = "TimeSeriesVXMFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False


_VARIANT_MAP: List[tuple] = [
    ("", TimeSeriesVXFeatureExtractor),
    ("_gd", TimeSeriesVXGDFeatureExtractor),
    ("_gm", TimeSeriesVXGMFeatureExtractor),
    ("_dm", TimeSeriesVXDMFeatureExtractor),
    ("_g", TimeSeriesVXGFeatureExtractor),
    ("_d", TimeSeriesVXDFeatureExtractor),
    ("_m", TimeSeriesVXMFeatureExtractor),
]
_STEP_MAP: List[tuple] = [
    ("", 256),
    ("_32", 32),
    ("_64", 64),
    ("_128", 128),
    ("_512", 512),
]


def _make_step_variant(base_cls: type, default_steps: int) -> type:
    cls_name = f"{base_cls.__name__}_{default_steps}"
    return type(cls_name, (base_cls,), {"_default_n_steps": default_steps})


def _register_all_variants() -> None:
    for var_suffix, var_cls in _VARIANT_MAP:
        for step_suffix, step_val in _STEP_MAP:
            actual_cls = _make_step_variant(var_cls, step_val)
            reg_name = f"tsc_vx{var_suffix}{step_suffix}"
            FEATURE_EXTRACTOR_REGISTRY[reg_name] = actual_cls
            reg_upper = f"tsc_vx{var_suffix.upper()}{step_suffix}"
            if reg_upper != reg_name:
                FEATURE_EXTRACTOR_REGISTRY[reg_upper] = actual_cls

    FEATURE_EXTRACTOR_REGISTRY["tscvx"] = _make_step_variant(TimeSeriesVXFeatureExtractor, 256)


_register_all_variants()


__all__ = [
    "N_GEOMETRY_VX",
    "N_MOTION_VX",
    "N_DEEP_TEX_VX",
    "N_DEEP_TEX_EMBED_VX_HEAD",
    "N_TS_CHANNELS_VX",
    "TimeSeriesVXFeatureExtractor",
    "TimeSeriesVXGDFeatureExtractor",
    "TimeSeriesVXGMFeatureExtractor",
    "TimeSeriesVXDMFeatureExtractor",
    "TimeSeriesVXGFeatureExtractor",
    "TimeSeriesVXDFeatureExtractor",
    "TimeSeriesVXMFeatureExtractor",
]
