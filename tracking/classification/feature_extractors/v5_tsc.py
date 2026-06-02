"""TSC v5 feature extractor family.

Design
------
* **8 channels** (full GDM): 1 Geometry + 4 Motion + 3 Deep Texture
* **Physical units:** cm (via depth scale conversion, same as tab_v7)
* **Displacement:** step-wise and cumulative dx/dy
* **Ablation variants:** G / D / M / GD / GM / DM / GDM (full)
* **Sample steps:** 32 / 64 / 128 / 256 / 512 (configurable, 256 default)

Channel layout (internal, full 8-ch)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
0  csa_t              — CSA (cm²) per-frame                      [G]
1  displacement_x     — step-wise x displacement (cm): cx[t]-cx[t-1]  [M]
2  displacement_y     — step-wise y displacement (cm): cy[t]-cy[t-1]  [M]
3  deep_tex_0         — ConvNeXt PCA/projection ch 0             [D]
4  deep_tex_1         — ConvNeXt PCA/projection ch 1             [D]
5  deep_tex_2         — ConvNeXt PCA/projection ch 2             [D]

Registered names
~~~~~~~~~~~~~~~~
- ``tsc_v5``  / ``tsc_v5_32`` / ``tsc_v5_64`` / ``tsc_v5_128`` / ``tsc_v5_512``
- ``tsc_v5_gd`` / ``tsc_v5_gd_64`` / ...
- ``tsc_v5_gm`` / ``tsc_v5_gm_64`` / ...
- ``tsc_v5_dm`` / ``tsc_v5_dm_64`` / ...
- ``tsc_v5_g``  / ``tsc_v5_g_64``  / ...
- ``tsc_v5_d``  / ``tsc_v5_d_64``  / ...
- ``tsc_v5_m``  / ``tsc_v5_m_64``  / ...
- ``tsc_latest`` → ``tsc_v5``
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import FEATURE_EXTRACTOR_REGISTRY
from .v3lite import _condition_dense, _condition_sparse, _interp_channel
from .v3pro_tsc import TimeSeriesV3ProFeatureExtractor, _pca_fit_transform, _pca_transform
from .v6 import (
    lookup_depth_scale_from_table,
    resolve_depth_scale_for_video,
    scale_predictions_to_cm,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

N_GEOMETRY_V5 = 1        # csa_t
N_MOTION_V5 = 4          # step-wise dx/dy, cumulative dx/dy
N_DEEP_TEX_EMBED_V5 = 3  # deep_tex_0..2
N_DEEP_EVIDENCE_V5 = 1   # frame-wise soft P(disease) from texture pretrain head
N_DEEP_TEX_V5 = N_DEEP_TEX_EMBED_V5 + N_DEEP_EVIDENCE_V5
N_TS_CHANNELS_V5 = N_GEOMETRY_V5 + N_MOTION_V5 + N_DEEP_TEX_V5  # 8

# Internal indices when all channels are active
_IDX_CSA = 0
_IDX_DISP_X = 1
_IDX_DISP_Y = 2
_IDX_CUM_DISP_X = 3
_IDX_CUM_DISP_Y = 4
_IDX_DEEP_START = 5  # 5, 6, 7


def _circularity(area: float, perimeter: float) -> float:
    if perimeter <= 0:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter ** 2))


# ═══════════════════════════════════════════════════════════════════════════════
# Core channel builder
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_ts_channels_v5(
    samples: Sequence[FramePrediction],
    *,
    n_steps: int = 256,
    interp_method: str = "pchip",
    include_geometry: bool = True,
    include_motion: bool = True,
    include_texture: bool = True,
) -> np.ndarray:
    """Build ``(n_active_channels, n_steps)`` channel matrix for tsc_v5.

    Channel layout (when all groups are included):
        0  csa_t              [G]
        1  displacement_x     [M]  step-wise x disp
        2  displacement_y     [M]  step-wise y disp
        3  cumulative_displacement_x  [M]  x disp from first frame
        4  cumulative_displacement_y  [M]  y disp from first frame
        5..7  deep_tex (zeros) [D]  filled later in finalize_batch

    Returns shape ``(n_active_channels, n_steps)`` float32.
    """
    n_geo = N_GEOMETRY_V5 if include_geometry else 0
    n_mot = N_MOTION_V5 if include_motion else 0
    n_tex = N_DEEP_TEX_V5 if include_texture else 0
    n_ch = n_geo + n_mot + n_tex

    if not samples or n_ch == 0:
        return np.zeros((max(n_ch, 1), int(n_steps)), dtype=np.float32)

    # ── Sort by frame index ──
    ordered = sorted(samples, key=lambda s: int(s.frame_index))
    frame_indices = np.array([int(s.frame_index) for s in ordered], dtype=np.int64)
    bboxes = np.array([s.bbox for s in ordered], dtype=np.float64).reshape(-1, 4)
    n_raw = len(ordered)

    # ── Build sparse geometry ──
    csa_sparse = np.zeros((n_raw,), dtype=np.float64)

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

    # ── Build sparse centroids ──
    cx_sparse = bboxes[:, 0] + bboxes[:, 2] / 2.0
    cy_sparse = bboxes[:, 1] + bboxes[:, 3] / 2.0

    # ── Hampel on sparse channels ──
    cx_sparse = _condition_sparse(cx_sparse)
    cy_sparse = _condition_sparse(cy_sparse)
    csa_sparse = _condition_sparse(csa_sparse)

    # ── Build full-length timeline and interpolate ──
    T = int(max(1, int(frame_indices[-1]) + 1))
    t_all = np.arange(T, dtype=np.float64)
    t_known = frame_indices.astype(np.float64)

    cx_full = _interp_channel(t_known, cx_sparse, t_all, interp_method)
    cy_full = _interp_channel(t_known, cy_sparse, t_all, interp_method)
    csa_full = _interp_channel(t_known, csa_sparse, t_all, interp_method)

    # ── Post-interpolation S-G smoothing ──
    cx_full = _condition_dense(cx_full)
    cy_full = _condition_dense(cy_full)
    csa_full = _condition_dense(csa_full)

    # ── Derive motion channels ──
    # Step-wise displacement: dx[t] = cx[t] - cx[t-1]
    disp_x = np.zeros((T,), dtype=np.float64)
    disp_y = np.zeros((T,), dtype=np.float64)
    if T > 1:
        disp_x[1:] = np.diff(cx_full)
        disp_y[1:] = np.diff(cy_full)
    cum_disp_x = cx_full - cx_full[0]
    cum_disp_y = cy_full - cy_full[0]

    # ── Assemble timeline (T, n_ch) ──
    timeline = np.zeros((T, n_ch), dtype=np.float64)
    ch = 0

    if include_geometry:
        timeline[:, ch] = csa_full;      ch += 1

    if include_motion:
        timeline[:, ch] = disp_x;   ch += 1
        timeline[:, ch] = disp_y;   ch += 1
        timeline[:, ch] = cum_disp_x;   ch += 1
        timeline[:, ch] = cum_disp_y;   ch += 1

    if include_texture:
        # Channels ch..ch+2 remain zeros → filled by finalize_batch
        ch += N_DEEP_TEX_V5

    # ── Guard NaN / Inf ──
    np.nan_to_num(timeline, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Uniform resample T → n_steps ──
    resample_idx = np.round(np.linspace(0, T - 1, int(n_steps))).astype(int)
    resample_idx = np.clip(resample_idx, 0, T - 1)
    return timeline[resample_idx, :].T.astype(np.float32)  # (n_ch, n_steps)


# ═══════════════════════════════════════════════════════════════════════════════
# Base class
# ═══════════════════════════════════════════════════════════════════════════════

class _TimeSeriesV5Base(TimeSeriesV3ProFeatureExtractor):
    """Base class for all tsc_v5 variants.

    Subclasses toggle ``INCLUDE_GEOMETRY``, ``INCLUDE_TEXTURE``,
    ``INCLUDE_MOTION`` to select channel groups.
    """

    INCLUDE_GEOMETRY: bool = True
    INCLUDE_TEXTURE: bool = True
    INCLUDE_MOTION: bool = True

    name = "TimeSeriesV5Features"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params=params)

        raw_cfg = dict(params or {})

        # ── Depth scale ──
        raw_lookup = raw_cfg.get("depth_scale_lookup")
        self._depth_scale_lookup: Dict[str, Any] = dict(raw_lookup) if isinstance(raw_lookup, dict) else {}
        self._depth_scale_lookup_strict = bool(
            raw_cfg.get("depth_scale_lookup_strict", bool(self._depth_scale_lookup))
        )

        # ── Step size ──
        self._n_steps = int(raw_cfg.get("n_steps", getattr(self, "_default_n_steps", 256)))

        # ── Channel counts ──
        n_geo = N_GEOMETRY_V5 if self.INCLUDE_GEOMETRY else 0
        n_mot = N_MOTION_V5 if self.INCLUDE_MOTION else 0
        n_tex = N_DEEP_TEX_V5 if self.INCLUDE_TEXTURE else 0

        self._n_geo = n_geo
        self._n_mot = n_mot
        self._n_tex = n_tex
        self._n_channels = n_geo + n_mot + n_tex

        if self._n_channels == 0:
            raise ValueError("tsc_v5: at least one channel group must be included")

        self._texture_embedding_dim = N_DEEP_TEX_EMBED_V5

        # Override texture dim for deep texture PCA/projection plus soft evidence.
        if self.INCLUDE_TEXTURE:
            if self._texture_mode != "freeze" and self._texture_dim != N_DEEP_TEX_EMBED_V5:
                logger.warning(
                    "tsc_v5 %s mode uses projected texture channels=%d; "
                    "overriding texture_dim from %d to %d.",
                    self._texture_mode, N_DEEP_TEX_EMBED_V5,
                    self._texture_dim, N_DEEP_TEX_EMBED_V5,
                )
            self._texture_dim = N_DEEP_TEX_V5

        # ── Build flat keys ──
        self._flat_len = self._n_channels * self._n_steps
        self._video_keys = [f"tsv5_{i:04d}" for i in range(self._flat_len)]
        self._subject_keys = list(self._video_keys)

        # ── Deep texture channel slice (within the active channel layout) ──
        self._deep_start = n_geo + n_mot  # first texture channel index

    def _resolve_depth_scale(self, video_path: Optional[str]) -> Any:
        """Resolve depth scale using lookup table first, then auto-estimation."""
        depth_scale = lookup_depth_scale_from_table(video_path, self._depth_scale_lookup)
        if depth_scale is None and not self._depth_scale_lookup_strict:
            depth_scale = resolve_depth_scale_for_video(video_path)
        return depth_scale

    def extract_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str] = None,
    ) -> Dict[str, float]:
        # ── Depth scale conversion ──
        depth_scale = self._resolve_depth_scale(video_path)
        scaled_samples = scale_predictions_to_cm(samples, depth_scale)

        # ── Build base channels (geometry + motion) ──
        ts_base = _extract_ts_channels_v5(
            scaled_samples,
            n_steps=self._n_steps,
            interp_method=self._interp_method,
            include_geometry=self.INCLUDE_GEOMETRY,
            include_motion=self.INCLUDE_MOTION,
            include_texture=self.INCLUDE_TEXTURE,
        )

        # ── Texture timeline (raw, for PCA in finalize_batch) ──
        tex_raw = None
        if self.INCLUDE_TEXTURE:
            tex_raw = self._extract_texture_ts(samples, video_path, self._n_steps)

        # ── Flatten to dict ──
        flat = ts_base.flatten(order="C")
        feat: Dict[str, float] = OrderedDict()
        for i, value in enumerate(flat):
            feat[f"tsv5_{i:04d}"] = float(value)
        feat["_ts_n_vars"] = float(self._n_channels)
        feat["_ts_n_timesteps"] = float(self._n_steps)

        if tex_raw is not None:
            if self._texture_mode == "freeze":
                feat["_raw_convnext_ts"] = tex_raw
            else:
                feat["_proj_convnext_ts"] = tex_raw
        return feat

    def finalize_batch(
        self,
        features_list: Sequence[Dict[str, float]],
        *,
        fit: bool = True,
    ) -> Sequence[Dict[str, float]]:
        if not features_list:
            return []

        result = list(features_list)
        deep_slice = slice(self._deep_start, self._deep_start + self._n_tex)

        # ── Fill texture channels ──
        if self.INCLUDE_TEXTURE:
            if self._texture_mode == "freeze":
                raw_mats: List[np.ndarray] = []
                indices: List[int] = []
                for i, feat in enumerate(features_list):
                    rm = feat.get("_raw_convnext_ts")
                    if rm is not None:
                        raw_mats.append(np.asarray(rm, dtype=np.float64))
                        indices.append(i)

                if raw_mats:
                    all_frames = np.vstack(raw_mats)
                    target = N_DEEP_TEX_EMBED_V5

                    if fit:
                        reduced_all, self._pca_mean, self._pca_components = _pca_fit_transform(
                            all_frames, target
                        )
                    else:
                        if self._pca_mean is None or self._pca_components is None:
                            raise RuntimeError(
                                "PCA state is not available. "
                                "finalize_batch(fit=True) must run on training set first."
                            )
                        reduced_all = _pca_transform(
                            all_frames, self._pca_mean, self._pca_components, target
                        )

                    offset = 0
                    for idx, row_idx in enumerate(indices):
                        n_frames = raw_mats[idx].shape[0]
                        reduced_video = reduced_all[offset: offset + n_frames]
                        offset += n_frames

                        feat = dict(result[row_idx])
                        vec = np.array(
                            [feat.get(k, 0.0) for k in self._video_keys],
                            dtype=np.float32,
                        )
                        ts = vec.reshape(self._n_channels, self._n_steps)

                        n_fill = min(self._n_steps, reduced_video.shape[0])
                        for ch in range(N_DEEP_TEX_EMBED_V5):
                            ts[self._deep_start + ch, :n_fill] = (
                                reduced_video[:n_fill, ch].astype(np.float32)
                            )
                        evidence_ch = self._deep_start + N_DEEP_TEX_EMBED_V5
                        if evidence_ch < self._deep_start + self._n_tex:
                            ts[evidence_ch, :] = 0.0

                        flat = ts.flatten(order="C")
                        cleaned: Dict[str, float] = OrderedDict()
                        for j, key in enumerate(self._video_keys):
                            cleaned[key] = float(flat[j])
                        result[row_idx] = cleaned
            else:
                # pretrain / learnable mode
                for i, feat in enumerate(features_list):
                    proj = feat.get("_proj_convnext_ts")
                    if proj is None:
                        continue
                    proj_arr = np.asarray(proj, dtype=np.float32)
                    if proj_arr.ndim != 2:
                        continue

                    n_fill = min(self._n_steps, proj_arr.shape[0])
                    n_tex = min(N_DEEP_TEX_V5, proj_arr.shape[1])
                    vec = np.array(
                        [feat.get(k, 0.0) for k in self._video_keys],
                        dtype=np.float32,
                    )
                    ts = vec.reshape(self._n_channels, self._n_steps)
                    for ch in range(n_tex):
                        ts[self._deep_start + ch, :n_fill] = (
                            proj_arr[:n_fill, ch].astype(np.float32)
                        )

                    flat = ts.flatten(order="C")
                    cleaned: Dict[str, float] = OrderedDict()
                    for j, key in enumerate(self._video_keys):
                        cleaned[key] = float(flat[j])
                    result[i] = cleaned

        # ── Per-channel Z-score standardization ──
        mats = np.zeros(
            (len(result), self._n_channels, self._n_steps), dtype=np.float64
        )
        for i, feat in enumerate(result):
            vec = np.array(
                [feat.get(k, 0.0) for k in self._video_keys], dtype=np.float64
            )
            mats[i] = vec.reshape(self._n_channels, self._n_steps)

        if fit:
            self._channel_mean = mats.mean(axis=(0, 2))
            self._channel_std = mats.std(axis=(0, 2))
            self._channel_std = np.where(self._channel_std < 1e-9, 1.0, self._channel_std)
            # Bypass z-score for deep texture channels
            if self.INCLUDE_TEXTURE:
                self._channel_mean[deep_slice] = 0.0
                self._channel_std[deep_slice] = 1.0
        else:
            if self._channel_mean is None or self._channel_std is None:
                raise RuntimeError(
                    "Global channel scaler is not fitted. "
                    "finalize_batch(fit=True) must run on training first."
                )

        mean = self._channel_mean.reshape(1, self._n_channels, 1)
        std = self._channel_std.reshape(1, self._n_channels, 1)
        mats = (mats - mean) / std
        np.nan_to_num(mats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        out: List[Dict[str, float]] = []
        for i in range(len(result)):
            flat = mats[i].reshape(-1)
            cleaned: Dict[str, float] = OrderedDict()
            for j, key in enumerate(self._video_keys):
                cleaned[key] = float(flat[j])
            out.append(cleaned)
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# Variant classes (GDM ablation)
# ═══════════════════════════════════════════════════════════════════════════════

class TimeSeriesV5FeatureExtractor(_TimeSeriesV5Base):
    """Full GDM variant (8 channels)."""
    name = "TimeSeriesV5Features"


class TimeSeriesV5GDFeatureExtractor(_TimeSeriesV5Base):
    """Geometry + Deep Texture (4 channels)."""
    name = "TimeSeriesV5GDFeatures"
    INCLUDE_MOTION = False


class TimeSeriesV5GMFeatureExtractor(_TimeSeriesV5Base):
    """Geometry + Motion (5 channels)."""
    name = "TimeSeriesV5GMFeatures"
    INCLUDE_TEXTURE = False


class TimeSeriesV5DMFeatureExtractor(_TimeSeriesV5Base):
    """Deep Texture + Motion (7 channels)."""
    name = "TimeSeriesV5DMFeatures"
    INCLUDE_GEOMETRY = False


class TimeSeriesV5GFeatureExtractor(_TimeSeriesV5Base):
    """Geometry only (1 channel)."""
    name = "TimeSeriesV5GFeatures"
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


class TimeSeriesV5DFeatureExtractor(_TimeSeriesV5Base):
    """Deep Texture only (3 channels)."""
    name = "TimeSeriesV5DFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


class TimeSeriesV5MFeatureExtractor(_TimeSeriesV5Base):
    """Motion only (4 channels)."""
    name = "TimeSeriesV5MFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False


# ═══════════════════════════════════════════════════════════════════════════════
# Registration: variant × step-size
# ═══════════════════════════════════════════════════════════════════════════════

# Map: (suffix, class)
_VARIANT_MAP: List[tuple] = [
    ("",   TimeSeriesV5FeatureExtractor),
    ("_gd", TimeSeriesV5GDFeatureExtractor),
    ("_gm", TimeSeriesV5GMFeatureExtractor),
    ("_dm", TimeSeriesV5DMFeatureExtractor),
    ("_g",  TimeSeriesV5GFeatureExtractor),
    ("_d",  TimeSeriesV5DFeatureExtractor),
    ("_m",  TimeSeriesV5MFeatureExtractor),
]

# Step sizes: (suffix, default_n_steps)
_STEP_MAP: List[tuple] = [
    ("",     256),   # no suffix = 256 steps (default)
    ("_32",  32),
    ("_64",  64),
    ("_128", 128),
    ("_512", 512),
]


def _make_step_variant(base_cls: type, default_steps: int) -> type:
    """Create a thin subclass with a different default step count."""
    cls_name = f"{base_cls.__name__}_{default_steps}"
    return type(cls_name, (base_cls,), {"_default_n_steps": default_steps})


def _register_all_variants() -> None:
    """Programmatically register all variant × step-size combinations."""
    for var_suffix, var_cls in _VARIANT_MAP:
        for step_suffix, step_val in _STEP_MAP:
            reg_name = f"tsc_v5{var_suffix}{step_suffix}"
            actual_cls = _make_step_variant(var_cls, step_val)
            FEATURE_EXTRACTOR_REGISTRY[reg_name] = actual_cls
            # Also register uppercase variants for GD/GM/DM etc.
            reg_upper = f"tsc_v5{var_suffix.upper()}{step_suffix}"
            if reg_upper != reg_name:
                FEATURE_EXTRACTOR_REGISTRY[reg_upper] = actual_cls

    # tsc_latest → tsc_v5 (full GDM, 256 steps)
    FEATURE_EXTRACTOR_REGISTRY["tsc_latest"] = _make_step_variant(
        TimeSeriesV5FeatureExtractor, 256
    )


_register_all_variants()


# ═══════════════════════════════════════════════════════════════════════════════
# Exports
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    "N_GEOMETRY_V5",
    "N_MOTION_V5",
    "N_DEEP_TEX_V5",
    "N_TS_CHANNELS_V5",
    "TimeSeriesV5FeatureExtractor",
    "TimeSeriesV5GDFeatureExtractor",
    "TimeSeriesV5GMFeatureExtractor",
    "TimeSeriesV5DMFeatureExtractor",
    "TimeSeriesV5GFeatureExtractor",
    "TimeSeriesV5DFeatureExtractor",
    "TimeSeriesV5MFeatureExtractor",
]
