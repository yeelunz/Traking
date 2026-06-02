"""TabX feature extractor family.

TabX keeps the TabV8 geometry, texture, depth-scale conversion, and z-score
pipeline, but replaces MOMENT motion embeddings with compact trajectory
statistics selected from GT-motion LOSO experiments:

* net displacement: endpoint-to-endpoint travel distance
* displacement_y_std: vertical step variability
* motion efficiency: net displacement / total path length
* range_y: vertical trajectory span
* pca_minor_ratio: minor/major trajectory spread ratio
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import register_feature_extractor
from .v8 import (
    TAB_V8_GEOMETRY_KEYS,
    TAB_V8_TEXTURE_EVIDENCE_KEY,
    _MotionStaticV8Base,
)


TAB_X_MOTION_KEYS: List[str] = [
    "displacement_y_std",
    "net_displacement",
    "motion_efficiency",
    "range_y",
    "pca_minor_ratio",
]

TAB_X_TEXTURE_EMBED_DIM: int = 5
TAB_X_TEXTURE_KEYS: List[str] = [
    *[f"cnn_features_{i:02d}" for i in range(TAB_X_TEXTURE_EMBED_DIM)],
    TAB_V8_TEXTURE_EVIDENCE_KEY,
]

TAB_X_TOTAL_DIM: int = (
    len(TAB_V8_GEOMETRY_KEYS)
    + len(TAB_X_TEXTURE_KEYS)
    + len(TAB_X_MOTION_KEYS)
)


def _compute_tabx_motion(
    samples: Sequence[FramePrediction],
    *,
    displacement_scale: float = 1.0,
) -> np.ndarray:
    """Return compact motion stats selected for signal and jitter robustness."""
    zeros = np.zeros((len(TAB_X_MOTION_KEYS),), dtype=np.float32)
    if not samples:
        return zeros

    ordered = sorted(samples, key=lambda s: int(s.frame_index))
    centers: List[tuple[float, float]] = []
    scale = float(displacement_scale)
    for sample in ordered:
        try:
            x, y, w, h = [float(v) for v in sample.bbox]
        except Exception:
            continue
        centers.append(((x + w / 2.0) * scale, (y + h / 2.0) * scale))

    if len(centers) < 2:
        return zeros

    arr = np.asarray(centers, dtype=np.float64)
    dx = np.diff(arr[:, 0])
    dy = np.diff(arr[:, 1])
    if dx.size == 0 or dy.size == 0:
        return zeros
    step_dist = np.hypot(dx, dy)
    path_length = float(step_dist.sum())
    net_displacement = float(np.hypot(arr[-1, 0] - arr[0, 0], arr[-1, 1] - arr[0, 1]))
    motion_efficiency = float(net_displacement / max(path_length, 1e-9))
    range_y = float(np.ptp(arr[:, 1]))
    pca_minor_ratio = 0.0
    if arr.shape[0] >= 3:
        centered = arr - arr.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        if np.all(np.isfinite(cov)):
            eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
            minor = float(np.sqrt(eigvals[0]))
            major = float(np.sqrt(eigvals[1]))
            pca_minor_ratio = float(minor / max(major, 1e-9))

    feat = np.array(
        [
            float(dy.std()),
            net_displacement,
            motion_efficiency,
            range_y,
            pca_minor_ratio,
        ],
        dtype=np.float64,
    )
    np.nan_to_num(feat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.astype(np.float32)


class _TabXBase(_MotionStaticV8Base):
    """TabV8-compatible base with compact displacement motion features."""

    name = "TabXFeatures"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params=params)

        self._motion_mode = "tabx_stats"
        self._motion_keys = list(TAB_X_MOTION_KEYS) if self.INCLUDE_MOTION else []
        self._static_keys = list(TAB_V8_GEOMETRY_KEYS) if self.INCLUDE_GEOMETRY else []
        self._texture_embedding_dim = TAB_X_TEXTURE_EMBED_DIM if self.INCLUDE_TEXTURE else 0
        self._texture_dim = len(TAB_X_TEXTURE_KEYS) if self.INCLUDE_TEXTURE else 0
        self._texture_keys = list(TAB_X_TEXTURE_KEYS[: self._texture_dim])
        if self.INCLUDE_TEXTURE:
            self._texture_evidence_all_frames = True

        self._non_deep_dim = len(self._motion_keys) + len(self._static_keys)
        self._video_keys = self._motion_keys + self._static_keys + self._texture_keys
        self._subject_keys = list(self._video_keys)
        self._public_video_keys = self._static_keys + self._texture_keys + self._motion_keys
        self._public_subject_keys = list(self._public_video_keys)

    def _extract_moment_motion_vector_v8(
        self,
        samples: Sequence[FramePrediction],
        *,
        displacement_scale: float = 1.0,
    ) -> Dict[str, Any]:
        return {
            "motion": _compute_tabx_motion(
                samples,
                displacement_scale=displacement_scale,
            )
        }

    def aggregate_subject(self, video_features: Sequence[Dict[str, float]]) -> Dict[str, float]:
        subject = super().aggregate_subject(video_features)
        out: Dict[str, float] = OrderedDict()
        for key in self._public_subject_keys:
            out[key] = float(subject.get(key, 0.0))
        return out


@register_feature_extractor("tabX")
@register_feature_extractor("tabx")
@register_feature_extractor("tab_x")
class TabXFeatureExtractor(_TabXBase):
    """Geometry + deep texture + compact motion = 15D."""

    name = "TabXFeatures"


@register_feature_extractor("tabX_GD")
@register_feature_extractor("tabX_gd")
@register_feature_extractor("tabx_gd")
@register_feature_extractor("tab_x_gd")
class TabXGDFeatureExtractor(_TabXBase):
    """Geometry + deep texture, no motion = 10D."""

    name = "TabXGDFeatures"
    INCLUDE_MOTION = False


@register_feature_extractor("tabX_GM")
@register_feature_extractor("tabX_gm")
@register_feature_extractor("tabx_gm")
@register_feature_extractor("tab_x_gm")
class TabXGMFeatureExtractor(_TabXBase):
    """Geometry + compact motion, no texture = 7D."""

    name = "TabXGMFeatures"
    INCLUDE_TEXTURE = False


@register_feature_extractor("tabX_DM")
@register_feature_extractor("tabX_dm")
@register_feature_extractor("tabx_dm")
@register_feature_extractor("tab_x_dm")
class TabXDMFeatureExtractor(_TabXBase):
    """Deep texture + compact motion, no geometry = 13D."""

    name = "TabXDMFeatures"
    INCLUDE_GEOMETRY = False


@register_feature_extractor("tabX_G")
@register_feature_extractor("tabX_g")
@register_feature_extractor("tabx_g")
@register_feature_extractor("tab_x_g")
class TabXGFeatureExtractor(_TabXBase):
    """Geometry only = 2D."""

    name = "TabXGFeatures"
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


@register_feature_extractor("tabX_D")
@register_feature_extractor("tabX_d")
@register_feature_extractor("tabx_d")
@register_feature_extractor("tab_x_d")
class TabXDFeatureExtractor(_TabXBase):
    """Deep texture only = 8D."""

    name = "TabXDFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


@register_feature_extractor("tabX_M")
@register_feature_extractor("tabX_m")
@register_feature_extractor("tabx_m")
@register_feature_extractor("tab_x_m")
class TabXMFeatureExtractor(_TabXBase):
    """Compact motion only = 5D."""

    name = "TabXMFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False
