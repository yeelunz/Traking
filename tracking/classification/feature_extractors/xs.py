"""TabXS: TabX with a paper-friendly one-dimensional motion descriptor."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import register_feature_extractor
from .v8 import TAB_V8_GEOMETRY_KEYS
from .x import TAB_X_TEXTURE_KEYS, _TabXBase


TAB_XS_MOTION_KEYS: List[str] = ["motion_efficiency"]
TAB_XS_TOTAL_DIM = len(TAB_V8_GEOMETRY_KEYS) + len(TAB_X_TEXTURE_KEYS) + len(TAB_XS_MOTION_KEYS)


def _compute_tabxs_motion(
    samples: Sequence[FramePrediction],
    *,
    displacement_scale: float = 1.0,
) -> np.ndarray:
    """Return net displacement / total path length."""
    if not samples:
        return np.zeros((1,), dtype=np.float32)
    centers = []
    scale = float(displacement_scale)
    for sample in sorted(samples, key=lambda s: int(s.frame_index)):
        try:
            x, y, w, h = [float(v) for v in sample.bbox]
        except Exception:
            continue
        centers.append(((x + w / 2.0) * scale, (y + h / 2.0) * scale))
    if len(centers) < 2:
        return np.zeros((1,), dtype=np.float32)
    arr = np.asarray(centers, dtype=np.float64)
    path_length = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
    net_displacement = float(np.linalg.norm(arr[-1] - arr[0]))
    efficiency = net_displacement / max(path_length, 1e-9)
    return np.asarray([efficiency], dtype=np.float32)


class _TabXSBase(_TabXBase):
    name = "TabXSFeatures"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params=params)
        self._motion_mode = "tabxs_stats"
        self._motion_keys = list(TAB_XS_MOTION_KEYS) if self.INCLUDE_MOTION else []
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
        return {"motion": _compute_tabxs_motion(samples, displacement_scale=displacement_scale)}


@register_feature_extractor("tabxs")
@register_feature_extractor("tab_xs")
class TabXSFeatureExtractor(_TabXSBase):
    """Geometry + deep texture + motion efficiency."""


@register_feature_extractor("tabxs_gd")
@register_feature_extractor("tab_xs_gd")
class TabXSGDFeatureExtractor(_TabXSBase):
    INCLUDE_MOTION = False


@register_feature_extractor("tabxs_gm")
@register_feature_extractor("tab_xs_gm")
class TabXSGMFeatureExtractor(_TabXSBase):
    INCLUDE_TEXTURE = False


@register_feature_extractor("tabxs_dm")
@register_feature_extractor("tab_xs_dm")
class TabXSDMFeatureExtractor(_TabXSBase):
    INCLUDE_GEOMETRY = False


@register_feature_extractor("tabxs_g")
@register_feature_extractor("tab_xs_g")
class TabXSGFeatureExtractor(_TabXSBase):
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


@register_feature_extractor("tabxs_d")
@register_feature_extractor("tab_xs_d")
class TabXSDFeatureExtractor(_TabXSBase):
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


@register_feature_extractor("tabxs_m")
@register_feature_extractor("tab_xs_m")
class TabXSMFeatureExtractor(_TabXSBase):
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False


__all__ = ["TAB_XS_MOTION_KEYS", "TAB_XS_TOTAL_DIM", "_compute_tabxs_motion"]
