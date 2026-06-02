from __future__ import annotations

import numpy as np
import pytest

from tracking.classification.feature_extractors.x import (
    TAB_X_MOTION_KEYS,
    _compute_tabx_motion,
)
from tracking.core.interfaces import FramePrediction
from tracking.core.registry import FEATURE_EXTRACTOR_REGISTRY


def _sample(frame: int, x: float, y: float) -> FramePrediction:
    return FramePrediction(
        frame_index=frame,
        bbox=(x, y, 10.0, 10.0),
        confidence=1.0,
    )


def test_tabx_has_geometry_texture_displacement_motion_order():
    cls = FEATURE_EXTRACTOR_REGISTRY.get("tab_x")
    assert cls is not None
    ext = cls({"texture_mode": "freeze"})
    keys = list(ext.feature_order("video"))

    assert len(keys) == 13
    assert keys[:2] == ["csa_mean", "csa_std"]
    assert keys[2:8] == [
        *[f"cnn_features_{i:02d}" for i in range(5)],
        "cnn_disease_soft_ratio",
    ]
    assert keys[8:] == TAB_X_MOTION_KEYS


def test_tabx_motion_uses_step_stats_and_absolute_accumulation():
    samples = [
        _sample(0, 0.0, 0.0),
        _sample(1, 2.0, 3.0),
        _sample(2, 1.0, 7.0),
    ]

    motion = _compute_tabx_motion(samples, displacement_scale=0.5)

    # Centers after scaling: (2.5,2.5), (3.5,4.0), (3.0,6.0)
    dx = np.array([1.0, -0.5])
    dy = np.array([1.5, 2.0])
    expected = np.array(
        [
            dy.std(),
            np.hypot(dx.sum(), dy.sum()),
            np.hypot(dx.sum(), dy.sum()) / np.hypot(dx, dy).sum(),
            3.5,
            0.2534562,
        ],
        dtype=np.float32,
    )
    assert motion == pytest.approx(expected, rel=1e-5)


def test_tabx_finalize_keeps_motion_stats_even_without_moment_mode():
    cls = FEATURE_EXTRACTOR_REGISTRY.get("tab_x_m")
    assert cls is not None
    ext = cls({"texture_mode": "freeze"})
    features = [
        {
            "displacement_y_std": 0.25,
            "net_displacement": 3.0,
            "motion_efficiency": 0.5,
            "range_y": 1.0,
            "pca_minor_ratio": 0.1,
        },
        {
            "displacement_y_std": 1.25,
            "net_displacement": 4.0,
            "motion_efficiency": 0.75,
            "range_y": 2.0,
            "pca_minor_ratio": 0.2,
        },
    ]
    out = list(ext.finalize_batch(features, fit=True))
    assert any(abs(out[0][key]) > 0.0 for key in TAB_X_MOTION_KEYS)


def test_tabx_aliases_and_ablation_dims():
    expected = {
        "tabx": 13,
        "tab_x_gd": 8,
        "tab_x_gm": 7,
        "tab_x_dm": 11,
        "tab_x_g": 2,
        "tab_x_d": 6,
        "tab_x_m": 5,
    }
    for name, n_features in expected.items():
        cls = FEATURE_EXTRACTOR_REGISTRY.get(name)
        assert cls is not None, name
        ext = cls({"texture_mode": "freeze"})
        assert len(list(ext.feature_order("video"))) == n_features
