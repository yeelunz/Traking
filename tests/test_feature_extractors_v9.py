from __future__ import annotations

import numpy as np
import pytest

from tracking.classification.feature_extractors.v6 import normalise_video_path_key
from tracking.classification.feature_extractors.v9 import (
    TAB_V9_GEOMETRY_KEYS,
    TAB_V9_MOTION_KEYS,
    TAB_V9_TEXTURE_KEYS,
    _compute_geometry_tab_v9,
)
from tracking.core.interfaces import FramePrediction, MaskStats, SegmentationData
from tracking.core.registry import FEATURE_EXTRACTOR_REGISTRY


def _build_extractor(params=None, name: str = "tab_v9"):
    cls = FEATURE_EXTRACTOR_REGISTRY.get(name)
    assert cls is not None
    return cls(params or {})


def test_tab_v9_has_22_dims_in_geometry_texture_motion_order():
    ext = _build_extractor({"texture_mode": "freeze", "texture_pooling": "mean"})
    video_keys = list(ext.feature_order("video"))
    assert len(video_keys) == 22
    assert video_keys[:6] == TAB_V9_GEOMETRY_KEYS
    assert video_keys[6:14] == TAB_V9_TEXTURE_KEYS
    assert video_keys[14:] == TAB_V9_MOTION_KEYS


def test_tab_v9_geometry_keys_match_requested_metrics():
    assert TAB_V9_GEOMETRY_KEYS == [
        "csa_mean",
        "csa_std",
        "circularity_mean",
        "circularity_std",
        "aspect_ratio_mean",
        "aspect_ratio_std",
    ]
    assert "eq_diam_mean" not in TAB_V9_GEOMETRY_KEYS
    assert "eq_diam_std" not in TAB_V9_GEOMETRY_KEYS


def test_tab_v9_motion_and_texture_are_still_8d():
    assert len(TAB_V9_TEXTURE_KEYS) == 8
    assert len(TAB_V9_MOTION_KEYS) == 8


def test_compute_geometry_tab_v9_filters_by_confidence_and_uses_requested_fields():
    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(0.0, 0.0, 8.0, 4.0),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask_0.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(0.0, 0.0, 8.0, 4.0),
                    centroid=(4.0, 2.0),
                    perimeter_px=40.0,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=1,
            bbox=(0.0, 0.0, 6.0, 3.0),
            confidence=0.8,
            segmentation=SegmentationData(
                mask_path="mask_1.png",
                stats=MaskStats(
                    area_px=80.0,
                    bbox=(0.0, 0.0, 6.0, 3.0),
                    centroid=(3.0, 1.5),
                    perimeter_px=32.0,
                    equivalent_diameter_px=10.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=2,
            bbox=(0.0, 0.0, 10.0, 5.0),
            confidence=0.2,
            segmentation=SegmentationData(
                mask_path="mask_2.png",
                stats=MaskStats(
                    area_px=40.0,
                    bbox=(0.0, 0.0, 10.0, 5.0),
                    centroid=(5.0, 2.5),
                    perimeter_px=28.0,
                    equivalent_diameter_px=7.0,
                ),
            ),
        ),
    ]

    feat = _compute_geometry_tab_v9(samples, confidence_percentile=0.50)

    expected_csa_mean = (100.0 + 80.0) / 2.0
    expected_circularities = [
        (4.0 * np.pi * 100.0) / (40.0 ** 2),
        (4.0 * np.pi * 80.0) / (32.0 ** 2),
    ]
    expected_aspect_mean = ((8.0 / 4.0) + (6.0 / 3.0)) / 2.0

    assert feat["csa_mean"] == pytest.approx(expected_csa_mean)
    assert feat["circularity_mean"] == pytest.approx(float(np.mean(expected_circularities)))
    assert feat["aspect_ratio_mean"] == pytest.approx(expected_aspect_mean)


def test_tab_v9_extract_video_scales_csa_but_keeps_shape_invariants(monkeypatch):
    video_path = r"C:\demo\dataset\extendclen\c1\demo.wmv"
    ext = _build_extractor(
        {
            "texture_mode": "freeze",
            "texture_pooling": "mean",
            "depth_scale_lookup": {
                normalise_video_path_key(video_path): {
                    "px_per_cm": 4.0,
                    "zero_depth_y_px": 0.0,
                    "rule": "precomputed_test",
                }
            },
            "depth_scale_lookup_strict": True,
        }
    )

    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(0.0, 0.0, 8.0, 4.0),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(0.0, 0.0, 8.0, 4.0),
                    centroid=(4.0, 2.0),
                    perimeter_px=40.0,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
    ]

    monkeypatch.setattr(
        ext,
        "_extract_moment_motion_vector_v9",
        lambda _samples, **_kwargs: {"motion": np.zeros((len(ext._motion_keys),), dtype=np.float32)},
    )
    monkeypatch.setattr(
        ext,
        "_extract_texture_vector",
        lambda _samples, _video_path: {"tex": np.zeros((len(ext._texture_keys),), dtype=np.float32)},
    )

    feat = ext.extract_video(samples, video_path=video_path)
    assert feat["csa_mean"] == pytest.approx(100.0 / (4.0 ** 2))
    assert feat["circularity_mean"] == pytest.approx((4.0 * np.pi * 100.0) / (40.0 ** 2))
    assert feat["aspect_ratio_mean"] == pytest.approx(2.0)


def test_tab_v9_variant_dimensions():
    expected = {
        "tab_v9": 22,
        "tab_v9_GD": 14,
        "tab_v9_GM": 14,
        "tab_v9_DM": 16,
        "tab_v9_G": 6,
        "tab_v9_D": 8,
        "tab_v9_M": 8,
    }
    for name, dim in expected.items():
        ext = _build_extractor({"texture_mode": "freeze", "texture_pooling": "mean"}, name=name)
        assert len(list(ext.feature_order("video"))) == dim
