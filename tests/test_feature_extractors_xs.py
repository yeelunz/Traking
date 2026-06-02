from __future__ import annotations

import numpy as np
import pytest

from tracking.classification.engine import (
    _feature_extraction_cache_identity,
    _infer_tsc_texture_layout,
    _infer_texture_embedding_dim,
)
from tracking.classification.feature_extractors.xs import _compute_tabxs_motion
from tracking.classification.feature_extractors.xs_tsc import _extract_ts_channels_xs
from tracking.core.interfaces import FramePrediction
from tracking.core.registry import FEATURE_EXTRACTOR_REGISTRY


def _sample(frame: int, x: float, y: float) -> FramePrediction:
    return FramePrediction(frame_index=frame, bbox=(x, y, 10.0, 10.0), confidence=1.0)


def test_tabxs_motion_is_net_displacement_over_path_length():
    samples = [_sample(0, 0.0, 0.0), _sample(1, 3.0, 0.0), _sample(2, 3.0, 4.0)]
    motion = _compute_tabxs_motion(samples, displacement_scale=0.5)
    assert motion == pytest.approx([2.5 / 3.5])


def test_tabxs_variants_register_with_expected_raw_dims():
    expected = {
        "tab_xs": 9,
        "tab_xs_gd": 8,
        "tab_xs_gm": 3,
        "tab_xs_dm": 7,
        "tab_xs_g": 2,
        "tab_xs_d": 6,
        "tab_xs_m": 1,
    }
    for name, n_features in expected.items():
        cls = FEATURE_EXTRACTOR_REGISTRY.get(name)
        assert cls is not None, name
        assert len(cls({"texture_mode": "freeze"}).feature_order("video")) == n_features


def test_tscxs_motion_channels_are_progress_and_instant_efficiency():
    samples = [_sample(i, float(i), 0.0) for i in range(10)]
    ts = _extract_ts_channels_xs(
        samples,
        n_steps=10,
        interp_method="linear",
        include_geometry=False,
        include_texture=False,
    )
    np.testing.assert_allclose(ts[0], np.linspace(0.0, 1.0, 10), atol=1e-6)
    np.testing.assert_allclose(ts[1], [0.0, *([1.0] * 9)], atol=1e-6)


def test_tscxs_variants_register_and_engine_finds_soft_channel():
    expected = {
        "tsc_xs": 4,
        "tsc_xs_gd": 2,
        "tsc_xs_gm": 3,
        "tsc_xs_dm": 3,
        "tsc_xs_g": 1,
        "tsc_xs_d": 1,
        "tsc_xs_m": 2,
    }
    for name, n_vars in expected.items():
        cls = FEATURE_EXTRACTOR_REGISTRY.get(name)
        assert cls is not None, name
        ext = cls({"texture_mode": "freeze", "n_steps": 32})
        assert ext._n_channels == n_vars
        assert len(ext.feature_order("video")) == n_vars * 32

    cfg = {"feature_extractor": {"name": "tsc_xs", "params": {"n_steps": 256}}}
    assert _infer_tsc_texture_layout(cfg, 4 * 256)[:3] == (4, 256, 3)
    assert _infer_texture_embedding_dim("tsc_xs", {}, {}) == 5


def test_tabxs_ablation_variants_share_raw_feature_cache_family():
    full = _feature_extraction_cache_identity({"name": "tab_xs", "params": {"texture_mode": "freeze"}})
    gd = _feature_extraction_cache_identity({"name": "tab_xs_gd", "params": {"texture_mode": "freeze"}})
    assert full == gd
