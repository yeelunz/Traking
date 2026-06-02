from __future__ import annotations

import numpy as np

from tracking.classification.feature_extractors.v5_tsc import _extract_ts_channels_v5
from tracking.classification.engine import _infer_texture_embedding_dim
from tracking.core.interfaces import FramePrediction
from tracking.core.registry import FEATURE_EXTRACTOR_REGISTRY


def _build_extractor(params=None, name: str = "tsc_v5"):
    cls = FEATURE_EXTRACTOR_REGISTRY.get(name)
    assert cls is not None
    return cls(params or {})


def test_tsc_v5_registers_new_32_and_512_step_variants():
    assert FEATURE_EXTRACTOR_REGISTRY.get("tsc_v5_32") is not None
    assert FEATURE_EXTRACTOR_REGISTRY.get("tsc_v5_512") is not None
    assert FEATURE_EXTRACTOR_REGISTRY.get("tsc_v5_gd_32") is not None
    assert FEATURE_EXTRACTOR_REGISTRY.get("tsc_v5_m_512") is not None


def test_tsc_v5_step_variants_use_expected_channel_counts_and_flat_dims():
    cases = {
        "tsc_v5_32": (8, 32),
        "tsc_v5_gd_32": (4, 32),
        "tsc_v5_gm_512": (5, 512),
        "tsc_v5_dm_512": (7, 512),
        "tsc_v5_g_32": (1, 32),
        "tsc_v5_d_512": (3, 512),
        "tsc_v5_m_32": (4, 32),
    }
    for name, (n_channels, n_steps) in cases.items():
        ext = _build_extractor({"texture_mode": "freeze"}, name=name)
        assert ext._n_channels == n_channels
        assert ext._n_steps == n_steps
        assert len(list(ext.feature_order("video"))) == n_channels * n_steps


def test_tsc_latest_still_points_to_default_256_step_v5():
    ext = _build_extractor({"texture_mode": "freeze"}, name="tsc_latest")
    assert ext._n_channels == 8
    assert ext._n_steps == 256
    assert _infer_texture_embedding_dim("tsc_latest", {}, {}) == 3


def test_tsc_v5_motion_includes_cumulative_displacement_channels():
    samples = [
        FramePrediction(frame_index=0, bbox=(0.0, 0.0, 10.0, 10.0)),
        FramePrediction(frame_index=1, bbox=(2.0, 3.0, 10.0, 10.0)),
        FramePrediction(frame_index=2, bbox=(5.0, 1.0, 10.0, 10.0)),
    ]

    ts = _extract_ts_channels_v5(
        samples,
        n_steps=3,
        interp_method="linear",
        include_geometry=True,
        include_motion=True,
        include_texture=False,
    )

    assert ts.shape == (5, 3)
    np.testing.assert_allclose(ts[1], [0.0, 2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(ts[2], [0.0, 3.0, -2.0], atol=1e-6)
    np.testing.assert_allclose(ts[3], [0.0, 2.0, 5.0], atol=1e-6)
    np.testing.assert_allclose(ts[4], [0.0, 3.0, 1.0], atol=1e-6)
