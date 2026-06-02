"""
TabV8 Feature Extractors - Unit Tests

測試範圍：
1. 維度正確性
2. 幾何特徵篩選邏輯：前 30% 高置信幀的簡單平均
3. 邊界情況（confidence None, usable 過少, 全相同等）
4. 與 V7 的對比
5. 變群組維度驗證
"""

from __future__ import annotations

import numpy as np
import pytest

from tracking.classification.feature_extractors.v6 import DepthScaleEstimate, normalise_video_path_key
from tracking.classification.feature_extractors.v8 import (
    TAB_V8_GEOMETRY_KEYS,
    TAB_V8_MOTION_KEYS,
    TAB_V8_TEXTURE_KEYS,
    _compute_geometry_tab_v8,
)
from tracking.core.interfaces import FramePrediction, MaskStats, SegmentationData
from tracking.core.registry import FEATURE_EXTRACTOR_REGISTRY


def _build_extractor(params=None, name: str = "tab_v8"):
    cls = FEATURE_EXTRACTOR_REGISTRY.get(name)
    assert cls is not None
    return cls(params or {})


# ============================================================================
# Test 1: 維度正確性
# ============================================================================


def test_tab_v8_has_18_dims_in_geometry_texture_motion_order():
    """驗證 TabV8 的總維度 = 2D + 8D + 8D = 18D"""
    ext = _build_extractor({"texture_mode": "freeze", "texture_pooling": "mean"}, name="tab_v8")
    video_keys = list(ext.feature_order("video"))
    assert len(video_keys) == 18
    assert video_keys[:2] == TAB_V8_GEOMETRY_KEYS
    assert video_keys[2:10] == TAB_V8_TEXTURE_KEYS
    assert video_keys[10:] == TAB_V8_MOTION_KEYS


def test_tab_v8_geometry_has_only_csa():
    """驗證 V8 只有 CSA (2D)，無 eq_diam / aspect_ratio / circularity"""
    assert len(TAB_V8_GEOMETRY_KEYS) == 2
    assert set(TAB_V8_GEOMETRY_KEYS) == {
        "csa_mean",
        "csa_std",
    }
    assert "aspect_ratio_mean" not in TAB_V8_GEOMETRY_KEYS
    assert "aspect_ratio_std" not in TAB_V8_GEOMETRY_KEYS
    assert "circularity_mean" not in TAB_V8_GEOMETRY_KEYS
    assert "circularity_std" not in TAB_V8_GEOMETRY_KEYS


def test_tab_v8_motion_keys_are_8d():
    """Motion 8D = 4D mean + 4D std（V8 新設計）"""
    assert len(TAB_V8_MOTION_KEYS) == 8
    expected = [
        "moment_motion_mean_00", "moment_motion_mean_01",
        "moment_motion_mean_02", "moment_motion_mean_03",
        "moment_motion_std_00", "moment_motion_std_01",
        "moment_motion_std_02", "moment_motion_std_03",
    ]
    assert TAB_V8_MOTION_KEYS == expected


def test_tab_v8_texture_keys_are_8d():
    """Texture 仍為 8D（與 V7 一致）"""
    assert len(TAB_V8_TEXTURE_KEYS) == 8
    assert TAB_V8_TEXTURE_KEYS == [f"cnn_features_{i:02d}" for i in range(8)]


# ============================================================================
# Test 2: 信心度加權邏輯
# ============================================================================


def test_compute_geometry_tab_v8_filters_and_simple_averages():
    """
    核心測試：驗證 _compute_geometry_tab_v8 篩選前 30% 高置信幀，然後做簡單平均。

    Case:
    - 5 個樣本 with confidence = [0.9, 0.7, 0.5, 0.3, 0.1]
    - CSA 分別為 [100, 80, 60, 40, 20]
    - 信心度前 30% = ceil(5 * 0.30) = 2 個樣本
    - 應該選中 confidence >= 0.7 的樣本（0.9, 0.7）
    - 對這 2 個樣本做簡單平均（不加權）
    - CSA mean = (100 + 80) / 2 = 90.0
    """
    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=1,
            bbox=(10, 20, 30, 40),
            confidence=0.7,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=80.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=11.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=2,
            bbox=(10, 20, 30, 40),
            confidence=0.5,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=60.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=10.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=3,
            bbox=(10, 20, 30, 40),
            confidence=0.3,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=40.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=9.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=4,
            bbox=(10, 20, 30, 40),
            confidence=0.1,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=20.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=8.0,
                ),
            ),
        ),
    ]

    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)

    # 期望：篩選到前 30% 的 2 個樣本（confidence >= 0.7），然後做簡單平均
    expected_csa_mean = (100.0 + 80.0) / 2.0

    assert feat["csa_mean"] == pytest.approx(expected_csa_mean, abs=0.01)


def test_compute_geometry_tab_v8_with_all_confidence_none():
    """
    邊界情況：所有 confidence 都是 None。
    預期：視為全 1.0，等同全影片計算（即所有樣本都被篩選）
    """
    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=None,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=1,
            bbox=(10, 20, 30, 40),
            confidence=None,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=80.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=11.0,
                ),
            ),
        ),
    ]

    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)

    # 期望：2 個樣本，30% = ceil(0.6) = 1
    # 都是 None（視為 1.0），置信度相同
    # 按降序取前 1 個：第一個樣本 area=100.0
    expected_csa_mean = 100.0
    assert feat["csa_mean"] == pytest.approx(expected_csa_mean, abs=0.01)


def test_compute_geometry_tab_v8_with_mixed_confidence_none():
    """邊界情況：部分 confidence 為 None，篩選出高置信幀後做簡單平均"""
    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=1,
            bbox=(10, 20, 30, 40),
            confidence=None,  # 視為 1.0
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=80.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=11.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=2,
            bbox=(10, 20, 30, 40),
            confidence=0.5,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=60.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=10.0,
                ),
            ),
        ),
    ]

    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)

    # 期望：30% of 3 = ceil(0.9) = 1
    # confidence = [0.9, 1.0 (None), 0.5]，排序降序 = [1.0, 0.9, 0.5]
    # top_k = 1，閾值 = 1.0
    # 只有 frame_index=1 (None → 1.0) 滿足 >= 1.0
    # CSA mean = 80.0
    expected_csa_mean = 80.0
    assert feat["csa_mean"] == pytest.approx(expected_csa_mean, abs=0.01)


def test_compute_geometry_tab_v8_various_sample_counts():
    """驗證不同樣本數的篩選 + 簡單平均計算"""
    # Case 1: 1 樣本，30% = 1，全部符合
    samples_1 = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
    ]
    feat_1 = _compute_geometry_tab_v8(samples_1, confidence_percentile=0.30)
    assert feat_1["csa_mean"] == 100.0

    # Case 2: 2 樣本，30% = ceil(0.6) = 1
    # confidence = [0.9, 0.5]，取最高的 1 個，即 0.9
    samples_2 = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=1,
            bbox=(10, 20, 30, 40),
            confidence=0.5,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=50.0,
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=10.0,
                ),
            ),
        ),
    ]
    feat_2 = _compute_geometry_tab_v8(samples_2, confidence_percentile=0.30)
    assert feat_2["csa_mean"] == 100.0  # 只取信心度最高的樣本


# ============================================================================
# Test 3: 無樣本和邊界情況
# ============================================================================


def test_compute_geometry_tab_v8_empty_samples():
    """沒有樣本時返回零向量"""
    feat = _compute_geometry_tab_v8([], confidence_percentile=0.30)
    assert feat == {
        "csa_mean": 0.0,
        "csa_std": 0.0,
    }


def test_compute_geometry_tab_v8_no_segmentation():
    """沒有 segmentation 時返回零向量"""
    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=0.9,
            segmentation=None,
        ),
    ]
    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)
    assert feat == {
        "csa_mean": 0.0,
        "csa_std": 0.0,
    }


def test_compute_geometry_tab_v8_zero_area():
    """面積為 0 的樣本被過濾"""
    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(10, 20, 30, 40),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=0.0,  # 無效面積
                    bbox=(10, 20, 30, 40),
                    centroid=(25, 40),
                    perimeter_px=50,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
    ]
    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)
    assert feat == {
        "csa_mean": 0.0,
        "csa_std": 0.0,
    }


# ============================================================================
# Test 4: 提取影片特徵和變群組
# ============================================================================


def test_tab_v8_extract_video_uses_only_csa_simple_average(monkeypatch):
    """驗證 extract_video 使用 V8 的簡單平均幾何特徵（無置信聚合）"""
    ext = _build_extractor(
        {
            "texture_mode": "freeze",
            "texture_pooling": "mean",
            "depth_scale_lookup": {
                normalise_video_path_key("C:\\demo\\dataset\\extendclen\\c1\\demo.wmv"): {
                    "px_per_cm": 4.0,
                    "zero_depth_y_px": 0.0,
                    "rule": "precomputed_test",
                }
            },
            "depth_scale_lookup_strict": True,
        },
        name="tab_v8",
    )

    samples = [
        FramePrediction(
            frame_index=0,
            bbox=(10.0, 20.0, 30.0, 40.0),
            confidence=0.9,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=100.0,
                    bbox=(10.0, 20.0, 30.0, 40.0),
                    centroid=(25.0, 40.0),
                    perimeter_px=50.0,
                    equivalent_diameter_px=12.0,
                ),
            ),
        ),
        FramePrediction(
            frame_index=1,
            bbox=(10.0, 20.0, 30.0, 40.0),
            confidence=0.3,
            segmentation=SegmentationData(
                mask_path="mask.png",
                stats=MaskStats(
                    area_px=20.0,
                    bbox=(10.0, 20.0, 30.0, 40.0),
                    centroid=(25.0, 40.0),
                    perimeter_px=50.0,
                    equivalent_diameter_px=8.0,
                ),
            ),
        ),
    ]

    feat = ext.extract_video(samples, video_path="C:\\demo\\dataset\\extendclen\\c1\\demo.wmv")

    # 驗證輸出包含 V8 的 2D geometry
    assert "csa_mean" in feat
    assert "csa_std" in feat
    assert "aspect_ratio_mean" not in feat  # V7 才有
    assert "aspect_ratio_std" not in feat
    assert "circularity_mean" not in feat
    assert "circularity_std" not in feat

    # 驗證篩選 + 簡單平均：
    # 2 個樣本，前 30% = ceil(2 * 0.30) = 1，只取信心最高的 1 個 (confidence=0.9, area_px=100)
    # 經過 depth_scale 轉換：px_per_cm=4.0 → area_cm² = 100 / (4.0²) = 6.25
    expected_csa = 100.0 / (4.0 ** 2)  # = 6.25
    assert feat["csa_mean"] == pytest.approx(expected_csa, abs=0.01)


def test_tab_v8_variant_dimensions():
    """驗證所有 V8 變群組的維度"""
    expected = {
        "tab_v8": 18,      # 2 + 8 + 8
        "tab_v8_GD": 10,   # 2 + 8
        "tab_v8_GM": 10,   # 2 + 8
        "tab_v8_DM": 16,   # 8 + 8
        "tab_v8_G": 2,     # 2
        "tab_v8_D": 8,     # 8
        "tab_v8_M": 8,     # 8
    }
    for name, dim in expected.items():
        ext = _build_extractor({"texture_mode": "freeze", "texture_pooling": "mean"}, name=name)
        assert len(list(ext.feature_order("video"))) == dim, f"Expected {dim}D for {name}, got {len(list(ext.feature_order('video')))}"


# ============================================================================
# Test 5：與其他參數的互動
# ============================================================================


def test_tab_v8_custom_confidence_percentile():
    """驗證自定義信心度百分比參數（已廢棄但保留向後相容）"""
    ext = _build_extractor(
        {
            "texture_mode": "freeze",
            "texture_pooling": "mean",
            "confidence_percentile": 0.50,  # 參數仍保留，但不再使用
        },
        name="tab_v8",
    )
    assert ext._confidence_percentile == 0.50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
