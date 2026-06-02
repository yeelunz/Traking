#!/usr/bin/env python
"""
快速驗證指令碼：確認 TabV8 幾何特徵計算邏輯
- 幾何特徵：篩選前 30% 高置信幀 → 簡單平均
- 深度特徵：篩選前 30% 高置信幀 → 置信加權平均
"""
import sys
sys.path.insert(0, r'c:\Users\User\Desktop\code\Traking')

from tracking.classification.feature_extractors.v8 import _compute_geometry_tab_v8
from tracking.core.interfaces import FramePrediction, SegmentationData, MaskStats

def test_basic_filtering():
    """測試：5 個樣本，取前 30% = 2 個"""
    print("\n=== Test: 5 samples, top 30% = 2 ===")
    
    samples = [
        FramePrediction(
            frame_index=0, bbox=(0, 0, 10, 10), confidence=0.9,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=100.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=12.0)
            )
        ),
        FramePrediction(
            frame_index=1, bbox=(0, 0, 10, 10), confidence=0.7,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=80.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=11.0)
            )
        ),
        FramePrediction(
            frame_index=2, bbox=(0, 0, 10, 10), confidence=0.5,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=60.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=10.0)
            )
        ),
        FramePrediction(
            frame_index=3, bbox=(0, 0, 10, 10), confidence=0.3,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=40.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=9.0)
            )
        ),
        FramePrediction(
            frame_index=4, bbox=(0, 0, 10, 10), confidence=0.1,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=20.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=8.0)
            )
        ),
    ]
    
    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)
    
    # 預期：前 30% = 2 個樣本（0.9, 0.7）
    # Simple average: (100 + 80) / 2 = 90
    expected_csa = 90.0
    actual_csa = feat["csa_mean"]
    
    print(f"CSA Mean: {actual_csa:.1f} (expected {expected_csa:.1f})")
    assert abs(actual_csa - expected_csa) < 0.01, f"Failed: {actual_csa} != {expected_csa}"
    print("✓ PASS")


def test_three_samples_top_30():
    """測試：3 個樣本，取前 30% = ceil(0.9) = 1 個"""
    print("\n=== Test: 3 samples, top 30% = 1 ===")
    
    samples = [
        FramePrediction(
            frame_index=0, bbox=(0, 0, 10, 10), confidence=0.9,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=100.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=12.0)
            )
        ),
        FramePrediction(
            frame_index=1, bbox=(0, 0, 10, 10), confidence=None,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=80.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=11.0)
            )
        ),
        FramePrediction(
            frame_index=2, bbox=(0, 0, 10, 10), confidence=0.5,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=60.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=10.0)
            )
        ),
    ]
    
    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)
    
    # 預期：前 30% = 1 個樣本
    # None → 1.0（最高），所以只選 frame_index=1
    # Simple average: 80.0
    expected_csa = 80.0
    actual_csa = feat["csa_mean"]
    
    print(f"CSA Mean: {actual_csa:.1f} (expected {expected_csa:.1f})")
    assert abs(actual_csa - expected_csa) < 0.01, f"Failed: {actual_csa} != {expected_csa}"
    print("✓ PASS")


def test_single_sample():
    """測試：1 個樣本，自動被選中"""
    print("\n=== Test: 1 sample, auto selected ===")
    
    samples = [
        FramePrediction(
            frame_index=0, bbox=(0, 0, 10, 10), confidence=0.5,
            segmentation=SegmentationData(
                mask_path="m.png",
                stats=MaskStats(area_px=100.0, bbox=(0,0,10,10), centroid=(5,5),
                               perimeter_px=40, equivalent_diameter_px=12.0)
            )
        ),
    ]
    
    feat = _compute_geometry_tab_v8(samples, confidence_percentile=0.30)
    
    # 預期：1 個樣本→自動選 1 個（top 30% 至少選 1）
    # Simple average: 100.0
    expected_csa = 100.0
    actual_csa = feat["csa_mean"]
    
    print(f"CSA Mean: {actual_csa:.1f} (expected {expected_csa:.1f})")
    assert abs(actual_csa - expected_csa) < 0.01, f"Failed: {actual_csa} != {expected_csa}"
    print("✓ PASS")


if __name__ == "__main__":
    print("Verifying TabV8 Geometry Feature Fix")
    print("=" * 50)
    
    try:
        test_basic_filtering()
        test_three_samples_top_30()
        test_single_sample()
        
        print("\n" + "=" * 50)
        print("✓ All verification tests PASSED!")
        print("\nSummary:")
        print("- Geometry features: Filter to top 30% confidence frames → simple average")
        print("- Depth features: Filter to top 30% confidence frames → confidence-weighted average")
        print("- Total 20D: 8D motion + 4D geometry + 8D texture")
        
    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
