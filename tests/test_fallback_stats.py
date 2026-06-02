from __future__ import annotations

from tracking.utils.fallback_stats import compute_roi_fallback_stats_from_trace


def test_compute_roi_fallback_stats_prefers_explicit_is_fallback():
    trace = {
        "0": {"bbox_source": "detector", "is_fallback": False, "bbox": [0, 0, 10, 10]},
        "1": {"bbox_source": "detector", "is_fallback": True, "bbox": [0, 0, 10, 10]},
        "2": {"bbox_source": "missing", "is_fallback": False, "bbox": [0, 0, 10, 10]},
        "meta": {"bbox_source": "detector", "is_fallback": False},
    }

    stats = compute_roi_fallback_stats_from_trace(trace)

    assert stats is not None
    assert stats["roi_total_frames"] == 3.0
    assert stats["roi_fallback_frames"] == 2.0
    assert stats["roi_fallback_rate"] == 2.0 / 3.0


def test_compute_roi_fallback_stats_can_use_eval_frame_filter():
    trace = {
        "0": {"bbox_source": "missing_roi_interpolated", "is_fallback": True, "bbox": [0, 0, 10, 10]},
        "1": {"bbox_source": "detector", "is_fallback": False, "bbox": [0, 0, 10, 10]},
        "2": {"bbox_source": "missing_roi_interpolated", "is_fallback": True, "bbox": [0, 0, 10, 10]},
    }

    stats = compute_roi_fallback_stats_from_trace(trace, frame_indices=[1, 3])

    assert stats is not None
    assert stats["roi_total_frames"] == 2.0
    assert stats["roi_fallback_frames"] == 1.0
    assert stats["roi_fallback_rate"] == 0.5


def test_compute_roi_fallback_stats_counts_invalid_roi_bbox():
    trace = {
        "0": {"bbox_source": "detector", "is_fallback": False, "bbox": [0, 0, 10, 10], "roi_bbox": [0, 0, 0, 0]},
        "1": {"bbox_source": "detector", "is_fallback": False, "bbox": [0, 0, 10, 10], "roi_bbox": [0, 0, 8, 8]},
    }

    stats = compute_roi_fallback_stats_from_trace(trace)

    assert stats is not None
    assert stats["roi_total_frames"] == 2.0
    assert stats["roi_fallback_frames"] == 1.0
    assert stats["roi_fallback_rate"] == 0.5
