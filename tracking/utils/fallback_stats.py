from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional, Set


DIRECT_BBOX_SOURCES = {"detector", "tracker"}


def _normalize_frame_filter(frame_indices: Optional[Iterable[Any]]) -> Optional[Set[int]]:
    if frame_indices is None:
        return None
    out: Set[int] = set()
    for raw in frame_indices:
        try:
            out.add(int(raw))
        except Exception:
            continue
    return out


def _bbox_is_invalid(raw_bbox: Any) -> bool:
    try:
        x, y, w, h = [float(v) for v in raw_bbox]
    except Exception:
        return True
    return not all(math.isfinite(v) for v in (x, y, w, h)) or w < 2.0 or h < 2.0


def _row_is_roi_fallback(row: Any) -> bool:
    if not isinstance(row, Mapping):
        return True
    src = str(row.get("bbox_source", "")).strip().lower()
    is_fallback = bool(row.get("is_fallback", False))
    roi_bbox = row.get("roi_bbox", row.get("bbox"))
    return is_fallback or src not in DIRECT_BBOX_SOURCES or _bbox_is_invalid(roi_bbox)


def compute_roi_fallback_stats_from_trace(
    trace: Mapping[str, Any],
    frame_indices: Optional[Iterable[Any]] = None,
) -> Optional[Dict[str, float]]:
    """Compute fallback stats from a loaded ``roi_trace.json`` payload."""
    if not isinstance(trace, Mapping) or not trace:
        return None

    frame_filter = _normalize_frame_filter(frame_indices)
    total = 0
    fallback = 0

    if frame_filter is not None:
        for frame_idx in sorted(frame_filter):
            total += 1
            row = trace.get(str(frame_idx))
            if _row_is_roi_fallback(row):
                fallback += 1
    else:
        for key, row in trace.items():
            try:
                int(key)
            except Exception:
                continue
            total += 1
            if _row_is_roi_fallback(row):
                fallback += 1

    if total <= 0:
        return None

    return {
        "roi_total_frames": float(total),
        "roi_fallback_frames": float(fallback),
        "roi_fallback_rate": float(fallback) / float(total),
    }


__all__ = [
    "DIRECT_BBOX_SOURCES",
    "compute_roi_fallback_stats_from_trace",
]
