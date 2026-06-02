#!/usr/bin/env python
"""
Confidence-threshold IoU sweep for paper Table 3.2
===================================================
LOSO cross-validation x 3 large detection models x 21 threshold levels.

Pipeline per fold:
  1. Train detector on N-1 subjects
  2. Infer on held-out subject (conf=0.001 to capture ALL boxes)
  3. For each threshold tau in [0.00, 0.05, ..., 1.00]:
       - repair_predictions_for_query_frames(raw_preds, confidence_threshold=tau)
       - Compute per-frame IoU vs GT
  4. Aggregate mean +/- std across 11 folds

Usage:
    python scripts/det_conf_threshold_loso.py
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Add project root to path
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_ROOT = (
    r"C:\Users\User\Desktop\code\Traking\dataset"
    r"\merged_extend_control_japan_plus_diseased_japan_20260420"
)
RESULTS_DIR = os.path.join(_PROJ_ROOT, "results", "det_conf_threshold_sweep")

MODELS_CONFIG: List[Dict[str, Any]] = [
    {
        "display": "YOLO11",
        "registry_name": "YOLOv11",
        "weights": "models/detection/yolo11l.pt",
    },
    {
        "display": "YOLO26",
        "registry_name": "YOLOv11",  # same Ultralytics class, different .pt
        "weights": "models/detection/yolo26l.pt",
    },
    {
        "display": "RT-DETRv2",
        "registry_name": "RTDETRv2",
        "weights": "rtdetr-l.pt",
    },
]

CONF_THRESHOLDS = [round(i * 0.05, 2) for i in range(21)]  # 0.00 .. 1.00

# Training hyper-parameters (same as existing pipeline config)
TRAIN_EPOCHS = 5
TRAIN_BATCH = 8
TRAIN_LR0 = 0.01
TRAIN_PATIENCE = 50
TRAIN_WORKERS = 8
TRAIN_IMGSZ = 640

# Inference parameters
INFER_CONF = 0.001  # Very low -> capture ALL detections
INFER_MIN_CONF = 0.0
INFER_IOU = 0.5
INFER_IMGSZ = 640

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def bbox_iou(a: Tuple, b: Tuple) -> float:
    """Compute IoU between two (x, y, w, h) bounding boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0 else 0.0


def _load_gt_frames(video_path: str) -> Dict[int, Tuple[float, float, float, float]]:
    """Load GT bounding boxes from the annotation JSON next to the video."""
    from tracking.utils.annotations import load_coco_vid

    json_path = os.path.splitext(video_path)[0] + ".json"
    if not os.path.exists(json_path):
        return {}
    ann = load_coco_vid(json_path)
    gt = {}
    for fi_raw, boxes in (ann.get("frames", {}) or {}).items():
        if boxes:
            gt[int(fi_raw)] = tuple(map(float, boxes[0]))
    return gt


def _serialize_preds(preds: list) -> list:
    """Serialize FramePrediction list to JSON-safe dicts."""
    out = []
    for p in preds:
        out.append({
            "frame_index": int(p.frame_index),
            "bbox": list(p.bbox),
            "score": float(p.score) if p.score is not None else None,
            "confidence": float(p.confidence) if getattr(p, "confidence", None) is not None else None,
            "is_fallback": bool(getattr(p, "is_fallback", False)),
            "bbox_source": str(getattr(p, "bbox_source", "")),
        })
    return out


def _deserialize_preds(data: list) -> list:
    """Deserialize JSON dicts back to FramePrediction objects."""
    from tracking.core.interfaces import FramePrediction

    preds = []
    for d in data:
        preds.append(FramePrediction(
            frame_index=int(d["frame_index"]),
            bbox=tuple(d["bbox"]),
            score=d.get("score"),
            confidence=d.get("confidence"),
            is_fallback=bool(d.get("is_fallback", False)),
            bbox_source=str(d.get("bbox_source", "")),
        ))
    return preds


def _create_model(model_cfg: Dict[str, Any]):
    """Instantiate a detection model from registry."""
    from tracking.core.registry import MODEL_REGISTRY
    from tracking.orchestrator.runner import _ensure_model_registered

    registry_name = model_cfg["registry_name"]
    _ensure_model_registered(registry_name)
    model_cls = MODEL_REGISTRY[registry_name]
    config = {
        "weights": model_cfg["weights"],
        "conf": INFER_CONF,
        "iou": INFER_IOU,
        "imgsz": INFER_IMGSZ,
        "device": "cuda",
        "min_confidence": INFER_MIN_CONF,
        "max_det": 100,
        "fallback_last_prediction": False,
        "train_enabled": True,
        "epochs": TRAIN_EPOCHS,
        "batch": TRAIN_BATCH,
        "lr0": TRAIN_LR0,
        "patience": TRAIN_PATIENCE,
        "workers": TRAIN_WORKERS,
    }
    return model_cls(config)


# ---------------------------------------------------------------------------
# Phase 1: Train + Infer per fold
# ---------------------------------------------------------------------------

def run_fold_inference(
    model_cfg: Dict[str, Any],
    subject: str,
    train_videos: List[str],
    test_videos: List[str],
    ann_by_video: Dict[str, Any],
) -> Dict[str, list]:
    """Train model on train_videos, infer on test_videos, return raw preds."""
    from tracking.data.dataset_manager import SimpleDataset

    display = model_cfg["display"]
    cache_dir = os.path.join(RESULTS_DIR, "raw_preds", display)
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{subject}.json")

    # Check cache
    if os.path.exists(cache_file):
        _log(f"  [CACHE HIT] {display} / {subject}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    _log(f"  [TRAIN] {display} / fold={subject}  train_videos={len(train_videos)}")
    model = _create_model(model_cfg)

    # Train
    train_ds = SimpleDataset(train_videos, ann_by_video)
    train_out = os.path.join(RESULTS_DIR, "training", display, subject)
    os.makedirs(train_out, exist_ok=True)
    train_result = model.train(train_ds, output_dir=train_out, seed=42)
    _log(f"  [TRAIN DONE] {display} / {subject}: {train_result.get('status', '?')}")

    # Load best checkpoint if available
    best_ckpt = train_result.get("best_ckpt")
    if best_ckpt and os.path.exists(best_ckpt):
        _log(f"  [LOAD CKPT] {best_ckpt}")
        model.load_checkpoint(best_ckpt)

    # Infer
    video_preds: Dict[str, list] = {}
    for vp in test_videos:
        _log(f"  [INFER] {display} / {subject} -> {os.path.basename(vp)}")
        raw_preds = model.predict(vp)
        video_preds[vp] = _serialize_preds(raw_preds)
        _log(f"    predictions={len(raw_preds)}")

    # Save cache
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(video_preds, f, ensure_ascii=False)
    _log(f"  [SAVED] {cache_file}")

    # Cleanup
    del model
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return video_preds


# ---------------------------------------------------------------------------
# Phase 2: Threshold sweep
# ---------------------------------------------------------------------------

def sweep_thresholds(
    all_raw: Dict[str, Dict[str, Dict[str, list]]],
    folds: List[Dict[str, Any]],
) -> Dict[str, Dict[float, Tuple[float, float]]]:
    """
    For each model x threshold, compute per-subject mean IoU,
    then report mean +/- std across subjects.

    Returns: {model_display: {threshold: (mean_iou%, std_iou%)}}
    """
    from tracking.utils.prediction_interpolation import repair_predictions_for_query_frames

    results: Dict[str, Dict[float, Tuple[float, float]]] = {}

    for model_display, subject_data in all_raw.items():
        _log(f"[SWEEP] {model_display}")
        results[model_display] = {}

        for tau in CONF_THRESHOLDS:
            per_subject_iou: List[float] = []

            for fold in folds:
                subject = fold["subject"]
                test_videos = fold["test"]
                if subject not in subject_data:
                    continue

                fold_ious: List[float] = []
                for vp in test_videos:
                    serialized = subject_data[subject].get(vp, [])
                    if not serialized:
                        continue

                    raw_preds = _deserialize_preds(serialized)

                    # Load GT
                    gt_frames = _load_gt_frames(vp)
                    if not gt_frames:
                        continue

                    gt_frame_indices = sorted(gt_frames.keys())

                    # Apply threshold + PCHIP interpolation
                    repaired = repair_predictions_for_query_frames(
                        raw_preds,
                        query_frame_indices=gt_frame_indices,
                        confidence_threshold=float(tau),
                        min_known_points=3,
                        interpolated_bbox_source="interpolated_pchip",
                        missing_bbox_source="missing",
                        interpolation_max_gap=9999,
                    )

                    # Build prediction lookup
                    pred_map = {int(p.frame_index): p.bbox for p in repaired}

                    # Compute IoU per GT frame
                    for fi in gt_frame_indices:
                        gt_bbox = gt_frames[fi]
                        pred_bbox = pred_map.get(fi)
                        if pred_bbox is None:
                            fold_ious.append(0.0)
                        else:
                            fold_ious.append(bbox_iou(pred_bbox, gt_bbox))

                if fold_ious:
                    per_subject_iou.append(float(np.mean(fold_ious)) * 100.0)

            if per_subject_iou:
                mean_val = float(np.mean(per_subject_iou))
                std_val = float(np.std(per_subject_iou))
            else:
                mean_val, std_val = 0.0, 0.0

            results[model_display][tau] = (mean_val, std_val)

        _log(f"  Done {model_display}")

    return results


# ---------------------------------------------------------------------------
# Phase 3: Output
# ---------------------------------------------------------------------------

def print_table(results: Dict[str, Dict[float, Tuple[float, float]]]) -> str:
    """Print the results table in the paper format and return as string."""
    model_order = [m["display"] for m in MODELS_CONFIG]
    lines: List[str] = []

    header = f"{'Confidence Threshold':>22s}"
    for m in model_order:
        header += f"  {m + ' ↑':>18s}"
    lines.append(header)
    lines.append("-" * len(header))

    for tau in CONF_THRESHOLDS:
        row = f"{tau:>22.2f}"
        for m in model_order:
            mean_v, std_v = results.get(m, {}).get(tau, (0.0, 0.0))
            row += f"  {mean_v:>8.2f} ± {std_v:<6.2f}"
        lines.append(row)

    table_str = "\n".join(lines)
    print("\n" + table_str + "\n")
    return table_str


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    _log(f"Dataset root: {DATASET_ROOT}")
    _log(f"Results dir : {RESULTS_DIR}")

    # Setup log file
    log_path = os.path.join(RESULTS_DIR, "experiment.log")

    from tracking.data.dataset_manager import COCOJsonDatasetManager

    dm = COCOJsonDatasetManager(DATASET_ROOT)
    folds = list(dm.loso())
    _log(f"LOSO folds: {len(folds)} subjects")
    for fold in folds:
        _log(f"  subject={fold['subject']}  train={len(fold['train'])}  test={len(fold['test'])}")

    # ---- Phase 1: Train + Infer ----
    _log("=" * 60)
    _log("Phase 1: Training + Inference")
    _log("=" * 60)

    # {model_display: {subject: {video_path: [serialized_preds]}}}
    all_raw: Dict[str, Dict[str, Dict[str, list]]] = {}

    total_jobs = len(MODELS_CONFIG) * len(folds)
    job_idx = 0

    for model_cfg in MODELS_CONFIG:
        display = model_cfg["display"]
        all_raw[display] = {}

        for fold in folds:
            job_idx += 1
            subject = fold["subject"]
            _log(f"[{job_idx}/{total_jobs}] {display} / {subject}")

            video_preds = run_fold_inference(
                model_cfg,
                subject,
                fold["train"],
                fold["test"],
                dm.ann_by_video,
            )
            all_raw[display][subject] = video_preds

    # ---- Phase 2: Threshold sweep ----
    _log("=" * 60)
    _log("Phase 2: Confidence Threshold Sweep")
    _log("=" * 60)

    results = sweep_thresholds(all_raw, folds)

    # ---- Phase 3: Output ----
    _log("=" * 60)
    _log("Phase 3: Results")
    _log("=" * 60)

    table_str = print_table(results)

    # Save results
    out_json = os.path.join(RESULTS_DIR, "results.json")
    json_results = {}
    for model_name, thresh_data in results.items():
        json_results[model_name] = {
            str(tau): {"mean": round(m, 2), "std": round(s, 2)}
            for tau, (m, s) in thresh_data.items()
        }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(json_results, f, ensure_ascii=False, indent=2)
    _log(f"JSON results saved: {out_json}")

    out_txt = os.path.join(RESULTS_DIR, "table.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(table_str)
    _log(f"Table saved: {out_txt}")

    _log("DONE")


if __name__ == "__main__":
    main()
