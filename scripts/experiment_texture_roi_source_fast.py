from __future__ import annotations

import csv
import gc
import json
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_soft_ratio_frame_selection_fast import (  # noqa: E402
    DATASET_ROOT,
    EMBED_BATCH_SIZE,
    MODEL_NAME,
    RESULTS_ROOT,
    _binary_auc,
    _embed_arrays,
    _fit_fast_head,
    _load_json,
    _load_labels,
    _metrics_at_threshold,
    _pct,
)
from tracking.classification.feature_extractors.v3pro import (  # noqa: E402
    _apply_preprocs_frame_like_segmentation,
    _build_runtime_preprocs_from_cfg,
    _crop_roi_with_padding,
)


OUT_ROOT = ROOT / "analysis" / "texture_roi_source_fast_20260523"


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _load_runtime_preprocs() -> Tuple[list, list]:
    cfg = {
        "scheme": "A",
        "preproc_steps": [{"name": "CLAHE", "params": {}}],
    }
    return _build_runtime_preprocs_from_cfg(cfg)


def _mask_bbox(mask_path: Path) -> Tuple[float, float, float, float] | None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    return x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)


def _array_from_roi(frame: np.ndarray, bbox: Sequence[float], pad: float, roi_pre: Sequence[Any]) -> np.ndarray | None:
    roi = _crop_roi_with_padding(frame, bbox, pad)
    if roi is None:
        return None
    if roi_pre:
        roi = _apply_preprocs_frame_like_segmentation(roi, roi_pre)
    resized = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


def _test_arrays_by_source(
    fold_dir: Path,
    subject: str,
    video_path: str,
) -> Tuple[Dict[str, List[np.ndarray]], np.ndarray]:
    det_path = fold_dir / "test" / "detection" / "predictions_by_video" / subject / f"{MODEL_NAME}.json"
    trace_path = fold_dir / "test" / "segmentation" / "predictions" / "nnunet" / MODEL_NAME / subject / "roi_trace.json"
    mask_dir = fold_dir / "test" / "segmentation" / "predictions" / "nnunet" / MODEL_NAME / subject
    detections = _load_json(det_path)
    trace = _load_json(trace_path) if trace_path.exists() else {}
    trace_by_frame = {int(k): v for k, v in trace.items()} if isinstance(trace, dict) else {}
    global_pre, roi_pre = _load_runtime_preprocs()

    det_sorted = sorted(detections, key=lambda r: int(r.get("frame_index", 0)))
    wanted = {int(item.get("frame_index", i)): item for i, item in enumerate(det_sorted)}
    max_frame = max(wanted.keys()) if wanted else -1

    arrays_by_source: Dict[str, List[np.ndarray]] = {
        "seg_roi": [],
        "det_bbox_pad15": [],
        "mask_bbox_pad15": [],
        "mask_bbox_pad0": [],
    }
    weights: List[float] = []

    cap = cv2.VideoCapture(video_path)
    try:
        frame_index = 0
        while frame_index <= max_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            item = wanted.get(frame_index)
            if item is None:
                frame_index += 1
                continue

            if global_pre:
                frame = _apply_preprocs_frame_like_segmentation(frame, global_pre)

            det_bbox = item.get("bbox", [0, 0, 0, 0])
            trace_item = trace_by_frame.get(frame_index, {})
            roi_bbox = trace_item.get("roi_bbox") if isinstance(trace_item, dict) else None
            seg_roi_bbox = roi_bbox if isinstance(roi_bbox, list) and len(roi_bbox) == 4 else det_bbox
            mask_box = _mask_bbox(mask_dir / f"frame_{frame_index:06d}.png")
            confidence = float(item.get("confidence", item.get("score", 1.0)) or 1.0)

            candidates = {
                "seg_roi": (seg_roi_bbox, 0.0),
                "det_bbox_pad15": (det_bbox, 0.15),
                "mask_bbox_pad15": (mask_box, 0.15),
                "mask_bbox_pad0": (mask_box, 0.0),
            }
            frame_arrays: Dict[str, np.ndarray] = {}
            for source, (bbox, pad) in candidates.items():
                if bbox is None:
                    continue
                arr = _array_from_roi(frame, bbox, float(pad), roi_pre)
                if arr is not None:
                    frame_arrays[source] = arr
            if "seg_roi" in frame_arrays:
                weights.append(confidence)
                for source in arrays_by_source:
                    if source in frame_arrays:
                        arrays_by_source[source].append(frame_arrays[source])
                    else:
                        arrays_by_source[source].append(frame_arrays["seg_roi"])
            frame_index += 1
    finally:
        cap.release()
    return arrays_by_source, np.asarray(weights, dtype=np.float64)


def _aggregate(probs: np.ndarray, weights: np.ndarray) -> float:
    if probs.size == 0:
        return 0.0
    if weights.shape[0] == probs.shape[0] and float(weights.sum()) > 1e-9:
        return float(np.sum(probs * (weights / weights.sum())))
    return float(probs.mean())


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels = _load_labels(DATASET_ROOT / "ann.txt")
    all_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []

    for fold_idx, fold_dir in enumerate(_fold_dirs(), start=1):
        artefacts = _load_json(fold_dir / "classification" / "artefacts.json")
        old_ckpt = Path(artefacts["feature_extractor_config"]["params"]["texture_pretrain_ckpt"])
        wrapper, head, n_train_roi = _fit_fast_head(old_ckpt, old_ckpt.parent / "manifests" / "train.csv")

        fold_scores: Dict[str, List[float]] = {}
        fold_hard: Dict[str, List[float]] = {}
        y_true: List[int] = []

        for entity, sources in sorted(artefacts["test_entity_sources"].items()):
            subject = artefacts["test_entity_subject_map"][entity]
            if subject not in labels:
                continue
            video_path = str((sources or [None])[0])
            arrays_by_source, weights = _test_arrays_by_source(fold_dir, subject, video_path)
            y = int(labels[subject])
            y_true.append(y)
            row: Dict[str, Any] = {
                "fold": fold_idx,
                "subject": subject,
                "label": y,
                "n_frames": int(weights.shape[0]),
                "n_train_roi": n_train_roi,
                "old_projection_ckpt": str(old_ckpt),
            }
            for source, arrays in arrays_by_source.items():
                x = _embed_arrays(wrapper, arrays, batch_size=EMBED_BATCH_SIZE)
                probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
                hard = (probs >= 0.5).astype(np.float64)
                soft_score = _aggregate(probs, weights)
                hard_score = _aggregate(hard, weights)
                fold_scores.setdefault(source, []).append(soft_score)
                fold_hard.setdefault(source, []).append(hard_score)
                row[f"{source}_soft"] = soft_score
                row[f"{source}_hard"] = hard_score
            all_rows.append(row)

        for source in sorted(fold_scores):
            soft = fold_scores[source]
            hard = fold_hard[source]
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "source": source,
                    "n": len(y_true),
                    "soft_auc": _binary_auc(y_true, soft),
                    "hard_auc": _binary_auc(y_true, hard),
                    **{f"soft_{k}": v for k, v in _metrics_at_threshold(y_true, soft).items()},
                    **{f"hard_{k}": v for k, v in _metrics_at_threshold(y_true, hard).items()},
                }
            )
        print(f"fold {fold_idx} done: n={len(y_true)} sources={','.join(sorted(fold_scores))}")
        del wrapper, head
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    with (OUT_ROOT / "per_video_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (OUT_ROOT / "fold_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    summary: List[Dict[str, Any]] = []
    y_pool = [int(r["label"]) for r in all_rows]
    for source in sorted({r["source"] for r in fold_rows}):
        folds = [r for r in fold_rows if r["source"] == source]
        soft_pool = [float(r[f"{source}_soft"]) for r in all_rows]
        hard_pool = [float(r[f"{source}_hard"]) for r in all_rows]
        soft_metrics = _metrics_at_threshold(y_pool, soft_pool)
        hard_metrics = _metrics_at_threshold(y_pool, hard_pool)
        summary.append(
            {
                "source": source,
                "soft_pooled_auc": _binary_auc(y_pool, soft_pool),
                "soft_mean_fold_auc": mean(float(r["soft_auc"]) for r in folds),
                "soft_std_fold_auc": pstdev(float(r["soft_auc"]) for r in folds),
                "soft_accuracy": soft_metrics["accuracy"],
                "soft_sensitivity": soft_metrics["sensitivity"],
                "soft_specificity": soft_metrics["specificity"],
                "hard_pooled_auc": _binary_auc(y_pool, hard_pool),
                "hard_mean_fold_auc": mean(float(r["hard_auc"]) for r in folds),
                "hard_std_fold_auc": pstdev(float(r["hard_auc"]) for r in folds),
                "hard_accuracy": hard_metrics["accuracy"],
                "hard_sensitivity": hard_metrics["sensitivity"],
                "hard_specificity": hard_metrics["specificity"],
            }
        )
    summary.sort(key=lambda r: (r["soft_accuracy"], r["soft_sensitivity"], r["soft_specificity"]), reverse=True)
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Texture ROI Source Fast Proxy",
        "",
        "Fast proxy: fold-local logistic head on the cached old 8D texture projection; detector/segmentation outputs come from the 5-fold run.",
        "",
        "| ROI source | Soft pooled AUC | Soft mean fold AUC | Soft Acc | Soft Sen | Soft Spec | Hard Acc | Hard Sen | Hard Spec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['source']} | {_pct(row['soft_pooled_auc'])} | "
            f"{_pct(row['soft_mean_fold_auc'])} ± {_pct(row['soft_std_fold_auc'])} | "
            f"{_pct(row['soft_accuracy'])} | {_pct(row['soft_sensitivity'])} | {_pct(row['soft_specificity'])} | "
            f"{_pct(row['hard_accuracy'])} | {_pct(row['hard_sensitivity'])} | {_pct(row['hard_specificity'])} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
