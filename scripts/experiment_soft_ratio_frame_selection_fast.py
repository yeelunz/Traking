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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracking.classification.texture_backbone import TextureBackboneWrapper  # noqa: E402
from tracking.classification.feature_extractors.v3pro import (  # noqa: E402
    _apply_preprocs_frame_like_segmentation,
    _build_runtime_preprocs_from_cfg,
    _crop_roi_with_padding,
)


RESULTS_ROOT = ROOT / "results" / "2026-05-23_16-15-54_schedule_29exp"
DATASET_ROOT = ROOT / "dataset" / "jp_all_20260522"
OUT_ROOT = ROOT / "analysis" / "soft_ratio_frame_selection_fast_20260523"
MODEL_NAME = "YOLOv11"
EMBED_BATCH_SIZE = 16


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_labels(path: Path) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            labels[parts[0]] = int(parts[1])
    return labels


def _binary_auc(y_true: Sequence[int], score: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg))
        wins += 0.5 * float(np.sum(p == neg))
    return float(wins / float(pos.size * neg.size))


def _metrics_at_threshold(y_true: Sequence[int], score: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    pred = (np.asarray(score, dtype=np.float64) >= float(threshold)).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {
        "accuracy": float((tp + tn) / max(1, y.size)),
        "sensitivity": float(tp / max(1, tp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
    }


def _pct(v: float) -> str:
    return "nan" if not np.isfinite(v) else f"{v * 100.0:.2f}%"


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _read_manifest(path: Path) -> Tuple[List[str], List[int]]:
    images: List[str] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            images.append(row["image_path"])
            labels.append(int(row["label"]))
    return images, labels


def _image_to_chw(path: str, image_size: int = 224) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    resized = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


def _embed_arrays(
    wrapper: TextureBackboneWrapper,
    arrays: List[np.ndarray],
    batch_size: int = EMBED_BATCH_SIZE,
) -> np.ndarray:
    import torch

    if not arrays:
        return np.zeros((0, int(wrapper.texture_dim)), dtype=np.float32)
    device = next(wrapper.parameters()).device
    out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(arrays), batch_size):
            xb = torch.tensor(np.stack(arrays[start:start + batch_size]), dtype=torch.float32, device=device)
            emb = wrapper(xb).detach().cpu().numpy().astype(np.float32)
            out.append(emb.reshape(emb.shape[0], -1))
            del xb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return np.vstack(out)


def _fit_fast_head(old_ckpt: Path, manifest: Path):
    import torch

    wrapper = TextureBackboneWrapper(
        mode="pretrain",
        backbone_name="convnext_tiny",
        texture_dim=8,
        image_size=224,
        pretrain_ckpt=str(old_ckpt),
        pretrained_imagenet=True,
    )
    wrapper = wrapper.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    wrapper.eval()

    paths, labels = _read_manifest(manifest)
    arrays = [arr for p in paths if (arr := _image_to_chw(p)) is not None]
    y = np.asarray(labels[: len(arrays)], dtype=np.int64)
    X = _embed_arrays(wrapper, arrays)
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )
    head.fit(X, y)
    return wrapper, head, int(X.shape[0])


def _load_runtime_preprocs() -> Tuple[list, list]:
    cfg = {
        "scheme": "A",
        "preproc_steps": [{"name": "CLAHE", "params": {}}],
    }
    return _build_runtime_preprocs_from_cfg(cfg)


def _test_arrays_and_weights(fold_dir: Path, subject: str, video_path: str) -> Tuple[List[np.ndarray], np.ndarray]:
    det_path = fold_dir / "test" / "detection" / "predictions_by_video" / subject / f"{MODEL_NAME}.json"
    trace_path = fold_dir / "test" / "segmentation" / "predictions" / "nnunet" / MODEL_NAME / subject / "roi_trace.json"
    detections = _load_json(det_path)
    trace = _load_json(trace_path) if trace_path.exists() else {}
    trace_by_frame = {int(k): v for k, v in trace.items()} if isinstance(trace, dict) else {}
    global_pre, roi_pre = _load_runtime_preprocs()

    det_sorted = sorted(detections, key=lambda r: int(r.get("frame_index", 0)))
    wanted = {int(item.get("frame_index", i)): item for i, item in enumerate(det_sorted)}
    max_frame = max(wanted.keys()) if wanted else -1

    cap = cv2.VideoCapture(video_path)
    arrays: List[np.ndarray] = []
    weights: List[float] = []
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
            confidence = float(item.get("confidence", item.get("score", 1.0)) or 1.0)
            trace_item = trace_by_frame.get(frame_index, {})
            roi_bbox = trace_item.get("roi_bbox") if isinstance(trace_item, dict) else None
            bbox = roi_bbox if isinstance(roi_bbox, list) and len(roi_bbox) == 4 else item.get("bbox", [0, 0, 0, 0])

            if global_pre:
                frame = _apply_preprocs_frame_like_segmentation(frame, global_pre)
            roi = _crop_roi_with_padding(frame, bbox, 0.0 if bbox is roi_bbox else 0.15)
            if roi is None:
                frame_index += 1
                continue
            if roi_pre:
                roi = _apply_preprocs_frame_like_segmentation(roi, roi_pre)
            resized = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            arrays.append(np.transpose(rgb, (2, 0, 1)).astype(np.float32))
            weights.append(confidence)
            frame_index += 1
    finally:
        cap.release()
    return arrays, np.asarray(weights, dtype=np.float64)


def _aggregate(probs: np.ndarray, weights: np.ndarray, top_fraction: float) -> float:
    if probs.size == 0:
        return 0.0
    n = probs.shape[0]
    if top_fraction < 1.0 and weights.shape[0] == n:
        k = max(1, int(np.ceil(float(n) * float(top_fraction))))
        keep = np.argsort(weights)[::-1][:k]
        probs = probs[keep]
        weights = weights[keep]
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
        train_manifest = old_ckpt.parent / "manifests" / "train.csv"
        wrapper, head, n_train_roi = _fit_fast_head(old_ckpt, train_manifest)

        y_true: List[int] = []
        score_all: List[float] = []
        score_top30: List[float] = []
        hard_all: List[float] = []
        hard_top30: List[float] = []
        for entity, sources in sorted(artefacts["test_entity_sources"].items()):
            subject = artefacts["test_entity_subject_map"][entity]
            if subject not in labels:
                continue
            video_path = str((sources or [None])[0])
            arrays, weights = _test_arrays_and_weights(fold_dir, subject, video_path)
            X = _embed_arrays(wrapper, arrays)
            probs = head.predict_proba(X)[:, 1] if X.shape[0] else np.zeros((0,), dtype=np.float64)
            s_all = _aggregate(probs, weights, 1.0)
            s_top30 = _aggregate(probs, weights, 0.3)
            h = (probs >= 0.5).astype(np.float64)
            h_all = _aggregate(h, weights, 1.0)
            h_top30 = _aggregate(h, weights, 0.3)
            y = int(labels[subject])
            y_true.append(y)
            score_all.append(s_all)
            score_top30.append(s_top30)
            hard_all.append(h_all)
            hard_top30.append(h_top30)
            all_rows.append(
                {
                    "fold": fold_idx,
                    "subject": subject,
                    "label": y,
                    "n_frames": int(len(arrays)),
                    "soft_ratio_all": s_all,
                    "soft_ratio_top30": s_top30,
                    "hard_ratio_all": h_all,
                    "hard_ratio_top30": h_top30,
                    "delta_top30_minus_all": s_top30 - s_all,
                    "n_train_roi": n_train_roi,
                    "old_projection_ckpt": str(old_ckpt),
                }
            )

        row = {
            "fold": fold_idx,
            "n": len(y_true),
            "auc_all": _binary_auc(y_true, score_all),
            "auc_top30": _binary_auc(y_true, score_top30),
            "auc_hard_all": _binary_auc(y_true, hard_all),
            "auc_hard_top30": _binary_auc(y_true, hard_top30),
            **{f"all_{k}": v for k, v in _metrics_at_threshold(y_true, score_all).items()},
            **{f"top30_{k}": v for k, v in _metrics_at_threshold(y_true, score_top30).items()},
            **{f"hard_all_{k}": v for k, v in _metrics_at_threshold(y_true, hard_all).items()},
            **{f"hard_top30_{k}": v for k, v in _metrics_at_threshold(y_true, hard_top30).items()},
        }
        fold_rows.append(row)
        print(
            f"fold {fold_idx}: soft all={row['auc_all']:.4f}, soft top30={row['auc_top30']:.4f}, "
            f"hard all={row['auc_hard_all']:.4f}, hard top30={row['auc_hard_top30']:.4f}, n={row['n']}"
        )
        del wrapper, head
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    with (OUT_ROOT / "per_video_soft_ratio.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (OUT_ROOT / "fold_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    y_pool = [int(r["label"]) for r in all_rows]
    all_pool = [float(r["soft_ratio_all"]) for r in all_rows]
    top_pool = [float(r["soft_ratio_top30"]) for r in all_rows]
    hard_all_pool = [float(r["hard_ratio_all"]) for r in all_rows]
    hard_top_pool = [float(r["hard_ratio_top30"]) for r in all_rows]
    summary = {
        "n_videos": len(all_rows),
        "pooled_auc_all": _binary_auc(y_pool, all_pool),
        "pooled_auc_top30": _binary_auc(y_pool, top_pool),
        "pooled_auc_hard_all": _binary_auc(y_pool, hard_all_pool),
        "pooled_auc_hard_top30": _binary_auc(y_pool, hard_top_pool),
        "mean_fold_auc_all": mean(r["auc_all"] for r in fold_rows),
        "std_fold_auc_all": pstdev(r["auc_all"] for r in fold_rows),
        "mean_fold_auc_top30": mean(r["auc_top30"] for r in fold_rows),
        "std_fold_auc_top30": pstdev(r["auc_top30"] for r in fold_rows),
        "mean_fold_auc_hard_all": mean(r["auc_hard_all"] for r in fold_rows),
        "std_fold_auc_hard_all": pstdev(r["auc_hard_all"] for r in fold_rows),
        "mean_fold_auc_hard_top30": mean(r["auc_hard_top30"] for r in fold_rows),
        "std_fold_auc_hard_top30": pstdev(r["auc_hard_top30"] for r in fold_rows),
        "threshold_0_5_all": _metrics_at_threshold(y_pool, all_pool),
        "threshold_0_5_top30": _metrics_at_threshold(y_pool, top_pool),
        "threshold_0_5_hard_all": _metrics_at_threshold(y_pool, hard_all_pool),
        "threshold_0_5_hard_top30": _metrics_at_threshold(y_pool, hard_top_pool),
        "note": "Fast proxy: old supervised 8D projection is reused and a fold-local logistic head is fit on cached train ROI embeddings because the original checkpoint did not store head_state_dict.",
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Soft Ratio Frame Selection Fast Proxy",
        "",
        "| Method | Pooled AUC | Mean fold AUC | Threshold 0.5 Acc | Sen | Spec |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Soft all frames | {_pct(summary['pooled_auc_all'])} | {_pct(summary['mean_fold_auc_all'])} ± {_pct(summary['std_fold_auc_all'])} | {_pct(summary['threshold_0_5_all']['accuracy'])} | {_pct(summary['threshold_0_5_all']['sensitivity'])} | {_pct(summary['threshold_0_5_all']['specificity'])} |",
        f"| Soft top 30% confidence | {_pct(summary['pooled_auc_top30'])} | {_pct(summary['mean_fold_auc_top30'])} ± {_pct(summary['std_fold_auc_top30'])} | {_pct(summary['threshold_0_5_top30']['accuracy'])} | {_pct(summary['threshold_0_5_top30']['sensitivity'])} | {_pct(summary['threshold_0_5_top30']['specificity'])} |",
        f"| Hard all frames | {_pct(summary['pooled_auc_hard_all'])} | {_pct(summary['mean_fold_auc_hard_all'])} ± {_pct(summary['std_fold_auc_hard_all'])} | {_pct(summary['threshold_0_5_hard_all']['accuracy'])} | {_pct(summary['threshold_0_5_hard_all']['sensitivity'])} | {_pct(summary['threshold_0_5_hard_all']['specificity'])} |",
        f"| Hard top 30% confidence | {_pct(summary['pooled_auc_hard_top30'])} | {_pct(summary['mean_fold_auc_hard_top30'])} ± {_pct(summary['std_fold_auc_hard_top30'])} | {_pct(summary['threshold_0_5_hard_top30']['accuracy'])} | {_pct(summary['threshold_0_5_hard_top30']['sensitivity'])} | {_pct(summary['threshold_0_5_hard_top30']['specificity'])} |",
        "",
        summary["note"],
    ]
    (OUT_ROOT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
