from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracking.classification.feature_extractors.x import TabXDFeatureExtractor
from tracking.core.interfaces import FramePrediction, MaskStats, SegmentationData
from tracking.texture_pretrain.train_texture import run_from_config


RESULTS_ROOT = ROOT / "results" / "2026-05-23_16-15-54_schedule_29exp"
DATASET_ROOT = ROOT / "dataset" / "jp_all_20260522"
OUT_ROOT = ROOT / "analysis" / "soft_ratio_frame_selection_20260523"
MODEL_NAME = "YOLOv11"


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


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _head_exists(ckpt: Path) -> bool:
    if not ckpt.exists():
        return False
    try:
        import torch

        payload = torch.load(str(ckpt), map_location="cpu")
    except Exception:
        return False
    return isinstance(payload, dict) and isinstance(payload.get("head_state_dict"), dict)


def _ensure_texture_head(fold_idx: int, artefacts: Dict[str, Any]) -> Path:
    old_ckpt = Path(artefacts["feature_extractor_config"]["params"]["texture_pretrain_ckpt"])
    auto_root = old_ckpt.parent
    train_manifest = auto_root / "manifests" / "train.csv"
    val_manifest = auto_root / "manifests" / "val.csv"
    if not train_manifest.exists():
        raise FileNotFoundError(f"Missing train manifest: {train_manifest}")

    fold_out = OUT_ROOT / f"fold_{fold_idx:02d}"
    fold_out.mkdir(parents=True, exist_ok=True)
    save_path = fold_out / "texture_pretrain_5d_head.pth"
    if _head_exists(save_path):
        return save_path

    cfg = {
        "texture_pretrain": {
            "enable": True,
            "backbone": "convnext_tiny",
            "num_classes": 2,
            "embedding_dim": 5,
            "input_size": 224,
            "batch_size": 32,
            "epochs": 30,
            "lr": 1.0e-4,
            "weight_decay": 1.0e-4,
            "save_path": str(save_path),
            "save_backbone_only": False,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "num_workers": 0,
            "device": "auto",
            "amp": True,
            "head_type": "linear",
            "hidden_dim": 256,
            "dropout": 0.2,
            "pretrained_imagenet": True,
            "force_official_pretrained": True,
            "cache_enabled": True,
            "cache_dir": str(ROOT / "ckpt" / "texture_pretrain_cache_soft_ratio"),
            "train_manifest": str(train_manifest),
            "val_manifest": str(val_manifest) if val_manifest.exists() and val_manifest.stat().st_size > 0 else None,
        }
    }
    cfg_path = fold_out / "texture_pretrain_5d_head.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    summary = run_from_config(str(cfg_path))
    (fold_out / "texture_pretrain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return Path(summary.get("best_ckpt") or save_path)


def _prediction_samples(fold_dir: Path, subject: str) -> List[FramePrediction]:
    det_path = fold_dir / "test" / "detection" / "predictions_by_video" / subject / f"{MODEL_NAME}.json"
    trace_path = fold_dir / "test" / "segmentation" / "predictions" / "nnunet" / MODEL_NAME / subject / "roi_trace.json"
    detections = _load_json(det_path)
    trace = _load_json(trace_path) if trace_path.exists() else {}
    trace_by_frame = {int(k): v for k, v in trace.items()} if isinstance(trace, dict) else {}
    samples: List[FramePrediction] = []
    for item in detections:
        frame_index = int(item.get("frame_index", len(samples)))
        bbox = tuple(float(v) for v in item.get("bbox", [0, 0, 0, 0]))
        confidence = float(item.get("confidence", item.get("score", 1.0)) or 1.0)
        trace_item = trace_by_frame.get(frame_index, {})
        roi_bbox_raw = trace_item.get("roi_bbox") if isinstance(trace_item, dict) else None
        roi_bbox = tuple(float(v) for v in roi_bbox_raw) if isinstance(roi_bbox_raw, list) and len(roi_bbox_raw) == 4 else None
        stats_bbox = roi_bbox or bbox
        seg = SegmentationData(
            mask_path=None,
            stats=MaskStats(
                area_px=1.0,
                bbox=stats_bbox,
                centroid=(0.0, 0.0),
                perimeter_px=0.0,
                equivalent_diameter_px=0.0,
            ),
            roi_bbox=roi_bbox,
        )
        samples.append(
            FramePrediction(
                frame_index=frame_index,
                bbox=bbox,
                score=confidence,
                confidence=confidence,
                segmentation=seg,
                is_fallback=bool(item.get("is_fallback", False)),
                bbox_source=str(item.get("bbox_source", "detector")),
            )
        )
    samples.sort(key=lambda s: int(s.frame_index))
    return samples


def _soft_ratio(ckpt: Path, video_path: str, samples: List[FramePrediction], percentile: float) -> float:
    fe = TabXDFeatureExtractor(
        {
            "texture_mode": "pretrain",
            "texture_pretrain_ckpt": str(ckpt),
            "texture_image_size": 224,
            "texture_device": "auto",
            "roi_pad_ratio": 0.15,
            "confidence_percentile": float(percentile),
            "_runtime_texture_preprocessing": {
                "scheme": "A",
                "preproc_steps": [{"name": "CLAHE", "params": {}}],
            },
        }
    )
    feat = fe.extract_video(samples, video_path=video_path)
    return float(feat.get("cnn_disease_soft_ratio", 0.0))


def _pct(v: float) -> str:
    return "nan" if not np.isfinite(v) else f"{v * 100.0:.2f}%"


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels = _load_labels(DATASET_ROOT / "ann.txt")
    all_rows: List[Dict[str, Any]] = []
    fold_summaries: List[Dict[str, Any]] = []

    for fold_idx, fold_dir in enumerate(_fold_dirs(), start=1):
        artefacts = _load_json(fold_dir / "classification" / "artefacts.json")
        ckpt = _ensure_texture_head(fold_idx, artefacts)
        y_true: List[int] = []
        score_all: List[float] = []
        score_top30: List[float] = []

        for entity, sources in sorted(artefacts["test_entity_sources"].items()):
            subject = artefacts["test_entity_subject_map"][entity]
            video_path = str((sources or [None])[0])
            if not video_path or subject not in labels:
                continue
            samples = _prediction_samples(fold_dir, subject)
            s_all = _soft_ratio(ckpt, video_path, samples, 1.0)
            s_top30 = _soft_ratio(ckpt, video_path, samples, 0.3)
            y = int(labels[subject])
            y_true.append(y)
            score_all.append(s_all)
            score_top30.append(s_top30)
            all_rows.append(
                {
                    "fold": fold_idx,
                    "subject": subject,
                    "label": y,
                    "n_frames": len(samples),
                    "soft_ratio_all": s_all,
                    "soft_ratio_top30": s_top30,
                    "delta_top30_minus_all": s_top30 - s_all,
                    "ckpt": str(ckpt),
                }
            )

        row = {
            "fold": fold_idx,
            "n": len(y_true),
            "auc_all": _binary_auc(y_true, score_all),
            "auc_top30": _binary_auc(y_true, score_top30),
            **{f"all_{k}": v for k, v in _metrics_at_threshold(y_true, score_all).items()},
            **{f"top30_{k}": v for k, v in _metrics_at_threshold(y_true, score_top30).items()},
        }
        fold_summaries.append(row)
        print(
            f"fold {fold_idx}: AUC all={row['auc_all']:.4f}, "
            f"top30={row['auc_top30']:.4f}, n={row['n']}"
        )

    fieldnames = [
        "fold",
        "subject",
        "label",
        "n_frames",
        "soft_ratio_all",
        "soft_ratio_top30",
        "delta_top30_minus_all",
        "ckpt",
    ]
    with (OUT_ROOT / "per_video_soft_ratio.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    with (OUT_ROOT / "fold_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(fold_summaries)

    y_pool = [int(r["label"]) for r in all_rows]
    all_pool = [float(r["soft_ratio_all"]) for r in all_rows]
    top_pool = [float(r["soft_ratio_top30"]) for r in all_rows]
    summary = {
        "n_videos": len(all_rows),
        "pooled_auc_all": _binary_auc(y_pool, all_pool),
        "pooled_auc_top30": _binary_auc(y_pool, top_pool),
        "mean_fold_auc_all": mean(r["auc_all"] for r in fold_summaries),
        "std_fold_auc_all": pstdev(r["auc_all"] for r in fold_summaries),
        "mean_fold_auc_top30": mean(r["auc_top30"] for r in fold_summaries),
        "std_fold_auc_top30": pstdev(r["auc_top30"] for r in fold_summaries),
        "threshold_0_5_all": _metrics_at_threshold(y_pool, all_pool),
        "threshold_0_5_top30": _metrics_at_threshold(y_pool, top_pool),
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Soft Ratio Frame Selection",
        "",
        "| Method | Pooled AUC | Mean fold AUC | Threshold 0.5 Acc | Sen | Spec |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| All frames | {_pct(summary['pooled_auc_all'])} | "
            f"{_pct(summary['mean_fold_auc_all'])} ± {_pct(summary['std_fold_auc_all'])} | "
            f"{_pct(summary['threshold_0_5_all']['accuracy'])} | "
            f"{_pct(summary['threshold_0_5_all']['sensitivity'])} | "
            f"{_pct(summary['threshold_0_5_all']['specificity'])} |"
        ),
        (
            f"| Top 30% confidence | {_pct(summary['pooled_auc_top30'])} | "
            f"{_pct(summary['mean_fold_auc_top30'])} ± {_pct(summary['std_fold_auc_top30'])} | "
            f"{_pct(summary['threshold_0_5_top30']['accuracy'])} | "
            f"{_pct(summary['threshold_0_5_top30']['sensitivity'])} | "
            f"{_pct(summary['threshold_0_5_top30']['specificity'])} |"
        ),
        "",
        "Notes: per fold texture head is retrained from the cached train/val ROI manifests; detector and segmentation outputs are reused from the supplied 5-fold run.",
    ]
    (OUT_ROOT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
