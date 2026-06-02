from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment_soft_ratio_frame_selection_fast import (
    DATASET_ROOT,
    OUT_ROOT as BASE_OUT_ROOT,
    _binary_auc,
    _embed_arrays,
    _fit_fast_head,
    _image_to_chw,
    _load_json,
    _load_labels,
    _metrics_at_threshold,
    _pct,
    _read_manifest,
    _test_arrays_and_weights,
)
from tracking.classification.texture_backbone import TextureBackboneWrapper


RESULTS_ROOT = Path("results") / "2026-05-23_16-15-54_schedule_29exp"
OUT_ROOT = BASE_OUT_ROOT.parent / "texture_jitter_robust_head_20260523"


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _jitter_chw(chw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = np.transpose(chw, (1, 2, 0))
    h, w = img.shape[:2]
    scale = float(rng.uniform(0.85, 1.18))
    angle = float(rng.uniform(-8.0, 8.0))
    tx = float(rng.uniform(-0.12, 0.12) * w)
    ty = float(rng.uniform(-0.12, 0.12) * h)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[:, 2] += (tx, ty)
    warped = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    warped = np.clip(warped, 0.0, 1.0).astype(np.float32)
    return np.transpose(warped, (2, 0, 1)).astype(np.float32)


def _fit_head_with_optional_jitter(
    old_ckpt: Path,
    manifest: Path,
    *,
    n_jitter: int,
    seed: int,
) -> Tuple[TextureBackboneWrapper, Any, int]:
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
    rng = np.random.default_rng(seed)
    arrays: List[np.ndarray] = []
    y_rows: List[int] = []
    for path, label in zip(paths, labels):
        arr = _image_to_chw(path)
        if arr is None:
            continue
        arrays.append(arr)
        y_rows.append(int(label))
        for _ in range(max(0, int(n_jitter))):
            arrays.append(_jitter_chw(arr, rng))
            y_rows.append(int(label))
    x = _embed_arrays(wrapper, arrays)
    y = np.asarray(y_rows[: x.shape[0]], dtype=np.int64)
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )
    head.fit(x, y)
    return wrapper, head, int(x.shape[0])


def _aggregate_score(probs: np.ndarray, weights: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if probs.size == 0:
        return 0.0
    if weights.shape[0] == probs.shape[0] and float(weights.sum()) > 1e-9:
        return float(np.sum(probs * (weights / weights.sum())))
    return float(probs.mean())


def _evaluate_setting(n_jitter: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    labels = _load_labels(DATASET_ROOT / "ann.txt")
    fold_rows: List[Dict[str, Any]] = []
    per_video: List[Dict[str, Any]] = []
    for fold_idx, fold_dir in enumerate(_fold_dirs(), start=1):
        artefacts = _load_json(fold_dir / "classification" / "artefacts.json")
        old_ckpt = Path(artefacts["feature_extractor_config"]["params"]["texture_pretrain_ckpt"])
        if n_jitter <= 0:
            wrapper, head, n_train = _fit_fast_head(old_ckpt, old_ckpt.parent / "manifests" / "train.csv")
        else:
            wrapper, head, n_train = _fit_head_with_optional_jitter(
                old_ckpt,
                old_ckpt.parent / "manifests" / "train.csv",
                n_jitter=n_jitter,
                seed=42 + fold_idx,
            )
        y_true: List[int] = []
        scores: List[float] = []
        for entity, sources in sorted(artefacts["test_entity_sources"].items()):
            subject = artefacts["test_entity_subject_map"][entity]
            if subject not in labels:
                continue
            arrays, weights = _test_arrays_and_weights(fold_dir, subject, str((sources or [None])[0]))
            x = _embed_arrays(wrapper, arrays)
            probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
            score = _aggregate_score(probs, weights)
            y = int(labels[subject])
            y_true.append(y)
            scores.append(score)
            per_video.append(
                {
                    "setting": f"jitter_{n_jitter}",
                    "fold": fold_idx,
                    "subject": subject,
                    "label": y,
                    "score": score,
                    "n_train_roi": n_train,
                }
            )
        fold_rows.append(
            {
                "setting": f"jitter_{n_jitter}",
                "fold": fold_idx,
                "n": len(y_true),
                "auc": _binary_auc(y_true, scores),
                **_metrics_at_threshold(y_true, scores),
            }
        )
        print(f"jitter={n_jitter} fold {fold_idx} done")
        del wrapper, head
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return fold_rows, per_video


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_fold_rows: List[Dict[str, Any]] = []
    all_video_rows: List[Dict[str, Any]] = []
    for n_jitter in (0, 1, 2, 4):
        fold_rows, video_rows = _evaluate_setting(n_jitter)
        all_fold_rows.extend(fold_rows)
        all_video_rows.extend(video_rows)

    summary: List[Dict[str, Any]] = []
    for setting in sorted({r["setting"] for r in all_fold_rows}):
        fr = [r for r in all_fold_rows if r["setting"] == setting]
        vr = [r for r in all_video_rows if r["setting"] == setting]
        y = [int(r["label"]) for r in vr]
        s = [float(r["score"]) for r in vr]
        pooled = _metrics_at_threshold(y, s)
        summary.append(
            {
                "setting": setting,
                "pooled_auc": _binary_auc(y, s),
                "pooled_accuracy": pooled["accuracy"],
                "pooled_sensitivity": pooled["sensitivity"],
                "pooled_specificity": pooled["specificity"],
                "mean_fold_auc": mean(float(r["auc"]) for r in fr),
                "std_fold_auc": pstdev(float(r["auc"]) for r in fr),
                "mean_fold_accuracy": mean(float(r["accuracy"]) for r in fr),
                "mean_fold_sensitivity": mean(float(r["sensitivity"]) for r in fr),
                "mean_fold_specificity": mean(float(r["specificity"]) for r in fr),
            }
        )
    summary.sort(key=lambda r: (r["pooled_accuracy"], r["pooled_sensitivity"], r["pooled_specificity"]), reverse=True)

    for path, rows in [
        (OUT_ROOT / "fold_metrics.csv", all_fold_rows),
        (OUT_ROOT / "per_video_scores.csv", all_video_rows),
        (OUT_ROOT / "summary.csv", summary),
    ]:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Texture Jitter Robust Head",
        "",
        "| Setting | Pooled AUC | Mean Fold AUC | Acc@0.5 | Sens@0.5 | Spec@0.5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['setting']} | {_pct(row['pooled_auc'])} | "
            f"{_pct(row['mean_fold_auc'])} ± {_pct(row['std_fold_auc'])} | "
            f"{_pct(row['pooled_accuracy'])} | {_pct(row['pooled_sensitivity'])} | "
            f"{_pct(row['pooled_specificity'])} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
