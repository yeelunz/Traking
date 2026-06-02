from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Sequence

import numpy as np

from experiment_soft_ratio_frame_selection_fast import (
    DATASET_ROOT,
    OUT_ROOT as BASE_OUT_ROOT,
    _binary_auc,
    _embed_arrays,
    _fit_fast_head,
    _fold_dirs,
    _load_json,
    _load_labels,
    _metrics_at_threshold,
    _pct,
    _test_arrays_and_weights,
)


OUT_ROOT = BASE_OUT_ROOT.parent / "soft_ratio_aggregation_strategies_20260523"


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 0.0
    if weights.shape[0] == values.shape[0] and float(weights.sum()) > 1e-9:
        return float(np.sum(values * (weights / weights.sum())))
    return float(values.mean())


def _top_conf(values: np.ndarray, weights: np.ndarray, fraction: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.size == 0 or weights.shape[0] != values.shape[0]:
        return values
    k = max(1, int(np.ceil(values.shape[0] * float(fraction))))
    keep = np.argsort(weights)[::-1][:k]
    return values[keep]


def _trimmed_mean(values: np.ndarray, trim: float) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    if values.size == 0:
        return 0.0
    k = int(np.floor(values.size * float(trim)))
    if k * 2 >= values.size:
        return float(values.mean())
    return float(values[k: values.size - k].mean())


def _score_map(probs: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    hard = (probs >= 0.5).astype(np.float64)
    top30 = _top_conf(probs, weights, 0.3)
    top50 = _top_conf(probs, weights, 0.5)
    return {
        "soft_conf_mean_all": _weighted_mean(probs, weights),
        "soft_mean_all": float(probs.mean()) if probs.size else 0.0,
        "soft_median_all": float(np.median(probs)) if probs.size else 0.0,
        "soft_trim10_all": _trimmed_mean(probs, 0.10),
        "soft_trim20_all": _trimmed_mean(probs, 0.20),
        "soft_p60_all": float(np.percentile(probs, 60)) if probs.size else 0.0,
        "soft_p75_all": float(np.percentile(probs, 75)) if probs.size else 0.0,
        "soft_top30_conf_mean": _weighted_mean(top30, np.ones_like(top30)),
        "soft_top50_conf_mean": _weighted_mean(top50, np.ones_like(top50)),
        "hard_conf_mean_all": _weighted_mean(hard, weights),
        "hard_mean_all": float(hard.mean()) if hard.size else 0.0,
        "hard_median_all": float(np.median(hard)) if hard.size else 0.0,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels = _load_labels(DATASET_ROOT / "ann.txt")
    per_video: List[Dict[str, Any]] = []
    fold_strategy_rows: List[Dict[str, Any]] = []

    for fold_idx, fold_dir in enumerate(_fold_dirs(), start=1):
        artefacts = _load_json(fold_dir / "classification" / "artefacts.json")
        old_ckpt = Path(artefacts["feature_extractor_config"]["params"]["texture_pretrain_ckpt"])
        wrapper, head, _ = _fit_fast_head(old_ckpt, old_ckpt.parent / "manifests" / "train.csv")

        fold_rows: List[Dict[str, Any]] = []
        for entity, sources in sorted(artefacts["test_entity_sources"].items()):
            subject = artefacts["test_entity_subject_map"][entity]
            if subject not in labels:
                continue
            video_path = str((sources or [None])[0])
            arrays, weights = _test_arrays_and_weights(fold_dir, subject, video_path)
            x = _embed_arrays(wrapper, arrays)
            probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
            row = {
                "fold": fold_idx,
                "subject": subject,
                "label": int(labels[subject]),
                "n_frames": int(len(probs)),
                **_score_map(probs, weights),
            }
            per_video.append(row)
            fold_rows.append(row)

        strategy_names = [k for k in fold_rows[0].keys() if k not in {"fold", "subject", "label", "n_frames"}]
        for name in strategy_names:
            y = [int(r["label"]) for r in fold_rows]
            s = [float(r[name]) for r in fold_rows]
            metrics = _metrics_at_threshold(y, s)
            fold_strategy_rows.append(
                {
                    "fold": fold_idx,
                    "strategy": name,
                    "auc": _binary_auc(y, s),
                    **metrics,
                }
            )
        print(f"fold {fold_idx} done")
        del wrapper, head
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    strategy_names = sorted({r["strategy"] for r in fold_strategy_rows})
    summary_rows: List[Dict[str, Any]] = []
    y_pool = [int(r["label"]) for r in per_video]
    for name in strategy_names:
        pooled_scores = [float(r[name]) for r in per_video]
        fold_auc = [float(r["auc"]) for r in fold_strategy_rows if r["strategy"] == name]
        fold_acc = [float(r["accuracy"]) for r in fold_strategy_rows if r["strategy"] == name]
        fold_sen = [float(r["sensitivity"]) for r in fold_strategy_rows if r["strategy"] == name]
        fold_spec = [float(r["specificity"]) for r in fold_strategy_rows if r["strategy"] == name]
        pooled_metrics = _metrics_at_threshold(y_pool, pooled_scores)
        summary_rows.append(
            {
                "strategy": name,
                "pooled_auc": _binary_auc(y_pool, pooled_scores),
                "mean_fold_auc": mean(fold_auc),
                "std_fold_auc": pstdev(fold_auc),
                "pooled_accuracy": pooled_metrics["accuracy"],
                "pooled_sensitivity": pooled_metrics["sensitivity"],
                "pooled_specificity": pooled_metrics["specificity"],
                "mean_fold_accuracy": mean(fold_acc),
                "mean_fold_sensitivity": mean(fold_sen),
                "mean_fold_specificity": mean(fold_spec),
            }
        )
    summary_rows.sort(key=lambda r: (r["pooled_specificity"], r["pooled_auc"], r["pooled_sensitivity"]), reverse=True)

    for path, rows in [
        (OUT_ROOT / "per_video_scores.csv", per_video),
        (OUT_ROOT / "fold_strategy_metrics.csv", fold_strategy_rows),
        (OUT_ROOT / "summary.csv", summary_rows),
    ]:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    (OUT_ROOT / "summary.json").write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Soft Ratio Aggregation Strategies",
        "",
        "| Strategy | Pooled AUC | Mean Fold AUC | Acc@0.5 | Sens@0.5 | Spec@0.5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['strategy']} | {_pct(row['pooled_auc'])} | "
            f"{_pct(row['mean_fold_auc'])} ± {_pct(row['std_fold_auc'])} | "
            f"{_pct(row['pooled_accuracy'])} | {_pct(row['pooled_sensitivity'])} | "
            f"{_pct(row['pooled_specificity'])} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
