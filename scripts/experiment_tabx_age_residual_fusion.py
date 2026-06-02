from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from experiment_soft_ratio_frame_selection_fast import _binary_auc, _metrics_at_threshold, _pct


RESULTS_ROOT = Path("results") / "2026-05-23_16-15-54_schedule_29exp"
RESIDUAL_PREDICTIONS = Path("analysis") / "texture_age_residual_meta_20260523" / "per_video_predictions.csv"
OUT_ROOT = Path("analysis") / "tabx_age_residual_fusion_20260523"


def _load_xgboost_predictions() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fold_dir in sorted(RESULTS_ROOT.glob("*tabx_xgboost_kfold_*")):
        match = re.search(r"kfold_(\d+)", fold_dir.name)
        if match is None:
            continue
        fold = int(match.group(1))
        pred_path = fold_dir / "classification" / "predictions.json"
        if not pred_path.exists():
            continue
        for item in json.loads(pred_path.read_text(encoding="utf-8")):
            rows.append(
                {
                    "fold": fold,
                    "subject": item.get("subject_id") or item.get("entity_id"),
                    "label": int(item.get("label_true", 0)),
                    "prob": float(item.get("prob_positive", 0.0)),
                }
            )
    return rows


def _load_residual_predictions(model_name: str = "mean_residual_plus_age_logreg") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with RESIDUAL_PREDICTIONS.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("model") != model_name:
                continue
            rows.append(
                {
                    "fold": int(row["fold"]),
                    "subject": row["subject"],
                    "label": int(row["label"]),
                    "prob": float(row["prob"]),
                }
            )
    return rows


def _evaluate(y: Sequence[int], score: Sequence[float]) -> Dict[str, float]:
    return {"auc": _binary_auc(y, score), **_metrics_at_threshold(y, score)}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    xgb = _load_xgboost_predictions()
    residual = _load_residual_predictions()
    residual_map = {(r["fold"], r["subject"]): r for r in residual}

    paired: List[Dict[str, Any]] = []
    for row in xgb:
        key = (row["fold"], row["subject"])
        if key not in residual_map:
            continue
        paired.append(
            {
                "fold": row["fold"],
                "subject": row["subject"],
                "label": int(row["label"]),
                "tabx_xgboost_prob": float(row["prob"]),
                "age_residual_prob": float(residual_map[key]["prob"]),
            }
        )

    candidates = [
        ("tabx_xgboost_original", 1.0),
        ("age_residual_texture", 0.0),
        ("tabx_xgb_60_age_residual_40", 0.6),
    ]
    summary: List[Dict[str, Any]] = []
    for name, w_tabx in candidates:
        y = [int(r["label"]) for r in paired]
        score = [
            float(w_tabx) * float(r["tabx_xgboost_prob"])
            + (1.0 - float(w_tabx)) * float(r["age_residual_prob"])
            for r in paired
        ]
        metrics = _evaluate(y, score)
        summary.append({"model": name, "w_tabx": w_tabx, "n": len(y), **metrics})

    sweep: List[Dict[str, Any]] = []
    for w_tabx in np.linspace(0.0, 1.0, 11):
        y = [int(r["label"]) for r in paired]
        score = [
            float(w_tabx) * float(r["tabx_xgboost_prob"])
            + (1.0 - float(w_tabx)) * float(r["age_residual_prob"])
            for r in paired
        ]
        sweep.append({"w_tabx": float(w_tabx), **_evaluate(y, score)})

    for path, data in [
        (OUT_ROOT / "paired_predictions.csv", paired),
        (OUT_ROOT / "summary.csv", summary),
        (OUT_ROOT / "weight_sweep.csv", sweep),
    ]:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    lines = [
        "# TabX XGBoost + Age-Residual Texture Fusion",
        "",
        "This is a proxy sanity check over the completed 5-fold run. The 0.6/0.4 blend keeps the original TabX classifier dominant and uses the age-residual texture model as a correction signal.",
        "",
        "| Model | AUC | Accuracy | Sensitivity | Specificity |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['model']} | {_pct(row['auc'])} | {_pct(row['accuracy'])} | "
            f"{_pct(row['sensitivity'])} | {_pct(row['specificity'])} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
