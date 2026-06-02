from __future__ import annotations

import csv
import gc
import json
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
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
    _test_arrays_and_weights,
)


RESULTS_ROOT = Path("results") / "2026-05-23_16-15-54_schedule_29exp"
OUT_ROOT = BASE_OUT_ROOT.parent / "texture_distribution_meta_20260523"
SUBJECT_RE = re.compile(r"([^\\/]+)__[^\\/]+__f\d+\.png$", re.IGNORECASE)


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _read_manifest_grouped(path: Path) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return grouped
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            img = str(row.get("image_path", ""))
            label = int(row.get("label", 0))
            match = SUBJECT_RE.search(img)
            if match is None:
                continue
            subject = match.group(1)
            item = grouped.setdefault(subject, {"label": label, "paths": []})
            item["paths"].append(img)
    return grouped


def _merge_grouped(*items: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for grouped in items:
        for subject, payload in grouped.items():
            dst = out.setdefault(subject, {"label": int(payload["label"]), "paths": []})
            dst["paths"].extend(payload.get("paths", []))
    return out


def _prob_distribution_features(probs: Sequence[float], weights: Sequence[float] | None = None) -> Dict[str, float]:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return {
            "mean": 0.0,
            "weighted_mean": 0.0,
            "std": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "hard_ratio": 0.0,
            "burden_070": 0.0,
            "burden_080": 0.0,
            "top10_mean": 0.0,
            "bottom10_mean": 0.0,
            "iqr": 0.0,
            "spike_gap": 0.0,
        }
    w = np.asarray(weights if weights is not None else np.ones_like(p), dtype=np.float64).reshape(-1)
    if w.shape[0] == p.shape[0] and float(w.sum()) > 1e-9:
        weighted_mean = float(np.sum(p * (w / w.sum())))
    else:
        weighted_mean = float(p.mean())
    top_k = max(1, int(np.ceil(p.size * 0.10)))
    sorted_p = np.sort(p)
    q25 = float(np.percentile(p, 25))
    q75 = float(np.percentile(p, 75))
    top10 = float(sorted_p[-top_k:].mean())
    bottom10 = float(sorted_p[:top_k].mean())
    return {
        "mean": float(p.mean()),
        "weighted_mean": weighted_mean,
        "std": float(p.std()),
        "p10": float(np.percentile(p, 10)),
        "p25": q25,
        "median": float(np.median(p)),
        "p75": q75,
        "p90": float(np.percentile(p, 90)),
        "hard_ratio": float(np.mean(p >= 0.5)),
        "burden_070": float(np.mean(p >= 0.7)),
        "burden_080": float(np.mean(p >= 0.8)),
        "top10_mean": top10,
        "bottom10_mean": bottom10,
        "iqr": float(q75 - q25),
        "spike_gap": float(top10 - float(np.median(p))),
    }


def _train_manifest_features(wrapper: Any, head: Any, old_ckpt: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    grouped = _merge_grouped(
        _read_manifest_grouped(old_ckpt.parent / "manifests" / "train.csv"),
        _read_manifest_grouped(old_ckpt.parent / "manifests" / "val.csv"),
    )
    subjects: List[str] = []
    labels: List[int] = []
    rows: List[List[float]] = []
    for subject, payload in sorted(grouped.items()):
        arrays = [arr for p in payload.get("paths", []) if (arr := _image_to_chw(p)) is not None]
        x = _embed_arrays(wrapper, arrays)
        probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
        feat = _prob_distribution_features(probs)
        subjects.append(subject)
        labels.append(int(payload["label"]))
        rows.append([float(feat[k]) for k in FEATURE_NAMES])
    return subjects, np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _test_detector_features(
    fold_dir: Path,
    artefacts: Dict[str, Any],
    wrapper: Any,
    head: Any,
    labels_map: Dict[str, int],
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    subjects: List[str] = []
    labels: List[int] = []
    rows: List[List[float]] = []
    for entity, sources in sorted(artefacts["test_entity_sources"].items()):
        subject = artefacts["test_entity_subject_map"][entity]
        if subject not in labels_map:
            continue
        video_path = str((sources or [None])[0])
        arrays, weights = _test_arrays_and_weights(fold_dir, subject, video_path)
        x = _embed_arrays(wrapper, arrays)
        probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
        feat = _prob_distribution_features(probs, weights)
        subjects.append(subject)
        labels.append(int(labels_map[subject]))
        rows.append([float(feat[k]) for k in FEATURE_NAMES])
    return subjects, np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)


FEATURE_NAMES = [
    "mean",
    "weighted_mean",
    "std",
    "p10",
    "p25",
    "median",
    "p75",
    "p90",
    "hard_ratio",
    "burden_070",
    "burden_080",
    "top10_mean",
    "bottom10_mean",
    "iqr",
    "spike_gap",
]


def _positive_probs(model: Any, x: np.ndarray) -> np.ndarray:
    prob = model.predict_proba(x)
    classes = getattr(model, "classes_", np.asarray([0, 1]))
    pos_idx = int(np.where(classes == 1)[0][0]) if 1 in classes else 1
    return np.asarray(prob[:, pos_idx], dtype=np.float64)


def _evaluate(y: Sequence[int], probs: Sequence[float]) -> Dict[str, float]:
    metrics = _metrics_at_threshold(y, probs)
    return {"auc": _binary_auc(y, probs), **metrics}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels = _load_labels(DATASET_ROOT / "ann.txt")
    rows: List[Dict[str, Any]] = []
    per_video: List[Dict[str, Any]] = []

    for fold_idx, fold_dir in enumerate(_fold_dirs(), start=1):
        artefacts = _load_json(fold_dir / "classification" / "artefacts.json")
        old_ckpt = Path(artefacts["feature_extractor_config"]["params"]["texture_pretrain_ckpt"])
        wrapper, frame_head, _ = _fit_fast_head(old_ckpt, old_ckpt.parent / "manifests" / "train.csv")
        train_subjects, x_train, y_train = _train_manifest_features(wrapper, frame_head, old_ckpt)
        test_subjects, x_test, y_test = _test_detector_features(fold_dir, artefacts, wrapper, frame_head, labels)

        models = {
            "mean_only_logreg": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
            "distribution_logreg": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
            "distribution_rf": RandomForestClassifier(
                n_estimators=300,
                max_depth=3,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            ),
        }
        train_inputs = {
            "mean_only_logreg": x_train[:, [0]],
            "distribution_logreg": x_train,
            "distribution_rf": x_train,
        }
        test_inputs = {
            "mean_only_logreg": x_test[:, [0]],
            "distribution_logreg": x_test,
            "distribution_rf": x_test,
        }
        for name, model in models.items():
            model.fit(train_inputs[name], y_train)
            probs = _positive_probs(model, test_inputs[name])
            metrics = _evaluate(y_test, probs)
            rows.append({"fold": fold_idx, "model": name, "n": int(y_test.size), **metrics})
            for subject, y, p in zip(test_subjects, y_test.tolist(), probs.tolist()):
                per_video.append({"fold": fold_idx, "model": name, "subject": subject, "label": y, "prob": p})
        print(f"fold {fold_idx} done: train={len(train_subjects)}, test={len(test_subjects)}")
        del wrapper, frame_head
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    summary: List[Dict[str, Any]] = []
    for name in sorted({r["model"] for r in rows}):
        model_rows = [r for r in rows if r["model"] == name]
        video_rows = [r for r in per_video if r["model"] == name]
        y_pool = [int(r["label"]) for r in video_rows]
        p_pool = [float(r["prob"]) for r in video_rows]
        pooled = _evaluate(y_pool, p_pool)
        summary.append(
            {
                "model": name,
                "pooled_auc": pooled["auc"],
                "pooled_accuracy": pooled["accuracy"],
                "pooled_sensitivity": pooled["sensitivity"],
                "pooled_specificity": pooled["specificity"],
                "mean_fold_auc": mean(float(r["auc"]) for r in model_rows),
                "std_fold_auc": pstdev(float(r["auc"]) for r in model_rows),
                "mean_fold_accuracy": mean(float(r["accuracy"]) for r in model_rows),
                "mean_fold_sensitivity": mean(float(r["sensitivity"]) for r in model_rows),
                "mean_fold_specificity": mean(float(r["specificity"]) for r in model_rows),
            }
        )
    summary.sort(key=lambda r: (r["pooled_accuracy"], r["pooled_sensitivity"], r["pooled_specificity"]), reverse=True)

    for path, data in [
        (OUT_ROOT / "fold_metrics.csv", rows),
        (OUT_ROOT / "per_video_predictions.csv", per_video),
        (OUT_ROOT / "summary.csv", summary),
    ]:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Texture Distribution Meta Experiment",
        "",
        "| Model | Pooled AUC | Mean Fold AUC | Acc@0.5 | Sens@0.5 | Spec@0.5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['model']} | {_pct(row['pooled_auc'])} | "
            f"{_pct(row['mean_fold_auc'])} ± {_pct(row['std_fold_auc'])} | "
            f"{_pct(row['pooled_accuracy'])} | {_pct(row['pooled_sensitivity'])} | "
            f"{_pct(row['pooled_specificity'])} |"
        )
    (OUT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote: {OUT_ROOT}")


if __name__ == "__main__":
    main()
