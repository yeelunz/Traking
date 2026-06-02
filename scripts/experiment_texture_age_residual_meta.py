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
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment_texture_distribution_meta import (
    DATASET_ROOT,
    FEATURE_NAMES,
    OUT_ROOT as DISTRIBUTION_OUT_ROOT,
    RESULTS_ROOT,
    _merge_grouped,
    _positive_probs,
    _prob_distribution_features,
    _read_manifest_grouped,
)
from experiment_soft_ratio_frame_selection_fast import (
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


OUT_ROOT = DISTRIBUTION_OUT_ROOT.parent / "texture_age_residual_meta_20260523"
AGE_RE = re.compile(r"(?:^|_)(\d{2,3})(?:yo|y|Y)(?:_|$)", re.IGNORECASE)


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _subject_age(subject: str) -> float:
    match = AGE_RE.search(subject)
    if match is None:
        return float("nan")
    return float(match.group(1))


def _train_features(
    wrapper: Any,
    head: Any,
    old_ckpt: Path,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    grouped = _merge_grouped(
        _read_manifest_grouped(old_ckpt.parent / "manifests" / "train.csv"),
        _read_manifest_grouped(old_ckpt.parent / "manifests" / "val.csv"),
    )
    subjects: List[str] = []
    labels: List[int] = []
    ages: List[float] = []
    rows: List[List[float]] = []
    for subject, payload in sorted(grouped.items()):
        arrays = [arr for p in payload.get("paths", []) if (arr := _image_to_chw(p)) is not None]
        x = _embed_arrays(wrapper, arrays)
        probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
        feat = _prob_distribution_features(probs)
        subjects.append(subject)
        labels.append(int(payload["label"]))
        ages.append(_subject_age(subject))
        rows.append([float(feat[k]) for k in FEATURE_NAMES])
    return (
        subjects,
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(ages, dtype=np.float64),
    )


def _test_features(
    fold_dir: Path,
    artefacts: Dict[str, Any],
    wrapper: Any,
    head: Any,
    labels_map: Dict[str, int],
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    subjects: List[str] = []
    labels: List[int] = []
    ages: List[float] = []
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
        ages.append(_subject_age(subject))
        rows.append([float(feat[k]) for k in FEATURE_NAMES])
    return (
        subjects,
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(ages, dtype=np.float64),
    )


def _impute_age(train_age: np.ndarray, test_age: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fallback = float(np.nanmedian(train_age[np.isfinite(train_age)])) if np.any(np.isfinite(train_age)) else 65.0
    train = np.where(np.isfinite(train_age), train_age, fallback)
    test = np.where(np.isfinite(test_age), test_age, fallback)
    return train.reshape(-1, 1), test.reshape(-1, 1)


def _control_baseline_residual(
    x_train: np.ndarray,
    y_train: np.ndarray,
    age_train: np.ndarray,
    x_test: np.ndarray,
    age_test: np.ndarray,
    feature_col: int,
) -> Tuple[np.ndarray, np.ndarray]:
    train_age, test_age = _impute_age(age_train, age_test)
    controls = y_train == 0
    if int(np.sum(controls)) >= 2:
        reg = LinearRegression()
        reg.fit(train_age[controls], x_train[controls, feature_col])
        train_expected = reg.predict(train_age)
        test_expected = reg.predict(test_age)
    elif int(np.sum(controls)) == 1:
        baseline = float(x_train[controls, feature_col][0])
        train_expected = np.full((x_train.shape[0],), baseline, dtype=np.float64)
        test_expected = np.full((x_test.shape[0],), baseline, dtype=np.float64)
    else:
        baseline = float(np.mean(x_train[:, feature_col])) if x_train.shape[0] else 0.0
        train_expected = np.full((x_train.shape[0],), baseline, dtype=np.float64)
        test_expected = np.full((x_test.shape[0],), baseline, dtype=np.float64)
    return x_train[:, feature_col] - train_expected, x_test[:, feature_col] - test_expected


def _make_inputs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    age_train: np.ndarray,
    x_test: np.ndarray,
    age_test: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    age_tr, age_te = _impute_age(age_train, age_test)
    mean_res_tr, mean_res_te = _control_baseline_residual(x_train, y_train, age_train, x_test, age_test, 0)
    weighted_res_tr, weighted_res_te = _control_baseline_residual(x_train, y_train, age_train, x_test, age_test, 1)
    residual_dist_train = x_train.copy()
    residual_dist_test = x_test.copy()
    residual_dist_train[:, 0] = mean_res_tr
    residual_dist_test[:, 0] = mean_res_te
    residual_dist_train[:, 1] = weighted_res_tr
    residual_dist_test[:, 1] = weighted_res_te
    return {
        "mean_only_logreg": (x_train[:, [0]], x_test[:, [0]]),
        "mean_plus_age_logreg": (np.hstack([x_train[:, [0]], age_tr]), np.hstack([x_test[:, [0]], age_te])),
        "mean_residual_logreg": (mean_res_tr.reshape(-1, 1), mean_res_te.reshape(-1, 1)),
        "mean_residual_plus_age_logreg": (
            np.hstack([mean_res_tr.reshape(-1, 1), age_tr]),
            np.hstack([mean_res_te.reshape(-1, 1), age_te]),
        ),
        "distribution_logreg": (x_train, x_test),
        "distribution_plus_age_logreg": (np.hstack([x_train, age_tr]), np.hstack([x_test, age_te])),
        "distribution_residual_logreg": (residual_dist_train, residual_dist_test),
        "distribution_residual_plus_age_logreg": (
            np.hstack([residual_dist_train, age_tr]),
            np.hstack([residual_dist_test, age_te]),
        ),
    }


def _evaluate(y: Sequence[int], probs: Sequence[float]) -> Dict[str, float]:
    return {"auc": _binary_auc(y, probs), **_metrics_at_threshold(y, probs)}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels = _load_labels(DATASET_ROOT / "ann.txt")
    rows: List[Dict[str, Any]] = []
    per_video: List[Dict[str, Any]] = []

    for fold_idx, fold_dir in enumerate(_fold_dirs(), start=1):
        artefacts = _load_json(fold_dir / "classification" / "artefacts.json")
        old_ckpt = Path(artefacts["feature_extractor_config"]["params"]["texture_pretrain_ckpt"])
        wrapper, frame_head, _ = _fit_fast_head(old_ckpt, old_ckpt.parent / "manifests" / "train.csv")
        train_subjects, x_train, y_train, age_train = _train_features(wrapper, frame_head, old_ckpt)
        test_subjects, x_test, y_test, age_test = _test_features(fold_dir, artefacts, wrapper, frame_head, labels)

        models: Dict[str, Any] = {
            "mean_only_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "mean_plus_age_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "mean_residual_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "mean_residual_plus_age_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "distribution_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "distribution_plus_age_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "distribution_residual_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "distribution_residual_plus_age_logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            "distribution_residual_rf": RandomForestClassifier(
                n_estimators=300,
                max_depth=3,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            ),
        }
        inputs = _make_inputs(x_train, y_train, age_train, x_test, age_test)
        inputs["distribution_residual_rf"] = inputs["distribution_residual_logreg"]

        for name, model in models.items():
            xtr, xte = inputs[name]
            model.fit(xtr, y_train)
            probs = _positive_probs(model, xte)
            metrics = _evaluate(y_test, probs)
            rows.append({"fold": fold_idx, "model": name, "n": int(y_test.size), **metrics})
            for subject, y, p, age in zip(test_subjects, y_test.tolist(), probs.tolist(), age_test.tolist()):
                per_video.append({"fold": fold_idx, "model": name, "subject": subject, "label": y, "age": age, "prob": p})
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
    summary.sort(
        key=lambda r: (r["pooled_accuracy"], r["pooled_sensitivity"], r["pooled_specificity"], r["pooled_auc"]),
        reverse=True,
    )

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
        "# Texture Age Residual Meta Experiment",
        "",
        "Fast proxy: fold-local frame head, subject-level texture distribution, optional age/control-baseline residualization.",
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
