"""Screen 2-D motion features on GT and out-of-fold detector trajectories.

The ultrasound sequence is a 2-D projection of motion occurring in 3-D space.
This script therefore reports rotation/reflection-invariant features separately
from axis-sensitive features and validates compact feature sets with repeated
stratified cross-validation.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tracking.classification.feature_extractors.v6 import estimate_depth_scale_for_video_no_rules


AXIS_SENSITIVE = {
    "net_dx_cm", "net_dy_cm", "range_x_cm", "range_y_cm", "step_dx_std_cm_s", "step_dy_std_cm_s",
}


def _safe(values: np.ndarray, fn, default: float = 0.0) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(fn(values)) if values.size else float(default)


def _load_labels(dataset_root: Path) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    for raw in (dataset_root / "ann.txt").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        subject, label = raw.split()[:2]
        labels[subject] = int(label)
    return labels


def _video_for_subject(dataset_root: Path, subject: str) -> Path:
    videos = sorted((dataset_root / subject).glob("*.wmv"))
    if not videos:
        raise FileNotFoundError(f"No WMV found for {subject}")
    return videos[0]


def _scale_cm_per_px(video_path: Path) -> float:
    estimate = estimate_depth_scale_for_video_no_rules(str(video_path))
    if estimate is None or not np.isfinite(float(estimate.px_per_cm)) or float(estimate.px_per_cm) <= 0:
        raise RuntimeError(f"Unable to estimate depth scale for {video_path}")
    return 1.0 / float(estimate.px_per_cm)


def _dense_smoothed_trajectory(frame_index: Sequence[int], xy_px: Sequence[Sequence[float]], fps: float) -> Tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(frame_index, dtype=np.float64)
    xy = np.asarray(xy_px, dtype=np.float64)
    order = np.argsort(frames)
    frames, xy = frames[order], xy[order]
    unique, unique_idx = np.unique(frames, return_index=True)
    frames, xy = unique, xy[unique_idx]
    if frames.size < 2:
        return frames, xy
    dense_frames = np.arange(int(frames[0]), int(frames[-1]) + 1, dtype=np.float64)
    dense = np.column_stack([
        PchipInterpolator(frames, xy[:, axis], extrapolate=True)(dense_frames)
        for axis in range(2)
    ])
    if dense.shape[0] >= 7:
        window = min(21, dense.shape[0] if dense.shape[0] % 2 == 1 else dense.shape[0] - 1)
        if window >= 5:
            dense = savgol_filter(dense, window_length=window, polyorder=min(3, window - 2), axis=0, mode="interp")
    return dense_frames / max(float(fps), 1e-9), dense


def _trajectory_features(time_s: np.ndarray, xy_cm: np.ndarray) -> Dict[str, float]:
    if xy_cm.shape[0] < 3:
        return {}
    dt = np.diff(time_s)
    dt = np.maximum(dt, 1e-9)
    delta = np.diff(xy_cm, axis=0)
    velocity = delta / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    path = float(np.sum(np.linalg.norm(delta, axis=1)))
    net_vec = xy_cm[-1] - xy_cm[0]
    net = float(np.linalg.norm(net_vec))

    centered = xy_cm - np.mean(xy_cm, axis=0, keepdims=True)
    eigvals = np.maximum(np.linalg.eigvalsh(np.cov(centered.T)), 0.0)
    minor_sd, major_sd = float(np.sqrt(eigvals[0])), float(np.sqrt(eigvals[1]))
    radius = np.linalg.norm(centered, axis=1)

    accel_vec = np.diff(velocity, axis=0) / np.maximum((dt[:-1] + dt[1:]) / 2.0, 1e-9)[:, None]
    accel = np.linalg.norm(accel_vec, axis=1)
    jerk = np.linalg.norm(np.diff(accel_vec, axis=0), axis=1) if accel_vec.shape[0] > 1 else np.zeros(0)

    if velocity.shape[0] > 1:
        v1, v2 = velocity[:-1], velocity[1:]
        denom = np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9)
        cos_turn = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
        turn = np.arccos(cos_turn)
        reversal_ratio = float(np.mean(cos_turn < 0.0))
    else:
        turn, reversal_ratio = np.zeros(0), 0.0

    speed_mean = _safe(speed, np.mean)
    still_ratio = float(np.mean(speed <= max(0.1 * speed_mean, 1e-9))) if speed.size else 0.0
    burst_ratio = float(np.mean(speed >= _safe(speed, lambda a: np.percentile(a, 90)))) if speed.size else 0.0
    loop_area = 0.5 * abs(float(np.sum(xy_cm[:-1, 0] * xy_cm[1:, 1] - xy_cm[1:, 0] * xy_cm[:-1, 1])))

    return {
        "net_displacement_cm": net,
        "path_length_cm": path,
        "motion_efficiency": net / max(path, 1e-9),
        "tortuosity": path / max(net, 1e-9),
        "range_major_cm": 2.0 * major_sd,
        "range_minor_cm": 2.0 * minor_sd,
        "pca_minor_ratio": minor_sd / max(major_sd, 1e-9),
        "radius_std_cm": _safe(radius, np.std),
        "radial_range_cm": _safe(radius, np.ptp),
        "loop_area_cm2": loop_area,
        "speed_mean_cm_s": speed_mean,
        "speed_std_cm_s": _safe(speed, np.std),
        "speed_median_cm_s": _safe(speed, np.median),
        "speed_p90_cm_s": _safe(speed, lambda a: np.percentile(a, 90)),
        "speed_iqr_cm_s": _safe(speed, lambda a: np.percentile(a, 75) - np.percentile(a, 25)),
        "still_ratio": still_ratio,
        "burst_ratio": burst_ratio,
        "accel_mean_cm_s2": _safe(accel, np.mean),
        "accel_std_cm_s2": _safe(accel, np.std),
        "accel_p90_cm_s2": _safe(accel, lambda a: np.percentile(a, 90)),
        "jerk_mean_cm_s3": _safe(jerk, np.mean),
        "jerk_p90_cm_s3": _safe(jerk, lambda a: np.percentile(a, 90)),
        "turn_mean_rad": _safe(turn, np.mean),
        "turn_std_rad": _safe(turn, np.std),
        "turn_p90_rad": _safe(turn, lambda a: np.percentile(a, 90)),
        "reversal_ratio": reversal_ratio,
        "net_dx_cm": float(net_vec[0]),
        "net_dy_cm": float(net_vec[1]),
        "range_x_cm": float(np.ptp(xy_cm[:, 0])),
        "range_y_cm": float(np.ptp(xy_cm[:, 1])),
        "step_dx_std_cm_s": float(np.std(velocity[:, 0])),
        "step_dy_std_cm_s": float(np.std(velocity[:, 1])),
    }


def _load_gt_rows(dataset_root: Path, labels: Dict[str, int]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for subject, label in sorted(labels.items()):
        video = _video_for_subject(dataset_root, subject)
        data = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
        image_frame = {int(i["id"]): int(i["frame_index"]) for i in data.get("images", [])}
        frames, xy = [], []
        for ann in data.get("annotations", []):
            frame = image_frame.get(int(ann.get("image_id", -1)))
            meta = ann.get("metadata") or {}
            centroid = meta.get("centroid")
            if frame is None or not isinstance(centroid, list) or len(centroid) != 2:
                bbox = ann.get("bbox") or []
                if frame is None or len(bbox) != 4:
                    continue
                centroid = [float(bbox[0]) + float(bbox[2]) / 2.0, float(bbox[1]) + float(bbox[3]) / 2.0]
            frames.append(frame)
            xy.append(centroid)
        fps = float((data.get("videos") or [{}])[0].get("fps", 30.0) or 30.0)
        time_s, dense_xy = _dense_smoothed_trajectory(frames, xy, fps)
        feat = _trajectory_features(time_s, dense_xy * _scale_cm_per_px(video))
        rows.append({"subject": subject, "label": label, **feat})
    return rows


def _load_oof_detector_rows(dataset_root: Path, labels: Dict[str, int], result_root: Path) -> List[Dict[str, float]]:
    rows_by_subject: Dict[str, Dict[str, float]] = {}
    folders = sorted(result_root.glob("*_tabx_rf_kfold_*"))
    for folder in folders:
        prediction_root = folder / "test" / "detection" / "predictions_by_video"
        if not prediction_root.exists():
            continue
        for subject_dir in sorted(p for p in prediction_root.iterdir() if p.is_dir()):
            subject = subject_dir.name
            if subject not in labels or subject in rows_by_subject:
                continue
            files = sorted(subject_dir.glob("*.json"))
            if not files:
                continue
            preds = json.loads(files[0].read_text(encoding="utf-8"))
            frames, xy = [], []
            for pred in preds:
                bbox = pred.get("bbox") or []
                if len(bbox) != 4:
                    continue
                frames.append(int(pred["frame_index"]))
                xy.append([float(bbox[0]) + float(bbox[2]) / 2.0, float(bbox[1]) + float(bbox[3]) / 2.0])
            video = _video_for_subject(dataset_root, subject)
            gt = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
            fps = float((gt.get("videos") or [{}])[0].get("fps", 30.0) or 30.0)
            time_s, dense_xy = _dense_smoothed_trajectory(frames, xy, fps)
            feat = _trajectory_features(time_s, dense_xy * _scale_cm_per_px(video))
            rows_by_subject[subject] = {"subject": subject, "label": labels[subject], **feat}
    return [rows_by_subject[s] for s in sorted(rows_by_subject)]


def _matrix(rows: Sequence[Dict[str, float]], names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray([[float(row.get(name, 0.0)) for name in names] for row in rows], dtype=np.float64)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    return X, y


def _evaluate_subset(rows: Sequence[Dict[str, float]], names: Sequence[str], repeats: int = 30) -> Dict[str, float]:
    X, y = _matrix(rows, names)
    aucs, accs, baccs = [], [], []
    for seed in range(repeats):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1000 + seed)
        for train_idx, test_idx in cv.split(X, y):
            model = make_pipeline(RobustScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=4000))
            model.fit(X[train_idx], y[train_idx])
            prob = model.predict_proba(X[test_idx])[:, 1]
            pred = (prob >= 0.5).astype(int)
            if len(np.unique(y[test_idx])) == 2:
                aucs.append(float(roc_auc_score(y[test_idx], prob)))
            accs.append(float(accuracy_score(y[test_idx], pred)))
            baccs.append(float(balanced_accuracy_score(y[test_idx], pred)))
    return {
        "n_features": len(names),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "accuracy_mean": float(np.mean(accs)),
        "balanced_accuracy_mean": float(np.mean(baccs)),
    }


def _rank_univariate(rows: Sequence[Dict[str, float]], names: Sequence[str]) -> List[Dict[str, float]]:
    X, y = _matrix(rows, names)
    ranked: List[Dict[str, float]] = []
    for idx, name in enumerate(names):
        values = X[:, idx]
        try:
            raw_auc = float(roc_auc_score(y, values))
        except ValueError:
            raw_auc = 0.5
        cv = _evaluate_subset(rows, [name], repeats=20)
        ranked.append({
            "feature": name,
            "projection_invariant": name not in AXIS_SENSITIVE,
            "raw_auc_oriented": max(raw_auc, 1.0 - raw_auc),
            "cv_auc_mean": cv["auc_mean"],
            "cv_auc_std": cv["auc_std"],
            "cv_balanced_accuracy_mean": cv["balanced_accuracy_mean"],
        })
    return sorted(ranked, key=lambda row: (-float(row["cv_auc_mean"]), -float(row["raw_auc_oriented"])))


def _write_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_source(source: str, rows: Sequence[Dict[str, float]], out_dir: Path) -> Dict:
    names = [k for k in rows[0] if k not in {"subject", "label"}]
    ranked = _rank_univariate(rows, names)
    robust = [name for name in names if name not in AXIS_SENSITIVE]
    top_robust = [str(row["feature"]) for row in ranked if bool(row["projection_invariant"])][:5]
    sets = {
        "current_tabx_motion": ["step_dy_std_cm_s", "net_displacement_cm", "motion_efficiency", "range_y_cm", "pca_minor_ratio"],
        "vx_motion_summary": ["speed_mean_cm_s", "motion_efficiency"],
        "top5_projection_invariant": top_robust,
        "all_projection_invariant": robust,
        "all_candidates": names,
    }
    subset_rows = []
    for label, subset in sets.items():
        metrics = _evaluate_subset(rows, subset)
        subset_rows.append({"subset": label, "features": "|".join(subset), **metrics})
    _write_csv(out_dir / f"{source}_features.csv", rows)
    _write_csv(out_dir / f"{source}_univariate.csv", ranked)
    _write_csv(out_dir / f"{source}_subsets.csv", subset_rows)
    return {"source": source, "n_subjects": len(rows), "ranked": ranked, "subsets": subset_rows}


def _screen_tabx_variants(
    gt_rows: Sequence[Dict[str, float]],
    oof_rows: Sequence[Dict[str, float]],
    out_dir: Path,
) -> List[Dict]:
    base = ["step_dy_std_cm_s", "net_displacement_cm", "motion_efficiency", "range_y_cm", "pca_minor_ratio"]
    all_names = [k for k in gt_rows[0] if k not in {"subject", "label"}]
    variants: List[Tuple[str, List[str]]] = [("baseline_current_tabx", base)]
    for feature in base:
        variants.append((f"remove__{feature}", [name for name in base if name != feature]))
    for feature in all_names:
        if feature not in base:
            variants.append((f"add__{feature}", [*base, feature]))
    promising = ["path_length_cm", "reversal_ratio", "turn_std_rad", "accel_std_cm_s2"]
    for count in (2, 3):
        for additions in itertools.combinations(promising, count):
            variants.append((f"add_combo__{'__'.join(additions)}", [*base, *additions]))

    rows: List[Dict] = []
    for variant, features in variants:
        gt = _evaluate_subset(gt_rows, features, repeats=20)
        oof = _evaluate_subset(oof_rows, features, repeats=20)
        rows.append({
            "variant": variant,
            "features": "|".join(features),
            "n_features": len(features),
            "gt_auc": gt["auc_mean"],
            "gt_balanced_accuracy": gt["balanced_accuracy_mean"],
            "oof_auc": oof["auc_mean"],
            "oof_balanced_accuracy": oof["balanced_accuracy_mean"],
            "consensus_auc": min(gt["auc_mean"], oof["auc_mean"]),
        })
    rows.sort(key=lambda row: (-float(row["consensus_auc"]), -float(row["oof_auc"])))
    _write_csv(out_dir / "tabx_incremental_variants.csv", rows)
    return rows


def _write_report(path: Path, reports: Sequence[Dict]) -> None:
    lines = [
        "# Motion Feature Screening",
        "",
        "The sequence is a 2-D ultrasound projection of motion occurring in 3-D space.",
        "Projection-invariant candidates are prioritized. Metrics use repeated subject-level stratified 5-fold CV.",
        "",
    ]
    for report in reports:
        if "variants" in report:
            lines.extend(["## TabX incremental variants", "", "### Best additions/removals", ""])
            lines.append("| Variant | N | GT AUC | OOF detector AUC | Consensus AUC |")
            lines.append("|---|---:|---:|---:|---:|")
            for row in report["variants"][:15]:
                lines.append(
                    f"| {row['variant']} | {row['n_features']} | {row['gt_auc']:.3f} | "
                    f"{row['oof_auc']:.3f} | {row['consensus_auc']:.3f} |"
                )
            lines.append("")
            continue
        lines.extend([f"## {report['source']}", "", f"Subjects: {report['n_subjects']}", "", "### Top univariate features", ""])
        lines.append("| Feature | Projection invariant | CV AUC | Balanced accuracy |")
        lines.append("|---|---:|---:|---:|")
        for row in report["ranked"][:12]:
            lines.append(
                f"| {row['feature']} | {row['projection_invariant']} | "
                f"{row['cv_auc_mean']:.3f} +/- {row['cv_auc_std']:.3f} | {row['cv_balanced_accuracy_mean']:.3f} |"
            )
        lines.extend(["", "### Feature sets", "", "| Set | N | CV AUC | Balanced accuracy | Features |", "|---|---:|---:|---:|---|"])
        for row in report["subsets"]:
            lines.append(
                f"| {row['subset']} | {row['n_features']} | {row['auc_mean']:.3f} +/- {row['auc_std']:.3f} | "
                f"{row['balanced_accuracy_mean']:.3f} | {row['features']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/jp_all_20260522")
    parser.add_argument("--result-root", default="results/2026-05-25_17-09-20_schedule_29exp")
    parser.add_argument("--out-dir", default="analysis/motion_feature_screening_20260531")
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    out_dir = Path(args.out_dir).resolve()
    labels = _load_labels(dataset_root)
    gt_rows = _load_gt_rows(dataset_root, labels)
    oof_rows = _load_oof_detector_rows(dataset_root, labels, Path(args.result_root).resolve())
    reports = [_evaluate_source("gt", gt_rows, out_dir)]
    if oof_rows:
        reports.append(_evaluate_source("oof_detector", oof_rows, out_dir))
        variants = _screen_tabx_variants(gt_rows, oof_rows, out_dir)
        reports.append({"source": "tabx_incremental_variants", "n_subjects": len(oof_rows), "variants": variants})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(out_dir / "report.md", reports)
    print(f"Wrote {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
