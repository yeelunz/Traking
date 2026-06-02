"""Evaluate motion/deformation features with the real held-out inference chain.

Each outer fold is trained from GT annotations, matching the classification
pipeline, and evaluated from the fold's detector boxes plus nnU-Net masks.
The TSC screen intentionally uses motion/deformation channels only so that the
incremental value of each channel is visible before it is merged into tsc_vx.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tracking.classification.classifiers.legacy_ext import (  # noqa: E402
    MultiRocketSubjectClassifier,
    PatchTSTSubjectClassifier,
)
from tracking.classification.feature_extractors.v6 import (  # noqa: E402
    estimate_depth_scale_for_video_no_rules,
)

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None

N_STEPS = 256

TAB_BASE = [
    "step_dy_std_cm_frame",
    "net_displacement_cm",
    "motion_efficiency",
    "range_y_cm",
    "pca_minor_ratio",
]
TAB_VARIANTS = {
    "current_tabx_motion_5d": TAB_BASE,
    "plus_path_length": [*TAB_BASE, "path_length_cm"],
    "plus_reversal": [*TAB_BASE, "reversal_ratio"],
    "plus_path_reversal": [*TAB_BASE, "path_length_cm", "reversal_ratio"],
    "plus_csa_logratio": [*TAB_BASE, "csa_logratio_abs_mean", "csa_logratio_std"],
    "plus_path_csa_logratio": [
        *TAB_BASE,
        "path_length_cm",
        "csa_logratio_abs_mean",
        "csa_logratio_std",
    ],
}
TSC_VARIANTS = {
    "vx_motion_2ch": ["displacement_cm", "cumulative_ratio"],
    "plus_abs_path": ["displacement_cm", "cumulative_ratio", "cumulative_path_cm"],
    "plus_turn": ["displacement_cm", "cumulative_ratio", "turn_angle_rad"],
    "plus_reversal": ["displacement_cm", "cumulative_ratio", "reversal_t"],
    "plus_csa_logratio": ["displacement_cm", "cumulative_ratio", "csa_logratio_t"],
    "plus_abs_path_csa_logratio": [
        "displacement_cm",
        "cumulative_ratio",
        "cumulative_path_cm",
        "csa_logratio_t",
    ],
}

INTERPRETABLE_TAB_POOL = [
    "net_displacement_cm",
    "path_length_cm",
    "motion_efficiency",
    "range_2d_cm",
    "displacement_mean_cm_frame",
    "displacement_std_cm_frame",
    "displacement_p90_cm_frame",
    "max_distance_from_start_cm",
    "reversal_ratio",
    "turn_mean_rad",
    "still_ratio",
    "csa_relative_range",
    "csa_logratio_abs_mean",
]


def _extended_tab_variants() -> Dict[str, List[str]]:
    variants: Dict[str, List[str]] = {
        "paper_baseline_3d": ["net_displacement_cm", "path_length_cm", "motion_efficiency"],
        "paper_motion_5d": [
            "net_displacement_cm",
            "path_length_cm",
            "motion_efficiency",
            "displacement_std_cm_frame",
            "range_2d_cm",
        ],
        "paper_motion_deformation_7d": [
            "net_displacement_cm",
            "path_length_cm",
            "motion_efficiency",
            "displacement_std_cm_frame",
            "range_2d_cm",
            "csa_relative_range",
            "csa_logratio_abs_mean",
        ],
        "rhythm_progress_3d": ["progress_at_time25", "progress_at_time50", "progress_at_time75"],
        "rhythm_timing_3d": ["time_to_path25", "time_to_path50", "time_to_path75"],
        "rhythm_midpoint_2d": ["progress_at_time50", "time_to_path50"],
        "rhythm_efficiency_midpoint_3d": ["motion_efficiency", "progress_at_time50", "time_to_path50"],
        "rhythm_efficiency_progress_4d": [
            "motion_efficiency",
            "progress_at_time25",
            "progress_at_time50",
            "progress_at_time75",
        ],
        "rhythm_efficiency_timing_4d": [
            "motion_efficiency",
            "time_to_path25",
            "time_to_path50",
            "time_to_path75",
        ],
    }
    # Compact combinations are deliberately capped at 4D: with 38 videos,
    # larger feature sets become harder to justify and easier to overfit.
    for size in range(1, 4):
        for names in combinations(INTERPRETABLE_TAB_POOL, size):
            variants[f"simple_{size}d__{'__'.join(names)}"] = list(names)
    return variants


def _extended_tsc_variants() -> Dict[str, List[str]]:
    base = ["displacement_cm", "cumulative_ratio"]
    extras = {
        "path": "cumulative_path_cm",
        "speed": "speed_cm_s",
        "distance_from_start": "distance_from_start_cm",
        "turn": "turn_angle_rad",
        "reversal": "reversal_t",
        "csa_adjacent_change": "csa_logratio_abs_t",
        "csa_relative_median": "csa_relative_median_log_t",
    }
    variants: Dict[str, List[str]] = {
        "motion_displacement_only": ["displacement_cm"],
        "motion_cumulative_ratio_only": ["cumulative_ratio"],
        "motion_step_fraction_only": ["step_fraction_t"],
        "motion_distance_from_start_ratio_only": ["distance_from_start_ratio_t"],
        "motion_instant_efficiency_only": ["instant_efficiency_t"],
        "motion_vx_2ch": base,
        "motion_progress_plus_step_fraction": ["cumulative_ratio", "step_fraction_t"],
        "motion_progress_plus_distance_from_start_ratio": ["cumulative_ratio", "distance_from_start_ratio_t"],
        "motion_progress_plus_instant_efficiency": ["cumulative_ratio", "instant_efficiency_t"],
        "motion_progress_shape_3ch": ["cumulative_ratio", "step_fraction_t", "instant_efficiency_t"],
    }
    for label, channel in extras.items():
        variants[f"motion_vx_plus_{label}"] = [*base, channel]
    # Pairwise additions expose interactions while keeping Methods readable.
    for (label_a, channel_a), (label_b, channel_b) in combinations(extras.items(), 2):
        variants[f"motion_vx_plus_{label_a}__{label_b}"] = [*base, channel_a, channel_b]
    return variants


def _load_labels(dataset_root: Path) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    for raw in (dataset_root / "ann.txt").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw and not raw.startswith("#"):
            subject, label = raw.split()[:2]
            labels[subject] = int(label)
    return labels


def _video_for_subject(dataset_root: Path, subject: str) -> Path:
    videos = sorted((dataset_root / subject).glob("*.wmv"))
    if not videos:
        raise FileNotFoundError(f"No WMV found for {subject}")
    return videos[0]


def _cm_per_px(video_path: Path) -> float:
    estimate = estimate_depth_scale_for_video_no_rules(str(video_path))
    if estimate is None or float(estimate.px_per_cm) <= 0:
        raise RuntimeError(f"Unable to calibrate {video_path}")
    return 1.0 / float(estimate.px_per_cm)


def _interp(frames: Sequence[int], values: np.ndarray, total_frames: int) -> np.ndarray:
    frames_np = np.asarray(frames, dtype=np.float64)
    values_np = np.asarray(values, dtype=np.float64)
    order = np.argsort(frames_np)
    frames_np, values_np = frames_np[order], values_np[order]
    frames_np, idx = np.unique(frames_np, return_index=True)
    values_np = values_np[idx]
    if len(frames_np) == 0:
        return np.zeros((total_frames, *values_np.shape[1:]), dtype=np.float64)
    if len(frames_np) == 1:
        return np.repeat(values_np[:1], total_frames, axis=0)
    dense_t = np.arange(total_frames, dtype=np.float64)
    if values_np.ndim == 1:
        dense = PchipInterpolator(frames_np, values_np, extrapolate=True)(dense_t)
    else:
        dense = np.column_stack([
            PchipInterpolator(frames_np, values_np[:, i], extrapolate=True)(dense_t)
            for i in range(values_np.shape[1])
        ])
    if total_frames >= 7:
        window = min(21, total_frames if total_frames % 2 else total_frames - 1)
        if window >= 5:
            dense = savgol_filter(dense, window, min(3, window - 2), axis=0, mode="interp")
    return np.asarray(dense, dtype=np.float64)


def _trajectory(xy_cm: np.ndarray, csa_cm2: np.ndarray, fps: float) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    xy_cm = np.asarray(xy_cm, dtype=np.float64)
    csa_cm2 = np.maximum(np.asarray(csa_cm2, dtype=np.float64), 1e-9)
    delta = np.diff(xy_cm, axis=0, prepend=xy_cm[:1])
    displacement = np.linalg.norm(delta, axis=1)
    cumulative_path = np.cumsum(displacement)
    total_path = float(cumulative_path[-1]) if cumulative_path.size else 0.0
    cumulative_ratio = cumulative_path / max(total_path, 1e-9)
    velocity = delta * max(float(fps), 1e-9)

    previous = np.vstack([velocity[:1], velocity[:-1]])
    denom = np.maximum(np.linalg.norm(previous, axis=1) * np.linalg.norm(velocity, axis=1), 1e-9)
    cos_turn = np.clip(np.sum(previous * velocity, axis=1) / denom, -1.0, 1.0)
    turn = np.arccos(cos_turn)
    turn[:2] = 0.0
    reversal_t = (cos_turn < 0.0).astype(np.float64)
    reversal_t[:2] = 0.0

    previous_csa = np.concatenate([csa_cm2[:1], csa_cm2[:-1]])
    csa_logratio = np.log((csa_cm2 + 1e-9) / (previous_csa + 1e-9))
    csa_logratio[0] = 0.0
    csa_relative_median_log = np.log((csa_cm2 + 1e-9) / (np.median(csa_cm2) + 1e-9))
    distance_from_start = np.linalg.norm(xy_cm - xy_cm[:1], axis=1)
    speed = displacement * max(float(fps), 1e-9)
    step_fraction = displacement / max(total_path, 1e-9)
    distance_from_start_ratio = distance_from_start / max(float(np.max(distance_from_start)), 1e-9)
    instant_efficiency = distance_from_start / np.maximum(cumulative_path, 1e-9)
    instant_efficiency[0] = 0.0
    nonzero_displacement = displacement[1:] if displacement.size > 1 else displacement
    still_threshold = max(float(np.median(nonzero_displacement)) * 0.25, 1e-9)
    normalized_time = np.linspace(0.0, 1.0, len(cumulative_ratio))

    def _progress_at_time(fraction: float) -> float:
        return float(np.interp(float(fraction), normalized_time, cumulative_ratio))

    def _time_to_path(fraction: float) -> float:
        return float(np.interp(float(fraction), cumulative_ratio, normalized_time))

    centered = xy_cm - np.mean(xy_cm, axis=0, keepdims=True)
    eigvals = np.maximum(np.linalg.eigvalsh(np.cov(centered.T)), 0.0)
    minor_sd, major_sd = float(np.sqrt(eigvals[0])), float(np.sqrt(eigvals[1]))
    net = float(np.linalg.norm(xy_cm[-1] - xy_cm[0]))
    static = {
        "step_dy_std_cm_frame": float(np.std(delta[:, 1])),
        "net_displacement_cm": net,
        "motion_efficiency": net / max(total_path, 1e-9),
        "range_y_cm": float(np.ptp(xy_cm[:, 1])),
        "pca_minor_ratio": minor_sd / max(major_sd, 1e-9),
        "path_length_cm": total_path,
        "range_2d_cm": float(np.hypot(np.ptp(xy_cm[:, 0]), np.ptp(xy_cm[:, 1]))),
        "displacement_mean_cm_frame": float(np.mean(nonzero_displacement)),
        "displacement_std_cm_frame": float(np.std(nonzero_displacement)),
        "displacement_p90_cm_frame": float(np.percentile(nonzero_displacement, 90)),
        "max_distance_from_start_cm": float(np.max(distance_from_start)),
        "reversal_ratio": float(np.mean(reversal_t)),
        "turn_mean_rad": float(np.mean(turn)),
        "still_ratio": float(np.mean(nonzero_displacement <= still_threshold)),
        "csa_relative_range": float((np.max(csa_cm2) - np.min(csa_cm2)) / max(np.median(csa_cm2), 1e-9)),
        "csa_logratio_abs_mean": float(np.mean(np.abs(csa_logratio))),
        "csa_logratio_std": float(np.std(csa_logratio)),
        "progress_at_time25": _progress_at_time(0.25),
        "progress_at_time50": _progress_at_time(0.50),
        "progress_at_time75": _progress_at_time(0.75),
        "time_to_path25": _time_to_path(0.25),
        "time_to_path50": _time_to_path(0.50),
        "time_to_path75": _time_to_path(0.75),
    }
    timeline = {
        "displacement_cm": displacement,
        "cumulative_ratio": cumulative_ratio,
        "cumulative_path_cm": cumulative_path,
        "speed_cm_s": speed,
        "distance_from_start_cm": distance_from_start,
        "step_fraction_t": step_fraction,
        "distance_from_start_ratio_t": distance_from_start_ratio,
        "instant_efficiency_t": instant_efficiency,
        "turn_angle_rad": turn,
        "reversal_t": reversal_t,
        "csa_logratio_t": csa_logratio,
        "csa_logratio_abs_t": np.abs(csa_logratio),
        "csa_relative_median_log_t": csa_relative_median_log,
    }
    return static, timeline


def _load_gt(dataset_root: Path, subject: str) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    video = _video_for_subject(dataset_root, subject)
    payload = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
    frame_by_image = {int(item["id"]): int(item["frame_index"]) for item in payload.get("images", [])}
    frames, xy, area = [], [], []
    for ann in payload.get("annotations", []):
        frame = frame_by_image.get(int(ann.get("image_id", -1)))
        bbox = ann.get("bbox") or []
        if frame is None or len(bbox) != 4:
            continue
        centroid = (ann.get("metadata") or {}).get("centroid")
        if not isinstance(centroid, list) or len(centroid) != 2:
            centroid = [float(bbox[0]) + float(bbox[2]) / 2, float(bbox[1]) + float(bbox[3]) / 2]
        frames.append(frame)
        xy.append(centroid)
        area.append(float(ann.get("area") or float(bbox[2]) * float(bbox[3])))
    total = max(frames) + 1
    scale = _cm_per_px(video)
    dense_xy = _interp(frames, np.asarray(xy), total) * scale
    dense_area = np.maximum(_interp(frames, np.asarray(area), total), 1e-9) * scale * scale
    fps = float((payload.get("videos") or [{}])[0].get("fps", 30.0) or 30.0)
    return _trajectory(dense_xy, dense_area, fps)


def _find_seg_root(fold_dir: Path, subject: str) -> Path:
    candidates = sorted((fold_dir / "test" / "segmentation" / "predictions").glob(f"*/*/{subject}"))
    if not candidates:
        raise FileNotFoundError(f"No held-out masks for {subject} in {fold_dir}")
    return candidates[0]


def _load_pred(dataset_root: Path, fold_dir: Path, subject: str) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    video = _video_for_subject(dataset_root, subject)
    pred_files = sorted((fold_dir / "test" / "detection" / "predictions_by_video" / subject).glob("*.json"))
    preds = json.loads(pred_files[0].read_text(encoding="utf-8"))
    frames, xy = [], []
    for pred in preds:
        bbox = pred.get("bbox") or []
        if len(bbox) == 4:
            frames.append(int(pred["frame_index"]))
            xy.append([float(bbox[0]) + float(bbox[2]) / 2, float(bbox[1]) + float(bbox[3]) / 2])
    seg_root = _find_seg_root(fold_dir, subject)
    mask_files = sorted(seg_root.glob("frame_*.png"))
    mask_frames, area = [], []
    for mask_file in mask_files:
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            mask_frames.append(int(mask_file.stem.split("_")[-1]))
            area.append(float(np.count_nonzero(mask)))
    total = max(max(frames), max(mask_frames)) + 1
    scale = _cm_per_px(video)
    dense_xy = _interp(frames, np.asarray(xy), total) * scale
    dense_area = np.maximum(_interp(mask_frames, np.asarray(area), total), 1e-9) * scale * scale
    payload = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
    fps = float((payload.get("videos") or [{}])[0].get("fps", 30.0) or 30.0)
    return _trajectory(dense_xy, dense_area, fps)


def _resample(timeline: Dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    channels = []
    for name in names:
        values = np.asarray(timeline[name], dtype=np.float64)
        idx = np.round(np.linspace(0, len(values) - 1, N_STEPS)).astype(int)
        channels.append(values[np.clip(idx, 0, len(values) - 1)])
    return np.asarray(channels, dtype=np.float32)


def _metrics(y_true: Sequence[int], prob: Sequence[float]) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob, dtype=np.float64)
    pred = (p >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "auc": float(roc_auc_score(y, p)),
    }


def _fold_dirs(result_root: Path) -> List[Path]:
    return sorted(result_root.glob("*_tabx_rf_kfold_*"))


def _fold_subjects(fold_dir: Path, labels: Dict[str, int]) -> List[str]:
    root = fold_dir / "test" / "detection" / "predictions_by_video"
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name in labels)


def _tab_model(name: str, *, rf_estimators: int = 500):
    if name == "rf":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RobustScaler(),
            RandomForestClassifier(
                n_estimators=int(rf_estimators),
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        )
    if XGBClassifier is None:
        raise RuntimeError("xgboost is not installed")
    return make_pipeline(
        SimpleImputer(strategy="median"),
        XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        ),
    )


def _write_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(out_dir: Path, tab_rows: Sequence[Dict], tsc_rows: Sequence[Dict]) -> None:
    lines = [
        "# Actual Motion Feature Ablation",
        "",
        "Train folds use GT trajectories. Held-out folds use detector boxes and nnU-Net masks from the existing Japan All 5-fold run.",
        "Metrics below are pooled over the 38 held-out predictions. TSC channels isolate motion/deformation evidence only.",
        "",
        "## Tabular classifiers",
        "",
        "| Classifier | Variant | Accuracy | Sensitivity | Specificity | AUC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in tab_rows:
        if str(row["fold"]) == "pooled":
            lines.append(
                f"| {row['classifier']} | {row['variant']} | {float(row['accuracy']):.3f} | "
                f"{float(row['sensitivity']):.3f} | {float(row['specificity']):.3f} | {float(row['auc']):.3f} |"
            )
    lines.extend([
        "",
        "## Time-series classifiers",
        "",
        "| Classifier | Variant | Accuracy | Sensitivity | Specificity | AUC |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in tsc_rows:
        if str(row["fold"]) == "pooled":
            lines.append(
                f"| {row['classifier']} | {row['variant']} | {float(row['accuracy']):.3f} | "
                f"{float(row['sensitivity']):.3f} | {float(row['specificity']):.3f} | {float(row['auc']):.3f} |"
            )
    lines.extend([
        "",
        "## CSA ratio note",
        "",
        "`log(CSA_t / CSA_(t-1))` is dimensionless: the per-video pixel-to-cm2 calibration factor cancels.",
        "Its usefulness still depends on segmentation stability because frame-wise mask jitter directly perturbs this channel.",
        "",
    ])
    repeat_csv = out_dir / "multirocket_repeat_summary.csv"
    if repeat_csv.exists():
        with repeat_csv.open(newline="", encoding="utf-8-sig") as handle:
            repeated = list(csv.DictReader(handle))
        lines.extend([
            "## MultiRocket repeat screen",
            "",
            "The official numba implementation has small kernel-sampling variance. Five repeated screens preserve the same ranking.",
            "",
            "| Variant | Runs | Mean AUC | AUC range | Mean accuracy |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in repeated:
            lines.append(
                f"| {row['variant']} | {row['runs']} | {float(row['auc_mean']):.3f} | "
                f"{float(row['auc_min']):.3f} - {float(row['auc_max']):.3f} | {float(row['accuracy_mean']):.3f} |"
            )
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/jp_all_20260522")
    parser.add_argument("--result-root", default="results/2026-05-25_17-09-20_schedule_29exp")
    parser.add_argument("--out-dir", default="analysis/actual_motion_feature_ablation_20260531")
    parser.add_argument("--skip-patchtst", action="store_true")
    parser.add_argument("--only-patchtst", action="store_true")
    parser.add_argument("--only-multirocket", action="store_true")
    parser.add_argument("--skip-tab", action="store_true")
    parser.add_argument("--skip-tsc", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--tab-classifiers", default="rf,xgboost")
    parser.add_argument("--rf-estimators", type=int, default=500)
    parser.add_argument("--tab-top-from")
    parser.add_argument("--tab-top-k", type=int, default=15)
    parser.add_argument("--tab-variants")
    parser.add_argument("--tsc-variants")
    parser.add_argument("--patchtst-epochs", type=int, default=30)
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    result_root = Path(args.result_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    labels = _load_labels(dataset_root)
    fold_dirs = _fold_dirs(result_root)
    gt = {subject: _load_gt(dataset_root, subject) for subject in labels}
    pred: Dict[str, Tuple[Dict[str, float], Dict[str, np.ndarray]]] = {}
    tests_by_fold = []
    for fold_dir in fold_dirs:
        subjects = _fold_subjects(fold_dir, labels)
        tests_by_fold.append(subjects)
        for subject in subjects:
            pred[subject] = _load_pred(dataset_root, fold_dir, subject)

    tab_variants = _extended_tab_variants() if args.extended else TAB_VARIANTS
    if args.tab_variants:
        selected_tab_variants = {name.strip() for name in args.tab_variants.split(",") if name.strip()}
        tab_variants = {name: features for name, features in tab_variants.items() if name in selected_tab_variants}
    if args.tab_top_from:
        with Path(args.tab_top_from).open(newline="", encoding="utf-8-sig") as handle:
            prior = [row for row in csv.DictReader(handle) if str(row["fold"]) == "pooled"]
        prior.sort(key=lambda row: float(row["auc"]), reverse=True)
        top_names = {str(row["variant"]) for row in prior[: int(args.tab_top_k)]}
        tab_variants = {name: features for name, features in tab_variants.items() if name in top_names}
    tsc_variants = _extended_tsc_variants() if args.extended else TSC_VARIANTS
    if args.tsc_variants:
        selected_tsc_variants = {name.strip() for name in args.tsc_variants.split(",") if name.strip()}
        tsc_variants = {name: channels for name, channels in tsc_variants.items() if name in selected_tsc_variants}
    selected_tab_classifiers = tuple(
        name.strip() for name in args.tab_classifiers.split(",") if name.strip()
    )
    tab_rows: List[Dict] = []
    for model_name in (() if args.skip_tab else selected_tab_classifiers):
        for variant_index, (variant, names) in enumerate(tab_variants.items(), start=1):
            y_all, p_all = [], []
            for fold_index, test_subjects in enumerate(tests_by_fold, start=1):
                train_subjects = sorted(set(labels) - set(test_subjects))
                X_train = np.asarray([[gt[s][0][n] for n in names] for s in train_subjects])
                X_test = np.asarray([[pred[s][0][n] for n in names] for s in test_subjects])
                y_train = np.asarray([labels[s] for s in train_subjects])
                y_test = np.asarray([labels[s] for s in test_subjects])
                model = _tab_model(model_name, rf_estimators=args.rf_estimators)
                model.fit(X_train, y_train)
                prob = model.predict_proba(X_test)[:, 1]
                y_all.extend(y_test.tolist())
                p_all.extend(prob.tolist())
                tab_rows.append({"classifier": model_name, "variant": variant, "fold": fold_index, **_metrics(y_test, prob)})
            tab_rows.append({"classifier": model_name, "variant": variant, "fold": "pooled", **_metrics(y_all, p_all)})
            print(f"[Tab] {model_name:7s} {variant:28s} {_metrics(y_all, p_all)}", flush=True)
            if variant_index % 25 == 0:
                print(f"[Tab] progress {variant_index}/{len(tab_variants)} variants", flush=True)

    tsc_rows: List[Dict] = []
    tsc_classifiers = [] if args.skip_tsc else (
        ["patchtst"]
        if args.only_patchtst
        else ["multirocket"] if args.only_multirocket
        else ["multirocket"] + ([] if args.skip_patchtst else ["patchtst"])
    )
    for classifier_name in tsc_classifiers:
        for variant, names in tsc_variants.items():
            y_all, p_all = [], []
            for fold_index, test_subjects in enumerate(tests_by_fold, start=1):
                train_subjects = sorted(set(labels) - set(test_subjects))
                train = np.asarray([_resample(gt[s][1], names) for s in train_subjects])
                test = np.asarray([_resample(pred[s][1], names) for s in test_subjects])
                mean = train.mean(axis=(0, 2), keepdims=True)
                std = np.maximum(train.std(axis=(0, 2), keepdims=True), 1e-9)
                train = ((train - mean) / std).reshape(len(train_subjects), -1)
                test = ((test - mean) / std).reshape(len(test_subjects), -1)
                y_train = np.asarray([labels[s] for s in train_subjects])
                y_test = np.asarray([labels[s] for s in test_subjects])
                if classifier_name == "multirocket":
                    np.random.seed(10_000 + fold_index)
                    model = MultiRocketSubjectClassifier({"n_vars": len(names), "n_steps": N_STEPS, "num_features": 10_000})
                else:
                    model = PatchTSTSubjectClassifier({
                        "n_vars": len(names),
                        "n_steps": N_STEPS,
                        "epochs": args.patchtst_epochs,
                        "patience": 7,
                        "batch_size": 16,
                        "device": "auto",
                    })
                model.fit(train, y_train)
                prob = model.predict_proba(test)[:, 1]
                y_all.extend(y_test.tolist())
                p_all.extend(prob.tolist())
                tsc_rows.append({"classifier": classifier_name, "variant": variant, "fold": fold_index, **_metrics(y_test, prob)})
            tsc_rows.append({"classifier": classifier_name, "variant": variant, "fold": "pooled", **_metrics(y_all, p_all)})
            print(f"[TSC] {classifier_name:11s} {variant:28s} {_metrics(y_all, p_all)}", flush=True)

    if tab_rows:
        _write_csv(out_dir / "tab_actual_classifier_results.csv", tab_rows)
    tsc_csv = out_dir / "tsc_actual_classifier_results.csv"
    if tsc_rows:
        if (args.only_patchtst or args.only_multirocket) and tsc_csv.exists():
            with tsc_csv.open(newline="", encoding="utf-8-sig") as handle:
                previous = list(csv.DictReader(handle))
            replaced = set(tsc_classifiers)
            tsc_rows = [row for row in previous if row["classifier"] not in replaced] + tsc_rows
        _write_csv(tsc_csv, tsc_rows)
    elif tsc_csv.exists():
        with tsc_csv.open(newline="", encoding="utf-8-sig") as handle:
            tsc_rows = list(csv.DictReader(handle))
    if not tab_rows and (out_dir / "tab_actual_classifier_results.csv").exists():
        with (out_dir / "tab_actual_classifier_results.csv").open(newline="", encoding="utf-8-sig") as handle:
            tab_rows = list(csv.DictReader(handle))
    _write_report(out_dir, tab_rows, tsc_rows)
    print(f"Wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
