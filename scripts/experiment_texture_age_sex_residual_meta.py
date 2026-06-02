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


OUT_ROOT = DISTRIBUTION_OUT_ROOT.parent / "texture_age_sex_residual_meta_20260523"
AGE_RE = re.compile(r"(?:^|_)(\d{2,3})(?:yo|y|Y)(?:_|$)", re.IGNORECASE)


def _fold_dirs() -> List[Path]:
    return sorted(RESULTS_ROOT.glob("*tabx_rf_kfold_*"))


def _subject_age(subject: str) -> float:
    match = AGE_RE.search(subject)
    if match is None:
        return float("nan")
    return float(match.group(1))


def _subject_sex(subject: str) -> float:
    text = str(subject).lower()
    # female must be checked before male because "female" contains "male".
    if "female" in text or "femal" in text:
        return 1.0
    if "male" in text:
        return 0.0
    first = str(subject).split("_", 1)[0].upper()
    if first.startswith("F"):
        return 1.0
    if first.startswith("M"):
        return 0.0
    return float("nan")


def _train_features(
    wrapper: Any,
    head: Any,
    old_ckpt: Path,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grouped = _merge_grouped(
        _read_manifest_grouped(old_ckpt.parent / "manifests" / "train.csv"),
        _read_manifest_grouped(old_ckpt.parent / "manifests" / "val.csv"),
    )
    subjects: List[str] = []
    labels: List[int] = []
    ages: List[float] = []
    sexes: List[float] = []
    rows: List[List[float]] = []
    for subject, payload in sorted(grouped.items()):
        arrays = [arr for p in payload.get("paths", []) if (arr := _image_to_chw(p)) is not None]
        x = _embed_arrays(wrapper, arrays)
        probs = head.predict_proba(x)[:, 1] if x.shape[0] else np.zeros((0,), dtype=np.float64)
        feat = _prob_distribution_features(probs)
        subjects.append(subject)
        labels.append(int(payload["label"]))
        ages.append(_subject_age(subject))
        sexes.append(_subject_sex(subject))
        rows.append([float(feat[k]) for k in FEATURE_NAMES])
    return (
        subjects,
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(ages, dtype=np.float64),
        np.asarray(sexes, dtype=np.float64),
    )


def _test_features(
    fold_dir: Path,
    artefacts: Dict[str, Any],
    wrapper: Any,
    head: Any,
    labels_map: Dict[str, int],
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subjects: List[str] = []
    labels: List[int] = []
    ages: List[float] = []
    sexes: List[float] = []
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
        sexes.append(_subject_sex(subject))
        rows.append([float(feat[k]) for k in FEATURE_NAMES])
    return (
        subjects,
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(ages, dtype=np.float64),
        np.asarray(sexes, dtype=np.float64),
    )


def _impute_covariates(
    age_train: np.ndarray,
    age_test: np.ndarray,
    sex_train: np.ndarray,
    sex_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    age_fallback = float(np.nanmedian(age_train[np.isfinite(age_train)])) if np.any(np.isfinite(age_train)) else 65.0
    sex_fallback = float(np.nanmedian(sex_train[np.isfinite(sex_train)])) if np.any(np.isfinite(sex_train)) else 0.5
    age_tr = np.where(np.isfinite(age_train), age_train, age_fallback).astype(np.float64)
    age_te = np.where(np.isfinite(age_test), age_test, age_fallback).astype(np.float64)
    sex_tr = np.where(np.isfinite(sex_train), sex_train, sex_fallback).astype(np.float64)
    sex_te = np.where(np.isfinite(sex_test), sex_test, sex_fallback).astype(np.float64)
    age_mean = float(age_tr.mean()) if age_tr.size else age_fallback
    age_std = float(age_tr.std()) if age_tr.size else 1.0
    if age_std < 1e-9:
        age_std = 1.0
    return (
        ((age_tr - age_mean) / age_std).reshape(-1, 1),
        ((age_te - age_mean) / age_std).reshape(-1, 1),
        sex_tr.reshape(-1, 1),
        sex_te.reshape(-1, 1),
    )


def _design(age_z: np.ndarray, sex: np.ndarray, mode: str) -> np.ndarray:
    cols = [np.ones((age_z.shape[0], 1), dtype=np.float64)]
    if mode in {"age", "age_sex", "age_sex_interaction"}:
        cols.append(age_z)
    if mode in {"sex", "age_sex", "age_sex_interaction"}:
        cols.append(sex)
    if mode == "age_sex_interaction":
        cols.append(age_z * sex)
    return np.hstack(cols)


def _control_baseline_residual(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    age_train_z: np.ndarray,
    age_test_z: np.ndarray,
    sex_train: np.ndarray,
    sex_test: np.ndarray,
    feature_col: int,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    controls = y_train == 0
    xtr_design = _design(age_train_z, sex_train, mode)
    xte_design = _design(age_test_z, sex_test, mode)
    score = x_train[:, feature_col].astype(np.float64)
    if int(np.sum(controls)) >= max(2, xtr_design.shape[1]):
        try:
            coef, *_ = np.linalg.lstsq(xtr_design[controls], score[controls], rcond=None)
        except Exception:
            coef = np.zeros((xtr_design.shape[1],), dtype=np.float64)
            coef[0] = float(score[controls].mean())
    elif int(np.sum(controls)) > 0:
        coef = np.zeros((xtr_design.shape[1],), dtype=np.float64)
        coef[0] = float(score[controls].mean())
    else:
        coef = np.zeros((xtr_design.shape[1],), dtype=np.float64)
        coef[0] = float(score.mean()) if score.size else 0.0
    return score - xtr_design @ coef, x_test[:, feature_col].astype(np.float64) - xte_design @ coef


def _make_inputs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    age_train: np.ndarray,
    sex_train: np.ndarray,
    x_test: np.ndarray,
    age_test: np.ndarray,
    sex_test: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    age_tr_z, age_te_z, sex_tr, sex_te = _impute_covariates(age_train, age_test, sex_train, sex_test)
    inputs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "mean_only_logreg": (x_train[:, [0]], x_test[:, [0]]),
        "mean_plus_age_logreg": (np.hstack([x_train[:, [0]], age_tr_z]), np.hstack([x_test[:, [0]], age_te_z])),
        "mean_plus_age_sex_logreg": (
            np.hstack([x_train[:, [0]], age_tr_z, sex_tr]),
            np.hstack([x_test[:, [0]], age_te_z, sex_te]),
        ),
    }
    for mode in ["age", "sex", "age_sex", "age_sex_interaction"]:
        res_tr, res_te = _control_baseline_residual(
            x_train,
            y_train,
            x_test,
            age_tr_z,
            age_te_z,
            sex_tr,
            sex_te,
            feature_col=0,
            mode=mode,
        )
        inputs[f"mean_residual_{mode}_logreg"] = (res_tr.reshape(-1, 1), res_te.reshape(-1, 1))
        inputs[f"mean_residual_{mode}_plus_covars_logreg"] = (
            np.hstack([res_tr.reshape(-1, 1), age_tr_z, sex_tr]),
            np.hstack([res_te.reshape(-1, 1), age_te_z, sex_te]),
        )
    inputs["mean_residual_age_sex_plus_covars_rf"] = inputs["mean_residual_age_sex_plus_covars_logreg"]
    return inputs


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
        train_subjects, x_train, y_train, age_train, sex_train = _train_features(wrapper, frame_head, old_ckpt)
        test_subjects, x_test, y_test, age_test, sex_test = _test_features(fold_dir, artefacts, wrapper, frame_head, labels)

        inputs = _make_inputs(x_train, y_train, age_train, sex_train, x_test, age_test, sex_test)
        models: Dict[str, Any] = {
            name: make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            )
            for name in inputs
            if not name.endswith("_rf")
        }
        models["mean_residual_age_sex_plus_covars_rf"] = RandomForestClassifier(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        )

        for name, model in models.items():
            xtr, xte = inputs[name]
            model.fit(xtr, y_train)
            probs = _positive_probs(model, xte)
            metrics = _evaluate(y_test, probs)
            rows.append({"fold": fold_idx, "model": name, "n": int(y_test.size), **metrics})
            for subject, y, p, age, sex in zip(
                test_subjects, y_test.tolist(), probs.tolist(), age_test.tolist(), sex_test.tolist()
            ):
                per_video.append(
                    {"fold": fold_idx, "model": name, "subject": subject, "label": y, "age": age, "sex": sex, "prob": p}
                )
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
        "# Texture Age/Sex Residual Meta Experiment",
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
