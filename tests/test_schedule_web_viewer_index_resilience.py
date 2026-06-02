import json
from pathlib import Path

from tools.schedule_web_viewer.app import (
    ExperimentIndex,
    aggregate_preview_dicts,
    classification_summary_metrics,
)


def _write_metadata(exp_path: Path, name: str) -> None:
    exp_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": {"name": name, "pipeline": []},
        "dataset": {"split": {"method": "holdout"}},
    }
    (exp_path / "metadata.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_refresh_skips_broken_experiment_without_crashing(tmp_path, monkeypatch):
    results_root = tmp_path / "results"
    bad_exp = results_root / "exp_bad"
    good_exp = results_root / "exp_good"
    _write_metadata(bad_exp, "exp_bad")
    _write_metadata(good_exp, "exp_good")

    def _fake_has_segmentation_visuals(exp_path: Path) -> bool:
        if exp_path.name == "exp_bad":
            raise OSError("simulated broken path")
        return False

    monkeypatch.setattr(
        ExperimentIndex,
        "_has_segmentation_visuals",
        staticmethod(_fake_has_segmentation_visuals),
    )

    index = ExperimentIndex(results_root)

    assert "exp_good" in index.entries
    assert index.entries["exp_good"]["name"] == "exp_good"


def test_classification_preview_derives_sensitivity_and_specificity(tmp_path):
    exp_path = tmp_path / "exp_negative_fold"
    _write_metadata(exp_path, "exp_negative_fold")
    summary_dir = exp_path / "classification"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "summary.json").write_text(
        json.dumps(
            {
                "accuracy": 1.0,
                "recall_positive": 0.0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "tn": 1,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = classification_summary_metrics(exp_path)

    assert summary["recall_positive"] is None
    assert summary["sensitivity"] is None
    assert summary["specificity"] == 1.0


def test_aggregate_preview_dicts_uses_population_standard_deviation():
    aggregate = aggregate_preview_dicts(
        [
            {"accuracy": 0.0},
            {"accuracy": 2.0},
        ]
    )

    assert aggregate["accuracy"] == 1.0
    assert aggregate["accuracy_std"] == 1.0


def test_loso_aggregate_preview_uses_combined_confusion_rates(tmp_path):
    results_root = tmp_path / "results"
    schedule = results_root / "schedule"
    neg_fold = schedule / "model_loso_neg"
    pos_fold = schedule / "model_loso_pos"

    for exp_path, subject in [(neg_fold, "neg"), (pos_fold, "pos")]:
        exp_path.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at": f"2026-01-01T00:00:0{1 if subject == 'neg' else 2}Z",
            "experiment": {"name": "model", "pipeline": []},
            "dataset": {"split": {"method": "loso", "subject": subject}},
        }
        (exp_path / "metadata.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for exp_path, summary, predictions in [
        (
            neg_fold,
            {"accuracy": 1.0, "recall_positive": 0.0, "tp": 0, "fp": 0, "fn": 0, "tn": 1},
            [{"label_true": 0, "label_pred": 0, "prob_positive": 0.2, "subject_id": "neg", "entity_id": "D"}],
        ),
        (
            pos_fold,
            {"accuracy": 1.0, "recall_positive": 1.0, "tp": 1, "fp": 0, "fn": 0, "tn": 0},
            [{"label_true": 1, "label_pred": 1, "prob_positive": 0.8, "subject_id": "pos", "entity_id": "D"}],
        ),
    ]:
        cls_dir = exp_path / "classification"
        cls_dir.mkdir(parents=True, exist_ok=True)
        (cls_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (cls_dir / "predictions.json").write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    index = ExperimentIndex(results_root)
    aggregate = next(entry for entry in index.list_entries() if entry.get("is_loso"))
    cls_preview = aggregate["preview"]["classification"]

    assert cls_preview["recall_positive"] == 1.0
    assert cls_preview["sensitivity"] == 1.0
    assert cls_preview["specificity"] == 1.0
