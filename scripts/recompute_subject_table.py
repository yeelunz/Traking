from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List


PREFERRED_SUBJECT_ORDER: List[str] = [
    "Control_83",
    "Control_80",
    "Control_88",
    "Control_92",
    "Control_101",
    "Mild_39",
    "Mild_42",
    "Mild_57",
    "Severe_2",
    "Severe_15",
    "Severe_72",
]

PREFERRED_SUBJECT_ORDER_INDEX: Dict[str, int] = {
    name.casefold(): idx for idx, name in enumerate(PREFERRED_SUBJECT_ORDER)
}


def parse_ann_labels(path: Path) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        subject_id = parts[0].strip()
        try:
            label = int(parts[1])
        except ValueError:
            continue
        labels[subject_id] = 1 if label == 1 else 0
    return labels


def infer_severity(subject_id: str) -> str:
    sid = subject_id.lower()
    if sid.startswith("control"):
        return "control"
    if sid.startswith("mild"):
        return "mild"
    if sid.startswith("severe"):
        return "severe"
    return "other"


def parse_subject_profile(subject_id: str) -> Dict[str, str]:
    tokens = subject_id.split("_")
    side = tokens[1] if len(tokens) >= 2 else ""
    age = ""
    sex = ""
    for token in tokens:
        t = token.lower()
        if t.endswith("yo"):
            age = t[:-2]
        if t.startswith("fem"):
            sex = "female"
        elif t.startswith("male"):
            sex = "male"
    return {
        "side": side,
        "age": age,
        "sex": sex,
    }


def subject_sort_key(subject_id: str) -> tuple[int, int, int, str]:
    match = re.match(r"^(control|mild|severe)(\d+)", subject_id.casefold())
    if match is None:
        return (len(PREFERRED_SUBJECT_ORDER), 99, 10**9, subject_id.casefold())

    group = match.group(1)
    number = int(match.group(2))
    alias = f"{group.capitalize()}_{number}"

    preferred_idx = PREFERRED_SUBJECT_ORDER_INDEX.get(alias.casefold(), len(PREFERRED_SUBJECT_ORDER))
    group_rank = {"control": 0, "mild": 1, "severe": 2}.get(group, 99)
    return (preferred_idx, group_rank, number, subject_id.casefold())


def safe_first(items: Any) -> Dict[str, Any]:
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, dict):
            return first
    return {}


def compute_rows(dataset_root: Path, labels_path: Path, depth_path: Path | None) -> List[Dict[str, Any]]:
    labels = parse_ann_labels(labels_path)

    depth_data: Dict[str, Any] = {}
    if depth_path is not None and depth_path.exists():
        depth_data = json.loads(depth_path.read_text(encoding="utf-8"))
    depth_subjects = depth_data.get("subject_summary", {}) if isinstance(depth_data, dict) else {}

    rows: List[Dict[str, Any]] = []
    for subject_id in sorted(labels, key=subject_sort_key):
        subject_dir = dataset_root / subject_id
        json_path = subject_dir / f"{subject_id}.json"
        if not json_path.exists():
            candidates = sorted(subject_dir.glob("*.json"))
            if not candidates:
                continue
            json_path = candidates[0]

        data = json.loads(json_path.read_text(encoding="utf-8"))
        video = safe_first(data.get("videos"))

        total_frames = int(video.get("total_frames", 0) or 0)
        fps = float(video.get("fps", 0.0) or 0.0)
        duration_sec = (total_frames / fps) if fps > 0 else 0.0

        images = data.get("images")
        annotations = data.get("annotations")
        annotated_frames = len(images) if isinstance(images, list) else 0
        annotation_count = len(annotations) if isinstance(annotations, list) else 0

        severity = infer_severity(subject_id)
        label = int(labels[subject_id])
        condition_from_ann = "diseased" if label == 1 else "healthy"
        expected_label_by_prefix = 0 if severity == "control" else 1 if severity in {"mild", "severe"} else label
        source_consistent = int(label == expected_label_by_prefix)

        profile = parse_subject_profile(subject_id)

        depth_info = depth_subjects.get(subject_id, {}) if isinstance(depth_subjects, dict) else {}
        depth_video = safe_first(depth_info.get("videos"))
        probe_depth_cm = depth_video.get("depth_at_bottom_px")
        px_per_cm = depth_video.get("px_per_cm")
        zero_depth_y_px = depth_video.get("zero_depth_y_px")
        depth_rule = depth_video.get("rule", "")

        rows.append(
            {
                "subject_id": subject_id,
                "label": label,
                "condition": condition_from_ann,
                "severity": severity,
                "side": profile["side"],
                "age": profile["age"],
                "sex": profile["sex"],
                "annotated_frames": annotated_frames,
                "annotation_count": annotation_count,
                "total_frames": total_frames,
                "fps": round(fps, 6),
                "duration_sec": round(duration_sec, 3),
                "probe_depth_cm": round(float(probe_depth_cm), 3) if probe_depth_cm is not None else "",
                "px_per_cm": round(float(px_per_cm), 1) if px_per_cm is not None else "",
                "zero_depth_y_px": round(float(zero_depth_y_px), 1) if zero_depth_y_px is not None else "",
                "depth_rule": str(depth_rule),
                "source_consistent": source_consistent,
            }
        )

    return rows


def write_markdown(rows: List[Dict[str, Any]], output_md: Path) -> None:
    headers = [
        "subject_id",
        "condition",
        "severity",
        "side",
        "age",
        "sex",
        "annotated_frames",
        "total_frames",
        "duration_sec",
        "probe_depth_cm",
        "source_consistent",
    ]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute per-subject dataset table fields.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset root directory containing ann.txt and subject folders.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Path to ann.txt. Defaults to <dataset-root>/ann.txt",
    )
    parser.add_argument(
        "--depth-report",
        type=Path,
        default=None,
        help="Optional depth-scale report JSON to include probe depth fields.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="CSV output path.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        required=True,
        help="Markdown table output path.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    labels_path = args.labels.resolve() if args.labels is not None else (dataset_root / "ann.txt").resolve()
    depth_path = args.depth_report.resolve() if args.depth_report is not None else None

    rows = compute_rows(dataset_root=dataset_root, labels_path=labels_path, depth_path=depth_path)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        fieldnames = list(rows[0].keys())
        with args.output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write_markdown(rows, args.output_md)

    print(f"rows={len(rows)}")
    print(f"csv={args.output_csv}")
    print(f"md={args.output_md}")


if __name__ == "__main__":
    main()
