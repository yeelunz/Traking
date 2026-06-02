from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_BASE = Path(r"c:\Users\User\Desktop\code\Traking\dataset\merged_extend_control_japan_plus_diseased_japan_20260420")
DEFAULT_STUDENTS = Path(r"c:\Users\User\Desktop\code\Traking\dataset\實驗室學生")
DEFAULT_OUTPUT = Path(r"c:\Users\User\Desktop\code\Traking\dataset\merged_extend_control_japan_plus_diseased_japan_20260420_plus_students_20260427")


def parse_ann(path: Path) -> Tuple[str, Dict[str, int], List[str]]:
    header = "# Subject labels: 1=diseased (CTS), 0=healthy"
    mapping: Dict[str, int] = {}
    raw_lines: List[str] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            raw_lines.append(line)
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                if "Subject labels" in stripped:
                    header = stripped
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            sid = parts[0].strip()
            try:
                label = int(parts[1])
            except ValueError:
                continue
            mapping[sid] = 1 if label == 1 else 0
    return header, mapping, raw_lines


def find_student_subjects(students_root: Path) -> List[str]:
    subjects: List[str] = []
    for json_path in sorted(students_root.glob("*.json")):
        sid = json_path.stem.strip()
        if not sid:
            continue
        subjects.append(sid)
    return subjects


def copy_student_subject(*, students_root: Path, output_root: Path, subject_id: str) -> Tuple[bool, str]:
    src_json = students_root / f"{subject_id}.json"
    src_wmv = students_root / f"{subject_id}.wmv"

    if not src_json.exists():
        return False, f"missing json: {src_json.name}"
    if not src_wmv.exists():
        return False, f"missing wmv: {src_wmv.name}"

    src_mask_dir_candidates = [
        students_root / subject_id,
        students_root / "seg_masks" / subject_id,
    ]
    src_mask_dir = None
    for candidate in src_mask_dir_candidates:
        if candidate.exists() and candidate.is_dir():
            src_mask_dir = candidate
            break

    dst_subject_dir = output_root / subject_id
    dst_seg_subject_dir = dst_subject_dir / "seg_masks" / subject_id

    dst_subject_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_json, dst_subject_dir / src_json.name)
    shutil.copy2(src_wmv, dst_subject_dir / src_wmv.name)
    (dst_subject_dir / "labels.txt").write_text("median_nerve\n", encoding="utf-8")

    if src_mask_dir is not None:
        dst_seg_subject_dir.mkdir(parents=True, exist_ok=True)
        copied_masks = 0
        for mask_path in sorted(src_mask_dir.glob("*.png")):
            shutil.copy2(mask_path, dst_seg_subject_dir / mask_path.name)
            copied_masks += 1
        if copied_masks == 0:
            return True, "ok (no mask png files found in source mask dir)"
        return True, f"ok (copied {copied_masks} masks)"

    return True, "ok (no source mask dir found)"


def write_ann(path: Path, header: str, mapping: Dict[str, int]) -> None:
    lines = [header]
    for sid in sorted(mapping.keys(), key=lambda x: x.casefold()):
        lines.append(f"{sid} {int(mapping[sid])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge student control dataset into base dataset layout.")
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--students-root", type=Path, default=DEFAULT_STUDENTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true", help="Delete output-root first if it already exists.")
    args = parser.parse_args()

    base_root = args.base_root.resolve()
    students_root = args.students_root.resolve()
    output_root = args.output_root.resolve()

    if not base_root.exists():
        raise FileNotFoundError(f"base root not found: {base_root}")
    if not students_root.exists():
        raise FileNotFoundError(f"students root not found: {students_root}")

    if output_root.exists() and args.overwrite:
        shutil.rmtree(output_root)

    if not output_root.exists():
        shutil.copytree(base_root, output_root)

    ann_header, ann_map, _ = parse_ann(output_root / "ann.txt")

    subjects = find_student_subjects(students_root)
    added: List[str] = []
    skipped: List[Tuple[str, str]] = []

    for sid in subjects:
        ok, msg = copy_student_subject(students_root=students_root, output_root=output_root, subject_id=sid)
        if not ok:
            skipped.append((sid, msg))
            continue
        if sid not in ann_map:
            ann_map[sid] = 0
            added.append(sid)

    write_ann(output_root / "ann.txt", ann_header, ann_map)

    print(f"output_root={output_root}")
    print(f"student_subject_json_count={len(subjects)}")
    print(f"added_to_ann={len(added)}")
    if added:
        print("added_subjects=" + ",".join(added))
    if skipped:
        print(f"skipped={len(skipped)}")
        for sid, reason in skipped:
            print(f"skip {sid}: {reason}")


if __name__ == "__main__":
    main()
