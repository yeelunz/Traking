from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tracking.classification.engine import run_deferred_feature_importance_jobs


def _find_jobs(root: Path, pattern: str) -> list[str]:
    if root.is_file() and root.name == "feature_importance_job.pkl":
        return [str(root)]
    return sorted(str(path) for path in root.glob(pattern) if path.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run deferred classification feature-importance jobs."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Schedule result folder, experiment folder, or a feature_importance_job.pkl file.",
    )
    parser.add_argument(
        "--pattern",
        default="**/classification/feature_importance_job.pkl",
        help="Glob pattern used when root is a directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes.",
    )
    args = parser.parse_args()

    jobs = _find_jobs(args.root, args.pattern)
    print(f"[DeferredFI] jobs={len(jobs)} workers={max(1, int(args.workers or 1))}")
    results = run_deferred_feature_importance_jobs(
        jobs,
        max_workers=max(1, int(args.workers or 1)),
        logger=print,
    )
    ok = sum(1 for result in results if result.get("ok"))
    print(f"[DeferredFI] ok={ok}/{len(results)}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
