from __future__ import annotations
import gc
import os
import json
import time
import hashlib
import copy
import math
import importlib
import shutil
from datetime import datetime
from contextlib import contextmanager
from typing import Dict, Any, List, Callable, Optional, Sequence, Tuple
import random
try:
    from tqdm import tqdm  # type: ignore
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "Failed to import tqdm for tracking.orchestrator.runner. Install tqdm."
    ) from exc

from ..core.registry import PREPROC_REGISTRY, MODEL_REGISTRY, EVAL_REGISTRY
from ..utils.annotations import load_coco_vid
from ..core.interfaces import FramePrediction, SegmentationData
from ..data.dataset_manager import COCOJsonDatasetManager, SimpleDataset
# classification modules
from ..classification.engine import run_deferred_feature_importance_jobs, run_subject_classification
from ..classification.metrics import summarise_classification
from ..segmentation import SegmentationWorkflow
from ..segmentation.metrics import summarise_metrics as summarise_segmentation_metrics
from ..segmentation.utils import compute_mask_stats
from ..segmentation.workflow import _build_prediction_output_dir
# import built-in plugins to populate registries
from ..preproc import clahe  # noqa: F401
from ..preproc import augment  # noqa: F401
from ..eval import evaluator  # noqa: F401
from ..utils.env import capture_env
from ..utils.seed import set_seed
from ..utils.fallback_stats import compute_roi_fallback_stats_from_trace
from ..utils.prediction_interpolation import repair_predictions_for_query_frames
from .pipeline_validator import enforce_or_collect_warnings
import traceback as _tb


_MODEL_MODULE_BY_NAME: Dict[str, str] = {
    "TemplateMatching": "tracking.models.template_matching",
    "CSRT": "tracking.models.csrt",
    "OpticalFlowLK": "tracking.models.optical_flow_lk",
    "FasterRCNN": "tracking.models.faster_rcnn",
    "YOLOv11": "tracking.models.yolov11",
    "RTDETRv2": "tracking.models.rtdetrv2",
    "RT-DETRv2": "tracking.models.rtdetrv2",
    "RTDETR": "tracking.models.rtdetrv2",
    "FASTSpeckle": "tracking.models.fast_speckle",
    "OCSort": "tracking.models.ocsort",
    "StrongSORT": "tracking.models.strongsort",
    "TaMOs": "tracking.models.tamos",
    "MixFormerV2": "tracking.models.mixformerv2",
}


def _ensure_model_registered(model_name: str) -> None:
    if model_name in MODEL_REGISTRY:
        return
    module_path = _MODEL_MODULE_BY_NAME.get(str(model_name))
    if not module_path:
        raise KeyError(f"Unknown model '{model_name}'. No module mapping configured.")
    try:
        importlib.import_module(module_path)
    except Exception as exc:
        raise ImportError(
            f"Failed to import model module '{module_path}' for model '{model_name}'."
        ) from exc
    if model_name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model '{model_name}' was not registered after importing '{module_path}'."
        )


def _load_annotations_for_videos(video_paths: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    annotations: Dict[str, Dict[str, Any]] = {}
    for video_path in video_paths:
        json_path = os.path.splitext(video_path)[0] + ".json"
        if not os.path.exists(json_path):
            continue
        try:
            annotations[video_path] = load_coco_vid(json_path)
        except Exception:
            continue
    return annotations


def _per_video_artifact_dir(root_dir: str, subject_id: Any, video_stem: str) -> str:
    """Build a stable per-video directory while avoiding duplicated path segments."""
    stem = str(video_stem).strip() or "video"
    subj = str(subject_id).strip() if subject_id is not None else ""
    if not subj or subj.casefold() == stem.casefold():
        return os.path.join(root_dir, stem)
    return os.path.join(root_dir, subj, stem)


class PipelineRunner:
    def __init__(
        self,
        config: Dict[str, Any],
        logger: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[str,int,int,Dict[str,Any]], None]] = None,
        detector_reuse_cache: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    ):
        self.cfg = config
        self.seed = int(config.get("seed", 0))
        dataset_cfg = config.get("dataset", {})
        self.dataset_root = dataset_cfg.get("root", ".")
        out_cfg = config.get("output", {}) or {}
        # If output missing or lacks results_root, default to project folder /results
        try:
            proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        except Exception:
            proj_root = os.getcwd()
        self._proj_root = proj_root
        res_root_cfg = out_cfg.get("results_root")
        if res_root_cfg:
            # If user provided a relative path, anchor it to project root to avoid cwd-dependent outputs.
            self.results_root = res_root_cfg if os.path.isabs(res_root_cfg) else os.path.join(proj_root, res_root_cfg)
        else:
            self.results_root = os.path.join(proj_root, "results")
        os.makedirs(self.results_root, exist_ok=True)
        # Persistent detector cache: lives at {proj_root}/results/detector_cache.json
        # This survives across multiple queue runs so already-trained detectors are reused.
        _global_cache_dir = os.path.join(proj_root, "results")
        os.makedirs(_global_cache_dir, exist_ok=True)
        self._persistent_det_cache_file: str = os.path.join(_global_cache_dir, "detector_cache.json")
        self._persistent_seg_cache_file: str = os.path.join(_global_cache_dir, "segmentation_cache.json")
        self._persistent_clf_cache_file: str = os.path.join(_global_cache_dir, "classification_cache.json")
        self._inference_cache_root: str = os.path.join(_global_cache_dir, "inference_cache")
        os.makedirs(self._inference_cache_root, exist_ok=True)
        self._logger = logger
        self._log_file: Optional[str] = None
        self._progress_cb = progress_cb
        self._detector_reuse_cache = detector_reuse_cache if detector_reuse_cache is not None else {}

    # lightweight wrapper to emit progress events
    def _progress(self, stage: str, current: int, total: int, extra: Optional[Dict[str,Any]] = None):
        if self._progress_cb:
            try:
                self._progress_cb(stage, int(current), int(total), extra or {})
            except Exception:
                pass

    def _timestamp_dir(self, name: str) -> str:
        ts = time.strftime("%Y-%m-%d_%H-%M-%S")
        d = os.path.join(self.results_root, f"{ts}_{name}")
        os.makedirs(d, exist_ok=True)
        return d

    @staticmethod
    def _stable_hash_payload(payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _path_fingerprint(path: Any) -> Dict[str, Any]:
        if not path:
            return {"path": None}
        try:
            p = os.path.abspath(str(path))
            st = os.stat(p)
            return {"path": p, "mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size)}
        except Exception:
            return {"path": str(path)}

    @staticmethod
    def _prediction_rows(predictions: Sequence[FramePrediction]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for p in predictions or []:
            row: Dict[str, Any] = {
                "frame_index": int(getattr(p, "frame_index", -1)),
                "bbox": [float(v) for v in getattr(p, "bbox", (0.0, 0.0, 0.0, 0.0))],
                "score": getattr(p, "score", None),
                "bbox_source": str(getattr(p, "bbox_source", "detector") or "detector"),
            }
            conf_val = getattr(p, "confidence", None)
            if conf_val is not None:
                row["confidence"] = float(conf_val)
            components = getattr(p, "confidence_components", None)
            if components:
                row["components"] = {str(k): float(v) for k, v in components.items()}
            if bool(getattr(p, "is_fallback", False)):
                row["fallback"] = True
            rows.append(row)
        return rows

    @staticmethod
    def _predictions_from_rows(rows: Any) -> List[FramePrediction]:
        predictions: List[FramePrediction] = []
        if not isinstance(rows, list):
            return predictions
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                bbox_raw = row.get("bbox", (0.0, 0.0, 0.0, 0.0))
                x, y, w, h = [float(v) for v in bbox_raw]
                pred = FramePrediction(
                    frame_index=int(row.get("frame_index", -1)),
                    bbox=(x, y, w, h),
                    score=(float(row["score"]) if row.get("score") is not None else None),
                    confidence=(float(row["confidence"]) if row.get("confidence") is not None else None),
                    confidence_components=(
                        {str(k): float(v) for k, v in row.get("components", {}).items()}
                        if isinstance(row.get("components"), dict) else None
                    ),
                    is_fallback=bool(row.get("fallback", False)),
                    bbox_source=str(row.get("bbox_source", "detector") or "detector"),
                )
                predictions.append(pred)
            except Exception:
                continue
        return predictions

    def _inference_cache_dir(self, stage: str, key: str) -> str:
        return os.path.join(self._inference_cache_root, str(stage), str(key))

    def _copy_tree_contents(self, src: str, dst: str) -> bool:
        if not os.path.isdir(src):
            return False
        try:
            os.makedirs(dst, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Persistent detector cache helpers
    # ------------------------------------------------------------------
    def _load_persistent_detector_cache(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Load the project-level persistent detector cache from disk.

        Only entries whose checkpoint file still exists on disk are returned.
        Returns an empty dict on any error.
        """
        try:
            if not os.path.exists(self._persistent_det_cache_file):
                return {}
            with open(self._persistent_det_cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            detectors = data.get("detectors", {})
            if not isinstance(detectors, dict):
                return {}
            valid: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for sig_key, model_map in detectors.items():
                if not isinstance(model_map, dict):
                    continue
                valid_models: Dict[str, Dict[str, Any]] = {}
                for model_name, entry in model_map.items():
                    if not isinstance(entry, dict):
                        continue
                    ckpt = entry.get("checkpoint")
                    if ckpt and isinstance(ckpt, str) and os.path.exists(ckpt):
                        valid_models[model_name] = entry
                if valid_models:
                    valid[sig_key] = valid_models
            return valid
        except Exception:
            return {}

    def _save_entry_to_persistent_cache(
        self,
        sig_key: str,
        model_name: str,
        entry: Dict[str, Any],
    ) -> None:
        """Append / update one detector entry in the project-level persistent cache.

        Thread-safety note: this is intentionally best-effort (single-process use).
        Errors are silently swallowed so the training pipeline is never interrupted.
        """
        try:
            existing_data: Dict[str, Any] = {}
            if os.path.exists(self._persistent_det_cache_file):
                try:
                    with open(self._persistent_det_cache_file, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                except Exception:
                    existing_data = {}
            detectors = existing_data.get("detectors", {})
            if not isinstance(detectors, dict):
                detectors = {}
            detectors.setdefault(sig_key, {})[model_name] = entry
            existing_data["detectors"] = detectors
            existing_data["version"] = 1
            existing_data["updated_at"] = datetime.utcnow().isoformat() + "Z"
            with open(self._persistent_det_cache_file, "w", encoding="utf-8") as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # Best-effort; do not break the main pipeline

    # ------------------------------------------------------------------
    # Generic stage cache helpers (segmentation / classification)
    # Schema: {"version": 1, "entries": {<sig_key>: {<model_key>: {"checkpoint": <path>}}}}
    # ------------------------------------------------------------------
    def _load_persistent_stage_cache(self, cache_file: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Load a generic persistent cache keyed by SHA-256 signature.

        Only entries whose "checkpoint" file still exists on disk are returned.
        Returns an empty dict on any error.
        """
        try:
            if not os.path.exists(cache_file):
                return {}
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = data.get("entries", {})
            if not isinstance(entries, dict):
                return {}
            valid: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for sig_key, model_map in entries.items():
                if not isinstance(model_map, dict):
                    continue
                valid_models: Dict[str, Dict[str, Any]] = {}
                for model_key, entry in model_map.items():
                    if not isinstance(entry, dict):
                        continue
                    ckpt = entry.get("checkpoint")
                    if ckpt and isinstance(ckpt, str) and os.path.exists(ckpt):
                        valid_models[model_key] = entry
                if valid_models:
                    valid[sig_key] = valid_models
            return valid
        except Exception:
            return {}

    def _save_to_stage_cache(
        self,
        cache_file: str,
        sig_key: str,
        model_key: str,
        entry: Dict[str, Any],
    ) -> None:
        """Append / update one entry in a generic persistent stage cache file."""
        try:
            existing_data: Dict[str, Any] = {}
            if os.path.exists(cache_file):
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                except Exception:
                    existing_data = {}
            entries = existing_data.get("entries", {})
            if not isinstance(entries, dict):
                entries = {}
            entries.setdefault(sig_key, {})[model_key] = entry
            existing_data["entries"] = entries
            existing_data["version"] = 1
            existing_data["updated_at"] = datetime.utcnow().isoformat() + "Z"
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # Best-effort; do not break the main pipeline

    def _log(self, msg: str, to_console: bool = True):
        # keep file logging always; console logging can be suppressed when tqdm bars are active
        if self._log_file:
            try:
                with open(self._log_file, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            except Exception:
                pass
        if to_console and self._logger:
            try:
                self._logger(msg)
            except Exception:
                pass

    @staticmethod
    def _clear_mutable_container(obj: Any) -> bool:
        clear_fn = getattr(obj, "clear", None)
        if not callable(clear_fn):
            return False
        try:
            clear_fn()
            return True
        except Exception:
            return False

    @staticmethod
    def _release_torch_like_module(obj: Any) -> None:
        if obj is None:
            return
        try:
            eval_fn = getattr(obj, "eval", None)
            if callable(eval_fn):
                eval_fn()
        except Exception:
            pass
        try:
            to_fn = getattr(obj, "to", None)
            if callable(to_fn):
                to_fn("cpu")
        except Exception:
            pass

    def _release_runtime_object(self, obj: Any) -> bool:
        if obj is None:
            return False
        released = False
        release_fn = getattr(obj, "release_resources", None)
        if callable(release_fn):
            try:
                release_fn()
                released = True
            except Exception as exc:
                self._log(
                    f"[Runtime] Warning: release_resources() failed for {type(obj).__name__}: {exc}",
                    to_console=False,
                )
        for attr_name in ("model", "_model", "backbone", "proj"):
            try:
                value = getattr(obj, attr_name, None)
            except Exception:
                continue
            if value is None:
                continue
            self._release_torch_like_module(value)
            try:
                setattr(obj, attr_name, None)
            except Exception:
                pass
            released = True
        return released

    def _release_runtime_caches(self) -> Dict[str, int]:
        released: Dict[str, int] = {}
        try:
            from ..classification.feature_extractors.v5 import clear_moment_pipeline_cache

            released["moment_pipelines"] = int(clear_moment_pipeline_cache() or 0)
        except Exception as exc:
            self._log(f"[Runtime] Warning: failed to clear MOMENT cache: {exc}", to_console=False)
        try:
            from ..classification.feature_extractors.v6 import clear_depth_scale_cache

            released["depth_scale_entries"] = int(clear_depth_scale_cache() or 0)
        except Exception as exc:
            self._log(f"[Runtime] Warning: failed to clear depth-scale cache: {exc}", to_console=False)
        try:
            from ..utils.init_bbox import clear_yolo_model_cache

            released["yolo_models"] = int(clear_yolo_model_cache() or 0)
        except Exception as exc:
            self._log(f"[Runtime] Warning: failed to clear YOLO cache: {exc}", to_console=False)
        return released

    def _flush_runtime_memory(self) -> bool:
        gc.collect()
        try:
            import torch  # type: ignore
        except Exception:
            return False
        if not torch.cuda.is_available():
            return False
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        return True

    def _cleanup_experiment_runtime(
        self,
        *,
        objects: Optional[Sequence[Any]] = None,
        collections: Optional[Sequence[Any]] = None,
        clear_global_caches: bool = True,
    ) -> Dict[str, Any]:
        released_objects = 0
        cleared_collections = 0
        for obj in objects or []:
            if self._release_runtime_object(obj):
                released_objects += 1
        for collection in collections or []:
            if self._clear_mutable_container(collection):
                cleared_collections += 1
        caches = self._release_runtime_caches() if clear_global_caches else {}
        cuda_flushed = self._flush_runtime_memory()
        return {
            "released_objects": released_objects,
            "cleared_collections": cleared_collections,
            "caches": caches,
            "cuda_flushed": cuda_flushed,
        }

    @staticmethod
    def _flag_to_bool(value: Any) -> bool:
        """Parse common bool-like values from YAML/JSON configs."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            v = value.strip().lower()
            if v in {"1", "true", "yes", "y", "on", "enable", "enabled"}:
                return True
            if v in {"0", "false", "no", "n", "off", "disable", "disabled", ""}:
                return False
        return bool(value)

    def _resolve_detection_only_mode(self, exp_cfg: Dict[str, Any]) -> bool:
        """Resolve detection-only mode from experiment-level or global config.

        Supported forms:
        - detection_only: true
        - mode: detection_only
        """
        exp_cfg = exp_cfg or {}
        root_cfg = self.cfg or {}

        if "detection_only" in exp_cfg:
            return self._flag_to_bool(exp_cfg.get("detection_only"))

        exp_mode = str(exp_cfg.get("mode", "")).strip().lower()
        if exp_mode in {"detection_only", "detector_only", "detection-only", "detector-only"}:
            return True

        if "detection_only" in root_cfg:
            return self._flag_to_bool(root_cfg.get("detection_only"))

        root_mode = str(root_cfg.get("mode", "")).strip().lower()
        if root_mode in {"detection_only", "detector_only", "detection-only", "detector-only"}:
            return True

        return False

    def run(self):
        # Validate pipeline design compatibility before any training starts.
        # This catches learnable feature blocks paired with non-differentiable classifiers.
        _warnings = enforce_or_collect_warnings(self.cfg)
        for _msg in _warnings:
            self._log(_msg)
            if self._logger is None:
                try:
                    print(_msg)
                except Exception:
                    pass

        # Only need reproducible dataset splits, not full deterministic ops (which can break CuBLAS).
        set_seed(self.seed, deterministic=False)
        dm = COCOJsonDatasetManager(self.dataset_root)
        total_videos = len(dm.videos)
        annotated_videos = len(dm.ann_by_video)
        missing_ann = list(getattr(dm, "missing_annotations", []) or [])
        self._log(
            f"[Dataset] Videos discovered: {total_videos} | annotated: {annotated_videos} | missing_annotations: {len(missing_ann)}"
        )
        if missing_ann:
            preview_items = []
            base_root = self.dataset_root if isinstance(self.dataset_root, str) and self.dataset_root else None
            for path in missing_ann[:5]:
                try:
                    rel = os.path.relpath(path, base_root) if base_root else path
                except Exception:
                    rel = path
                preview_items.append(rel)
            preview = ", ".join(preview_items)
            more = " …" if len(missing_ann) > 5 else ""
            self._log(f"[Dataset] Missing annotation JSON for: {preview}{more}")
        if annotated_videos == 0:
            self._log("[Dataset] Warning: no annotated videos found; detector training will be skipped.")
        ds_cfg = self.cfg.get("dataset", {})
        split_cfg = (ds_cfg or {}).get("split", {})
        method = split_cfg.get("method", "video_level")
        ratios = split_cfg.get("ratios", [0.8, 0.2])
        k_fold = int(split_cfg.get("k_fold", 1) or 1)
        loso_enabled = str(method).lower() == "loso" or bool(split_cfg.get("loso", False))
        method_key = str(method).strip().lower()
        full_kfold_enabled = (
            not loso_enabled
            and k_fold > 1
            and method_key in {"kfold", "k-fold", "k_fold", "cross_validation", "cv"}
        )
        outer_cv_enabled = bool(loso_enabled or full_kfold_enabled)
        split_method_name = "loso" if loso_enabled else ("kfold" if full_kfold_enabled else method)
        self._log(f"Dataset root: {self.dataset_root}")
        self._log(f"Results root: {self.results_root}")
        def _rel_path(path: str) -> str:
            try:
                base_root = self.dataset_root if isinstance(self.dataset_root, str) and self.dataset_root else None
                return os.path.relpath(path, base_root) if base_root else path
            except Exception:
                return path

        def _dataset_preview(dataset, limit: int = 5) -> List[str]:  # type: ignore[override]
            names: List[str] = []
            try:
                total = len(dataset)  # type: ignore[arg-type]
            except Exception:
                total = 0
            for idx in range(min(total, int(limit))):
                try:
                    item = dataset[idx]
                    if isinstance(item, dict):
                        vp = item.get("video_path")
                    else:
                        vp = getattr(item, "video_path", None)
                    if vp:
                        names.append(_rel_path(vp))
                except Exception:
                    continue
            return names

        def _dataset_subjects(dataset: Any) -> List[str]:
            subjects: set[str] = set()
            try:
                total = len(dataset)
            except Exception:
                total = 0
            for idx in range(int(total)):
                try:
                    item = dataset[idx]
                    vp = item.get("video_path") if isinstance(item, dict) else getattr(item, "video_path", None)
                    if not vp:
                        continue
                    subj = dm.video_subjects.get(vp) or dm._derive_subject(vp)  # type: ignore[attr-defined]
                    if subj:
                        subjects.add(str(subj))
                except Exception:
                    continue
            return sorted(subjects)

        loso_folds: List[Dict[str, Any]] = []
        if loso_enabled:
            # Optional LOSO limiting knobs (useful for smoke tests / debugging)
            # - subjects: only run a subset of subject IDs
            # - max_folds: stop after N folds
            # - max_train_videos / max_test_videos: truncate per-fold video lists
            subj_filter_raw = split_cfg.get("subjects") or split_cfg.get("subject") or split_cfg.get("subject_ids")
            subjects_filter = None
            if isinstance(subj_filter_raw, str) and subj_filter_raw.strip():
                subjects_filter = {subj_filter_raw.strip()}
            elif isinstance(subj_filter_raw, (list, tuple)):
                subjects_filter = {str(s).strip() for s in subj_filter_raw if str(s).strip()}
            try:
                max_folds = int(split_cfg.get("max_folds") or 0)
            except Exception:
                max_folds = 0
            try:
                max_train_videos = int(split_cfg.get("max_train_videos") or 0)
            except Exception:
                max_train_videos = 0
            try:
                max_test_videos = int(split_cfg.get("max_test_videos") or 0)
            except Exception:
                max_test_videos = 0

            for fold in dm.loso():
                subject_id = fold.get("subject")
                if subjects_filter is not None and str(subject_id) not in subjects_filter:
                    continue
                train_videos = list(fold.get("train", []) or [])
                test_videos = list(fold.get("test", []) or [])
                if max_train_videos > 0:
                    train_videos = train_videos[:max_train_videos]
                if max_test_videos > 0:
                    test_videos = test_videos[:max_test_videos]
                train_ds = SimpleDataset(train_videos, dm.ann_by_video)
                test_ds = SimpleDataset(test_videos, dm.ann_by_video)
                loso_folds.append({"subject": subject_id, "train": train_ds, "test": test_ds})
                if max_folds > 0 and len(loso_folds) >= max_folds:
                    break
            self._log(f"LOSO folds prepared: {len(loso_folds)} subjects")
        elif full_kfold_enabled:
            try:
                max_folds = int(split_cfg.get("max_folds") or 0)
            except Exception:
                max_folds = 0
            dm.last_split_method = "subject_level"
            for fold_idx, fold in enumerate(dm.k_fold(k_fold, seed=self.seed)):
                if max_folds > 0 and fold_idx >= max_folds:
                    break
                train_ds = fold.get("train")
                test_ds = fold.get("val")
                if train_ds is None or test_ds is None:
                    continue
                loso_folds.append({"subject": f"kfold-{fold_idx+1:02d}", "train": train_ds, "test": test_ds})
            self._log(f"K-Fold pipeline folds prepared: {len(loso_folds)} folds")
        else:
            # accept [train,test] or [train,val,test]; always map to (train, 0.0, test)
            if isinstance(ratios, list) and len(ratios) == 2:
                train_r, test_r = float(ratios[0]), float(ratios[1])
            elif isinstance(ratios, list) and len(ratios) == 3:
                train_r, test_r = float(ratios[0]), float(ratios[2])
            else:
                train_r, test_r = 0.8, 0.2
            split_tt = dm.split(method=method, seed=self.seed, ratios=(train_r, 0.0, test_r))
            train_ds = split_tt["train"]
            test_ds = split_tt["test"]
            loso_folds.append({"subject": None, "train": train_ds, "test": test_ds})

        def _dataset_info(train_ds: Any, test_ds: Any, subject: Optional[str], fold_idx: int, total_folds: int) -> Dict[str, Any]:
            train_count = len(train_ds)
            test_count = len(test_ds)
            info = {
                "root": self.dataset_root,
                "total_videos": total_videos,
                "annotated_videos": annotated_videos,
                "missing_annotations": len(missing_ann),
                "missing_preview": [_rel_path(p) for p in missing_ann[:5]],
                "split": {
                    "method": split_method_name,
                    "ratios": ratios,
                    "k_fold": k_fold,
                    "fold": fold_idx + 1,
                    "total_folds": total_folds,
                    "subject": subject,
                },
                "train_videos": train_count,
                "test_videos": test_count,
                "train_preview": _dataset_preview(train_ds),
                "test_preview": _dataset_preview(test_ds),
            }
            return info

        if outer_cv_enabled and not loso_folds:
            self._log("[Dataset] No cross-validation folds could be built.")
            return
        if not outer_cv_enabled:
            self._log(
                f"Dataset split created (train/test). Train videos: {len(loso_folds[0]['train'])} | Test videos: {len(loso_folds[0]['test'])}"
            )
            if len(loso_folds[0]["train"]) == 0:
                self._log("[Train] No annotated training videos detected. Training steps will be skipped.")

        # orchestrate experiments (per fold if LOSO)
        folds_total = len(loso_folds)
        detector_reuse_cache: Dict[str, Dict[str, Dict[str, Any]]] = self._detector_reuse_cache

        # --- Persistent detector cache: load from disk and merge into in-memory cache ---
        # This allows cross-run reuse: detectors trained in *previous* runs (including
        # separate program sessions and individual "Run" button clicks) are reused
        # automatically without retraining.
        _disk_cache = self._load_persistent_detector_cache()
        if _disk_cache:
            self._log(
                f"[DetectorCache] Loaded {len(_disk_cache)} signature(s) from persistent cache: {self._persistent_det_cache_file}",
                to_console=True,
            )
            for _sig_key, _model_map in _disk_cache.items():
                if _sig_key not in detector_reuse_cache:
                    detector_reuse_cache[_sig_key] = {}
                for _model_name, _entry in _model_map.items():
                    # In-memory cache takes priority (e.g. just-trained within same run)
                    if _model_name not in detector_reuse_cache[_sig_key]:
                        detector_reuse_cache[_sig_key][_model_name] = _entry

        # --- Load persistent caches for segmentation and classification ---
        _seg_disk_cache = self._load_persistent_stage_cache(self._persistent_seg_cache_file)
        if _seg_disk_cache:
            self._log(
                f"[SegCache] Loaded {len(_seg_disk_cache)} signature(s) from persistent cache: {self._persistent_seg_cache_file}",
                to_console=True,
            )
        _clf_disk_cache = self._load_persistent_stage_cache(self._persistent_clf_cache_file)
        if _clf_disk_cache:
            self._log(
                f"[ClfCache] Loaded {len(_clf_disk_cache)} signature(s) from persistent cache: {self._persistent_clf_cache_file}",
                to_console=True,
            )

        def _detector_signature(
            exp_cfg: Dict[str, Any],
            scheme_key: str,
            train_dataset: Any,
            subject_id: Optional[str],
            fold_index: int,
            val_dataset: Any = None,
        ) -> Dict[str, Any]:
            detector_preprocs: List[Dict[str, Any]] = []
            for step in exp_cfg.get("pipeline", []) or []:
                if step.get("type") != "preproc":
                    continue
                if scheme_key in {"A", "C"}:
                    detector_preprocs.append(
                        {"name": step.get("name"), "params": step.get("params", {})}
                    )

            detector_models: List[Dict[str, Any]] = []
            for step in exp_cfg.get("pipeline", []) or []:
                if step.get("type") != "model":
                    continue
                detector_models.append(
                    {"name": step.get("name"), "params": step.get("params", {})}
                )

            train_videos: List[str] = []
            try:
                train_videos = sorted({train_dataset[i]["video_path"] for i in range(len(train_dataset))})
            except Exception:
                train_videos = []
            val_videos: List[str] = []
            if val_dataset is not None:
                try:
                    val_videos = sorted({val_dataset[i]["video_path"] for i in range(len(val_dataset))})
                except Exception:
                    val_videos = []

            signature_payload = {
                "detector_models": detector_models,
                "detector_preprocs": detector_preprocs,
                "preproc_scheme": scheme_key,
                "dataset_root": self.dataset_root,
                "train_videos": train_videos,
                "val_videos": val_videos,
                "subject": subject_id,
                "fold": fold_index + 1,
            }
            sig_raw = json.dumps(signature_payload, sort_keys=True, ensure_ascii=False)
            sig_key = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()
            return {"key": sig_key, "payload": signature_payload}

        def _segmentation_signature(
            seg_cfg: Dict[str, Any],
            model_name: str,
            global_preprocs: List[Any],
            roi_preprocs: List[Any],
            train_paths: List[str],
            seg_seed: Any,
            preproc_scheme: str,
            subject_id: Optional[str],
            fold_index: int,
        ) -> Dict[str, Any]:
            def _preproc_desc(p: Any) -> str:
                return type(p).__name__
            payload = {
                "seg_config": seg_cfg,
                "model_name": model_name,
                "preproc_scheme": preproc_scheme,
                "global_preprocs": [_preproc_desc(p) for p in (global_preprocs or [])],
                "roi_preprocs": [_preproc_desc(p) for p in (roi_preprocs or [])],
                "dataset_root": self.dataset_root,
                "train_videos": sorted(train_paths),
                "seed": int(seg_seed) if seg_seed is not None else 0,
                "subject": subject_id,
                "fold": fold_index + 1,
            }
            sig_raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            return {"key": hashlib.sha256(sig_raw.encode("utf-8")).hexdigest(), "payload": payload}

        def _classification_signature(
            clf_cfg: Dict[str, Any],
            train_paths: List[str],
            seg_model_name_hint: str,
            subject_id: Optional[str],
            fold_index: int,
            *,
            runtime_preprocessing: Optional[Dict[str, Any]] = None,
            split_name: str = "",
            schema_version: int = 2,
        ) -> Dict[str, Any]:
            payload = {
                "feature_extractor": clf_cfg.get("feature_extractor", {}),
                "classifier": clf_cfg.get("classifier", {}),
                "label_file": clf_cfg.get("label_file"),
                "seg_enabled": bool((clf_cfg.get("segmentation") or {}).get("enabled", True)),
                "seg_model_name": seg_model_name_hint,
                "dataset_root": self.dataset_root,
                "train_videos": sorted(train_paths),
                "subject": subject_id,
                "fold": fold_index + 1,
            }
            if int(schema_version) >= 2:
                payload.update(
                    {
                        "schema": 2,
                        "threshold": clf_cfg.get("threshold", {}),
                        "level": clf_cfg.get("level"),
                        "rev_opt": bool(clf_cfg.get("rev_opt", False)),
                        "fr": bool(clf_cfg.get("fr", False)),
                        "fusion_module": clf_cfg.get("fusion_module", {}),
                        "runtime_preprocessing": runtime_preprocessing or {},
                        "split_method": split_name,
                        "texture_pretrain": self.cfg.get("texture_pretrain", {}),
                        "motion_pretrain": self.cfg.get("motion_pretrain", {}),
                        "trajectory_filter": self.cfg.get("trajectory_filter", {}),
                    }
                )
            sig_raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            return {"key": hashlib.sha256(sig_raw.encode("utf-8")).hexdigest(), "payload": payload}

        loso_clf_out_dirs: Dict[str, List[str]] = {}
        loso_deferred_fi_done: set[str] = set()

        def _read_json_file(path: str) -> Optional[Any]:
            if not os.path.exists(path):
                return None
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None

        def _write_json_file(path: str, payload: Any) -> None:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

        def _max_deferred_fi_workers() -> int:
            max_fi_workers = 0
            explicit = False
            any_deferred = False
            for _exp in self.cfg.get("experiments", []):
                for _step in _exp.get("pipeline", []):
                    if not isinstance(_step, dict) or _step.get("type") != "classification":
                        continue
                    _fi_cfg = (_step.get("params") or {}).get("feature_importance")
                    if not isinstance(_fi_cfg, dict):
                        continue
                    if bool(
                        _fi_cfg.get("defer")
                        or _fi_cfg.get("defer_until_all_folds_done")
                        or _fi_cfg.get("posthoc")
                    ):
                        any_deferred = True
                    if "parallel_folds" not in _fi_cfg:
                        continue
                    try:
                        explicit = True
                        max_fi_workers = max(max_fi_workers, int(_fi_cfg.get("parallel_folds", 1) or 1))
                    except Exception:
                        pass
            if explicit:
                return max(1, int(max_fi_workers or 1))
            if any_deferred:
                cpu_count = os.cpu_count() or 2
                return max(1, min(4, max(1, cpu_count // 2)))
            return max_fi_workers

        def _collect_deferred_fi_jobs(fold_dirs: Sequence[str]) -> List[str]:
            jobs: List[str] = []
            for _out_dir in fold_dirs:
                _artefacts_path = os.path.join(_out_dir, "classification", "artefacts.json")
                _artefacts = _read_json_file(_artefacts_path)
                if not isinstance(_artefacts, dict) or not bool(_artefacts.get("feature_importance_deferred")):
                    continue
                _job_name = _artefacts.get("feature_importance_job_file")
                if isinstance(_job_name, str) and _job_name:
                    _job_path = os.path.join(_out_dir, "classification", _job_name)
                    if os.path.exists(_job_path):
                        jobs.append(_job_path)
            return jobs

        def _run_all_deferred_fi_after_schedule(exp_to_fold_dirs: Dict[str, List[str]]) -> None:
            jobs: List[str] = []
            seen: set[str] = set()
            for _exp_name, _fold_dirs in exp_to_fold_dirs.items():
                if _exp_name in loso_deferred_fi_done:
                    continue
                for _job in _collect_deferred_fi_jobs(_fold_dirs):
                    _job_abs = os.path.abspath(_job)
                    if _job_abs in seen:
                        continue
                    seen.add(_job_abs)
                    jobs.append(_job)
            if not jobs:
                return
            workers = _max_deferred_fi_workers()
            self._log(
                "[Classification] Running deferred feature importance after schedule "
                f"({len(jobs)} job(s), workers={workers}).",
                to_console=True,
            )
            run_deferred_feature_importance_jobs(
                jobs,
                max_workers=workers,
                logger=self._log,
            )
            for _exp_name in exp_to_fold_dirs.keys():
                loso_deferred_fi_done.add(_exp_name)

        def _safe_binary_label(value: Any) -> Optional[int]:
            try:
                label = int(value)
            except Exception:
                return None
            if label not in (0, 1):
                return None
            return label

        def _safe_probability(value: Any) -> Optional[float]:
            try:
                prob = float(value)
            except Exception:
                return None
            if not math.isfinite(prob):
                return None
            return float(max(0.0, min(1.0, prob)))

        def _apply_loso_pooled_rev_opt(exp_name: str, fold_dirs: List[str]) -> None:
            fold_payloads: List[Dict[str, Any]] = []
            pooled_y: List[int] = []
            pooled_p: List[float] = []
            rev_opt_enabled = False
            fr_enabled = False

            for fold_dir in fold_dirs:
                cls_dir = os.path.join(fold_dir, "classification")
                summary_path = os.path.join(cls_dir, "summary.json")
                pred_path = os.path.join(cls_dir, "predictions.json")
                artefacts_path = os.path.join(cls_dir, "artefacts.json")
                meta_path = os.path.join(fold_dir, "metadata.json")

                summary = _read_json_file(summary_path)
                predictions = _read_json_file(pred_path)
                if not isinstance(summary, dict) or not isinstance(predictions, list):
                    continue

                rev_opt_enabled = rev_opt_enabled or bool(summary.get("rev_opt_enabled", False))
                fr_enabled = fr_enabled or bool(summary.get("fr_enabled", False))

                parsed_rows: List[Tuple[Dict[str, Any], int, float]] = []
                for row in predictions:
                    if not isinstance(row, dict):
                        continue
                    yv = _safe_binary_label(row.get("label_true"))
                    pv = _safe_probability(row.get("prob_positive"))
                    if yv is None or pv is None:
                        continue
                    parsed_rows.append((row, yv, pv))
                    pooled_y.append(yv)
                    pooled_p.append(pv)

                fold_payloads.append(
                    {
                        "summary": summary,
                        "summary_path": summary_path,
                        "predictions": predictions,
                        "pred_path": pred_path,
                        "artefacts_path": artefacts_path,
                        "meta_path": meta_path,
                        "rows": parsed_rows,
                    }
                )

            if not fold_payloads or not rev_opt_enabled:
                return
            if fr_enabled:
                self._log(
                    f"[Classification] rev_opt pooled LOSO skipped for {exp_name}: fr is enabled.",
                    to_console=True,
                )
                return

            pooled_auc: Optional[float] = None
            if len(pooled_y) >= 2 and len(set(pooled_y)) >= 2:
                pooled_pred = [1 if p >= 0.5 else 0 for p in pooled_p]
                pooled_metrics = summarise_classification(pooled_y, pooled_pred, pooled_p)
                auc_raw = pooled_metrics.get("roc_auc")
                if isinstance(auc_raw, (int, float)) and math.isfinite(float(auc_raw)):
                    pooled_auc = float(auc_raw)

            should_reverse = bool(pooled_auc is not None and pooled_auc < 0.5)
            if pooled_auc is None:
                self._log(
                    f"[Classification] rev_opt pooled LOSO for {exp_name}: ROC AUC not computable; no reversal.",
                    to_console=True,
                )
            else:
                self._log(
                    f"[Classification] rev_opt pooled LOSO for {exp_name}: "
                    f"ROC AUC={pooled_auc:.4f} -> {'reverse' if should_reverse else 'keep'}",
                    to_console=True,
                )

            for fold in fold_payloads:
                summary = fold["summary"]
                predictions = fold["predictions"]
                parsed_rows = fold["rows"]

                threshold_raw = summary.get("threshold_used", 0.5)
                try:
                    threshold = float(threshold_raw)
                except Exception:
                    threshold = 0.5
                if not math.isfinite(threshold):
                    threshold = 0.5

                y_true: List[int] = []
                y_pred: List[int] = []
                y_prob: List[float] = []
                for row, yv, pv in parsed_rows:
                    prob = (1.0 - pv) if should_reverse else pv
                    prob = float(max(0.0, min(1.0, prob)))
                    pred = 1 if prob >= threshold else 0
                    row["prob_positive"] = prob
                    row["label_pred"] = int(pred)
                    y_true.append(yv)
                    y_pred.append(int(pred))
                    y_prob.append(prob)

                if y_true:
                    fold_metrics = summarise_classification(y_true, y_pred, y_prob)
                    for key, value in fold_metrics.items():
                        summary[key] = value

                summary["rev_opt_enabled"] = True
                summary["rev_opt_scope"] = "loso_pooled_test_auc"
                summary["rev_opt_applied"] = bool(should_reverse)
                summary["rev_opt_pooled_auc"] = round(float(pooled_auc), 6) if pooled_auc is not None else None
                summary["rev_opt_validation_auc"] = None

                _write_json_file(fold["summary_path"], summary)
                _write_json_file(fold["pred_path"], predictions)

                artefacts = _read_json_file(fold["artefacts_path"])
                if isinstance(artefacts, dict):
                    artefacts["rev_opt_enabled"] = True
                    artefacts["rev_opt_scope"] = "loso_pooled_test_auc"
                    artefacts["rev_opt_applied"] = bool(should_reverse)
                    artefacts["rev_opt_pooled_auc"] = (
                        round(float(pooled_auc), 6) if pooled_auc is not None else None
                    )
                    artefacts["rev_opt_validation_auc"] = None
                    _write_json_file(fold["artefacts_path"], artefacts)

                meta = _read_json_file(fold["meta_path"])
                if isinstance(meta, dict):
                    metrics_obj = meta.setdefault("metrics", {})
                    if isinstance(metrics_obj, dict):
                        metrics_obj["classification"] = summary
                    _write_json_file(fold["meta_path"], meta)

        for fold_idx, fold_data in enumerate(loso_folds):
            train_ds = fold_data["train"]
            test_ds = fold_data["test"]
            subject = fold_data.get("subject")
            dataset_info = _dataset_info(train_ds, test_ds, subject, fold_idx, folds_total)

            for exp in self.cfg.get("experiments", []):
                exp_name = exp.get("name", "exp")
                exp_detection_only = self._resolve_detection_only_mode(exp)
                suffix = ""
                if loso_enabled:
                    subj_tag = subject or f"fold{fold_idx+1}"
                    suffix = f"_loso_{subj_tag}"
                elif full_kfold_enabled:
                    suffix = f"_kfold_{fold_idx+1:02d}"
                out_dir = self._timestamp_dir(exp_name + suffix)
                experiment_start = time.perf_counter()
                out_cfg = self.cfg.get("output", {}) or {}
                skip_freeze = bool(out_cfg.get("skip_pip_freeze", False))
                pipeline_summary: List[Dict[str, Any]] = []
                for step in exp.get("pipeline", []):
                    if not isinstance(step, dict):
                        continue
                    pipeline_summary.append(
                        {
                            "type": step.get("type"),
                            "name": step.get("name"),
                            "params": step.get("params", {}),
                        }
                    )
                stage_metrics_collector: Dict[str, Any] = {}
                stage_records: List[Dict[str, Any]] = []
                try:
                    rel_out = os.path.relpath(out_dir, self.results_root)
                except Exception:
                    rel_out = None
                meta_path = os.path.join(out_dir, "metadata.json")
                meta: Dict[str, Any] = {
                    "created_at": datetime.utcnow().isoformat() + "Z",
                    "seed": self.seed,
                    "dataset": dataset_info,
                    "config": exp,
                    "env": capture_env(skip_freeze=skip_freeze),
                    "experiment": {
                        "name": exp_name,
                        "output_dir": out_dir,
                        "results_root": self.results_root,
                        "relative_output": rel_out,
                        "pipeline": pipeline_summary,
                        "k_fold": k_fold,
                        "split_method": split_method_name,
                        "ratios": ratios,
                        "fold": fold_idx + 1 if outer_cv_enabled else None,
                        "total_folds": folds_total if outer_cv_enabled else None,
                        "subject": subject,
                        "detection_only": bool(exp_detection_only),
                    },
                    "metrics": {},
                    "artifacts": {},
                    "stages": stage_records,
                    "runtime": {
                        "started_at": datetime.utcnow().isoformat() + "Z",
                    },
                }

                def _dump_meta() -> None:
                    meta["runtime"]["updated_at"] = datetime.utcnow().isoformat() + "Z"
                    with open(meta_path, "w", encoding="utf-8") as f:
                        json.dump(meta, f, ensure_ascii=False, indent=2)

                def _record_stage_skip(name: str, kind: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
                    entry: Dict[str, Any] = {
                        "name": name,
                        "kind": kind,
                        "status": "skipped",
                        "reason": reason,
                        "timestamp": datetime.utcnow().isoformat() + "Z",
                    }
                    if extra:
                        entry.update(extra)
                    stage_records.append(entry)
                    _dump_meta()

                @contextmanager
                def stage_scope(name: str, kind: str, info: Optional[Dict[str, Any]] = None):
                    entry: Dict[str, Any] = {
                        "name": name,
                        "kind": kind,
                        "started_at": datetime.utcnow().isoformat() + "Z",
                    }
                    if info:
                        entry.update(info)
                    stage_records.append(entry)
                    _dump_meta()
                    stage_start = time.perf_counter()
                    try:
                        yield entry
                        entry.setdefault("status", "completed")
                    except Exception as exc:
                        entry["status"] = "failed"
                        entry["error"] = {"type": type(exc).__name__, "message": str(exc)}
                        _dump_meta()
                        raise
                    finally:
                        entry["finished_at"] = datetime.utcnow().isoformat() + "Z"
                        entry["duration_sec"] = max(0.0, time.perf_counter() - stage_start)
                        _dump_meta()

                _dump_meta()
                # init log file for this experiment
                logs_dir = os.path.join(out_dir, "logs")
                os.makedirs(logs_dir, exist_ok=True)
                self._log_file = os.path.join(logs_dir, "run.log")
                self._log(f"Started experiment: {exp_name}")
                self._log(f"Experiment folder: {out_dir}")
                meta.setdefault("artifacts", {})["run_log"] = self._log_file
                _dump_meta()

                models: List[Tuple[str, Any]] = []
                final_models: List[Tuple[str, Any]] = []
                seg_workflow: Optional[SegmentationWorkflow] = None
                test_predictions: Dict[str, Any] = {}
                raw_test_predictions: Dict[str, Any] = {}
                test_annotations: Dict[str, Any] = {}
                seg_metrics_by_model: Dict[str, Any] = {}

            # If no experiments were defined, skip this fold (e.g., defs-only queue entries)
            if not self.cfg.get("experiments"):
                continue

            test_root = os.path.join(out_dir, "test")
            detection_root = os.path.join(test_root, "detection")
            segmentation_root = os.path.join(test_root, "segmentation")
            train_root = os.path.join(out_dir, "train_full")
            os.makedirs(detection_root, exist_ok=True)
            os.makedirs(segmentation_root, exist_ok=True)
            os.makedirs(train_root, exist_ok=True)
            os.makedirs(os.path.join(train_root, "detection"), exist_ok=True)
            os.makedirs(os.path.join(train_root, "segmentation"), exist_ok=True)

            # build preproc chain
            # - global: applied to full frames before any downstream stage (affects detector + segmentation)
            # - roi: applied only after ROI crop (affects segmentation only)
            preprocs = []  # detector/global preprocs (kept name for backward-compat)
            preprocs_roi = []  # segmentation ROI-only preprocs

            # Simplified scheme selector (preferred UI control): A / B / C
            # IMPORTANT: this is a "作用域" choice that applies to *all* preprocessing steps, not just CLAHE.
            # - A (Global): preprocs affect detector and segmentation (before crop)
            # - B (ROI): detector sees raw; segmentation applies preprocs only after ROI crop
            # - C (Hybrid): detector uses global-preproc frames for better bbox; segmentation crops from RAW then applies ROI preprocs
            scheme_raw = exp.get("preproc_scheme") or exp.get("preprocessing_scheme") or exp.get("preproc_mode")
            scheme = str(scheme_raw).strip().upper() if scheme_raw is not None else "A"
            if scheme in {"GLOBAL", "A"}:
                scheme = "A"
            elif scheme in {"ROI", "B"}:
                scheme = "B"
            elif scheme in {"HYBRID", "C"}:
                scheme = "C"
            else:
                raise ValueError(f"Invalid preproc_scheme: {scheme_raw!r}. Expected one of: A/B/C (or GLOBAL/ROI/HYBRID).")

            for step in exp.get("pipeline", []):
                if step.get("type") == "preproc":
                    cls = PREPROC_REGISTRY[step["name"]]
                    params = step.get("params", {})

                    # Only scheme-based routing is supported (no per-step `scope`).
                    if scheme == "A":
                        preprocs.append(cls(params))
                    elif scheme == "B":
                        preprocs_roi.append(cls(params))
                    elif scheme == "C":
                        preprocs.append(cls(params))
                        preprocs_roi.append(cls(params))

            self._log(f"Preprocs(global): {[type(p).__name__ for p in preprocs]}")
            if preprocs_roi:
                self._log(f"Preprocs(roi): {[type(p).__name__ for p in preprocs_roi]}")
            self._log(f"Preproc scheme: {scheme}")

            # factory for model(s) to ensure fresh instance per fold/final
            model_steps = [step for step in exp.get("pipeline", []) if step.get("type") == "model"]

            def _parse_finite_float(value: Any) -> Optional[float]:
                try:
                    num = float(value)
                except Exception:
                    return None
                if not math.isfinite(num):
                    return None
                return num

            def _infer_detector_conf_default(steps: Sequence[Dict[str, Any]]) -> Optional[float]:
                for model_step in steps:
                    params = model_step.get("params", {})
                    if not isinstance(params, dict):
                        continue
                    for key in (
                        "conf",
                        "confidence",
                        "confidence_threshold",
                        "score_thresh",
                        "score_threshold",
                    ):
                        if key not in params:
                            continue
                        parsed = _parse_finite_float(params.get(key))
                        if parsed is not None:
                            return parsed
                return None

            seg_cfg_base = dict(self.cfg.get("segmentation", {}) or {})
            detector_conf_default = _infer_detector_conf_default(model_steps)
            seg_threshold_aliases = (
                "detection_conf_threshold",
                "detector_conf_threshold",
                "confidence_threshold",
                "tau_conf",
            )

            shared_conf_threshold: Optional[float] = None
            for threshold_key in seg_threshold_aliases:
                if threshold_key not in seg_cfg_base:
                    continue
                parsed = _parse_finite_float(seg_cfg_base.get(threshold_key))
                if parsed is not None:
                    shared_conf_threshold = parsed
                    break
            if shared_conf_threshold is None:
                shared_conf_threshold = detector_conf_default if detector_conf_default is not None else 0.5
                if detector_conf_default is not None:
                    self._log(
                        "[Config] segmentation.detection_conf_threshold not set; "
                        f"inherit detector conf={detector_conf_default:.6g} for repair/segmentation."
                    )

            if not math.isfinite(shared_conf_threshold):
                shared_conf_threshold = 0.5

            # Normalize to a single canonical key so all downstream consumers use the same value.
            seg_cfg_runtime = dict(seg_cfg_base)
            seg_cfg_runtime["detection_conf_threshold"] = float(shared_conf_threshold)

            def build_models():
                ms = []
                for step in model_steps:
                    _ensure_model_registered(str(step["name"]))
                    cls = MODEL_REGISTRY[step["name"]]
                    try:
                        m = cls(step.get("params", {}))
                        # Hard-disable detector-side fallback branches.
                        # Detection fallback/interpolation is deprecated and removed.
                        # Missing-ROI interpolation is handled later inside segmentation.
                        try:
                            if hasattr(m, "fallback_last_prediction"):
                                setattr(m, "fallback_last_prediction", False)
                            if hasattr(m, "fallback_missing_interpolation"):
                                setattr(m, "fallback_missing_interpolation", False)
                        except Exception:
                            pass
                        if hasattr(m, "preprocs"):
                            setattr(m, "preprocs", preprocs)
                        # --- 新增：記錄模型實際使用的參數快照，方便偵錯 UI 傳參是否正確 ---
                        try:
                            # 可能的參數名稱集合（通用 + FasterRCNN 常見）
                            cand_keys = {
                                'device','pretrained','num_classes','epochs','batch','batch_size','lr','lr0','weight_decay','momentum',
                                'optimizer_name','optimizer','step_size','gamma','grad_clip','detect_anomaly','include_empty_frames',
                                'fallback_last_prediction','score_thresh','adamw_betas','adamw_eps','inference_batch','num_workers','workers','pin_memory','patience'
                            }
                            snap = {}
                            for k in sorted(cand_keys):
                                if hasattr(m, k):
                                    v = getattr(m, k)
                                    # 避免張量 / 模型本體被序列化
                                    if not hasattr(v, 'parameters') and not isinstance(v, (type(m.model),)):
                                        snap[k] = v
                            self._log(f"[ModelConfig] model={step['name']} params={snap}")
                        except Exception:
                            pass
                        ms.append((step["name"], m))
                    except Exception as _e_inst:
                        self._log(f"[ERROR] Model init failed | model={step['name']} error={_e_inst}\n{_tb.format_exc()}")
                        # fallback placeholder to keep pipeline running and produce result files
                        class _UnavailableModel:
                            def __init__(self, reason: str):
                                self.name = step["name"]
                                self.reason = reason
                                self.preprocs = []
                            def train(self, *a, **k):
                                return {"status": "unavailable", "reason": self.reason}
                            def predict(self, *a, **k):
                                return []
                            def load_checkpoint(self, *a, **k):
                                pass
                        ms.append((step["name"], _UnavailableModel(str(_e_inst))))
                return ms
            models = build_models()
            # attach model-level progress callbacks (per-epoch)
            for name, m in models:
                try:
                    setattr(m, 'progress_callback', lambda stage, cur, tot, model=name: self._progress(stage, cur, tot, {'model': model}))
                except Exception:
                    pass
            # 顯示實例名稱（對外顯示）
            try:
                display_names = []
                for _reg_name, _m in models:
                    disp = getattr(_m, 'name', _reg_name)
                    display_names.append(disp)
                self._log(f"Models: {display_names}")
            except Exception:
                self._log(f"Models: {[name for name,_ in models]}")

            # evaluator
            eval_name = self.cfg.get("evaluation", {}).get("evaluator", "BasicEvaluator")
            eval_cls = EVAL_REGISTRY.get(eval_name)
            evaluator = eval_cls() if eval_cls else None

            def run_on_dataset(dataset, out_dir_base: str, models_list=None, phase: str = 'eval'):
                nonlocal stage_metrics_collector
                # initialize containers and ensure per-model predictions files are always created
                predictions_all = {}
                raw_predictions_all = {}
                # aggregate across entire dataset (all videos) per model
                dataset_agg = {}
                per_model_video_predictions = {}
                per_model_video_raw_predictions = {}
                met_dir = os.path.join(out_dir_base, "metrics")
                os.makedirs(met_dir, exist_ok=True)
                eval_cfg = self.cfg.get("evaluation", {}) or {}
                restrict_to_gt_frames = bool(eval_cfg.get("restrict_to_gt_frames", True))
                viz_cfg = eval_cfg.get("visualize", {}) or {}
                viz_enabled = bool(viz_cfg.get("enabled", True))
                viz_samples = max(1, int(viz_cfg.get("samples", 10) or 10))
                viz_include_detection = bool(viz_cfg.get("include_detection", True))
                preserve_full_trajectory = bool((phase == "test") and (not exp_detection_only))
                seg_cfg_shared = seg_cfg_runtime
                missing_interp_cfg = dict(seg_cfg_shared.get("missing_roi_interpolation", {}) or {})
                shared_conf_threshold_eval = float(seg_cfg_shared.get("detection_conf_threshold", shared_conf_threshold))
                if not math.isfinite(shared_conf_threshold_eval):
                    shared_conf_threshold_eval = float(shared_conf_threshold)
                try:
                    shared_interp_max_gap = int(missing_interp_cfg.get("max_gap", 30))
                except Exception:
                    shared_interp_max_gap = 30
                if shared_interp_max_gap < 2:
                    shared_interp_max_gap = 2
                shared_interp_source = str(
                    missing_interp_cfg.get("bbox_source", "missing_roi_interpolated")
                ).strip() or "missing_roi_interpolated"

                def _serialize_predictions(pl: Sequence[FramePrediction]) -> List[Dict[str, Any]]:
                    return self._prediction_rows(pl)

                _video_frame_indices_cache: Dict[str, List[int]] = {}

                def _all_video_frame_indices(video_path: str) -> List[int]:
                    cached = _video_frame_indices_cache.get(video_path)
                    if cached is not None:
                        return list(cached)
                    frame_indices: List[int] = []
                    try:
                        import cv2  # type: ignore

                        cap = cv2.VideoCapture(video_path)
                        try:
                            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        finally:
                            cap.release()
                        if total > 0:
                            frame_indices = list(range(total))
                    except Exception:
                        frame_indices = []
                    _video_frame_indices_cache[video_path] = list(frame_indices)
                    return list(frame_indices)

                def _select_evenly_spaced(indices: List[int], limit: int) -> List[int]:
                    if not indices or limit <= 0:
                        return []
                    if len(indices) <= limit:
                        result = list(indices)
                    elif limit == 1:
                        result = [indices[0]]
                    else:
                        step = (len(indices) - 1) / float(limit - 1)
                        result = []
                        for i in range(limit):
                            pos = int(round(i * step))
                            if pos >= len(indices):
                                pos = len(indices) - 1
                            result.append(indices[pos])
                        result[0] = indices[0]
                        result[-1] = indices[-1]
                    dedup: List[int] = []
                    seen = set()
                    for value in result:
                        if value not in seen:
                            dedup.append(int(value))
                            seen.add(int(value))
                    return dedup

                def _per_video_artifact_dir(root_dir: str, subject_id: Any, video_stem: str) -> str:
                    """Build a stable per-video directory while avoiding duplicated path segments.

                    Some datasets use the same token for subject and video stem
                    (e.g. ``control101_left_68yo_female``). Writing under
                    ``<root>/<subject>/<video>`` would duplicate the same folder name and can
                    hit Windows MAX_PATH when file suffixes are appended.
                    """
                    stem = str(video_stem).strip() or "video"
                    subj = str(subject_id).strip() if subject_id is not None else ""
                    if not subj or subj.casefold() == stem.casefold():
                        return os.path.join(root_dir, stem)
                    return os.path.join(root_dir, subj, stem)

                cache_cfg = self.cfg.get("inference_cache", {})
                if not isinstance(cache_cfg, dict):
                    cache_cfg = {}
                detector_infer_cache_enabled = bool(cache_cfg.get("detector", cache_cfg.get("enabled", True)))

                def _path_fingerprint(path: Any) -> Dict[str, Any]:
                    if not path:
                        return {"path": None}
                    try:
                        p = os.path.abspath(str(path))
                        st = os.stat(p)
                        return {"path": p, "mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size)}
                    except Exception:
                        return {"path": str(path)}

                def _model_inference_identity(model_name: str, model: Any) -> Dict[str, Any]:
                    ckpt = (
                        getattr(model, "_codex_loaded_checkpoint", None)
                        or getattr(model, "_weights_path", None)
                        or getattr(model, "weights", None)
                        or getattr(model, "_checkpoint_arg", None)
                        or getattr(model, "_custom_checkpoint", None)
                    )
                    attrs: Dict[str, Any] = {}
                    for attr in (
                        "conf", "iou", "imgsz", "max_det", "classes", "min_confidence",
                        "inference_batch", "_device_str",
                    ):
                        if hasattr(model, attr):
                            try:
                                attrs[attr] = getattr(model, attr)
                            except Exception:
                                pass
                    preproc_desc: List[str] = []
                    for preproc in getattr(model, "preprocs", []) or []:
                        preproc_desc.append(type(preproc).__name__)
                    return {
                        "model_name": str(getattr(model, "name", model_name)),
                        "class": type(model).__name__,
                        "checkpoint": _path_fingerprint(ckpt),
                        "attrs": attrs,
                        "model_preprocs": preproc_desc,
                    }

                def _detector_inference_cache_key(
                    *,
                    model_name: str,
                    model: Any,
                    video_path: str,
                    frames_targeted: Optional[Sequence[int]],
                ) -> str:
                    payload = {
                        "schema": 1,
                        "stage": "detector_inference",
                        "phase": str(phase),
                        "video": _path_fingerprint(video_path),
                        "model": _model_inference_identity(model_name, model),
                        "eval": {
                            "restrict_to_gt_frames": bool(restrict_to_gt_frames),
                            "preserve_full_trajectory": bool(preserve_full_trajectory),
                            "frames_targeted": [int(v) for v in frames_targeted] if frames_targeted else None,
                        },
                        "repair": {
                            "confidence_threshold": float(shared_conf_threshold_eval),
                            "interp_max_gap": int(shared_interp_max_gap),
                            "interp_source": str(shared_interp_source),
                        },
                        "trajectory_filter": self.cfg.get("trajectory_filter", {}),
                        "preproc_scheme": str(scheme),
                    }
                    return self._stable_hash_payload(payload)

                def _read_detector_inference_cache(cache_key: str) -> Optional[Tuple[List[FramePrediction], List[FramePrediction]]]:
                    cache_dir = self._inference_cache_dir("detection", cache_key)
                    pred_path = os.path.join(cache_dir, "predictions.json")
                    raw_path = os.path.join(cache_dir, "raw_predictions.json")
                    if not (os.path.exists(pred_path) and os.path.exists(raw_path)):
                        return None
                    try:
                        with open(pred_path, "r", encoding="utf-8") as f:
                            repaired_rows = json.load(f)
                        with open(raw_path, "r", encoding="utf-8") as f:
                            raw_rows = json.load(f)
                    except Exception:
                        return None
                    repaired = self._predictions_from_rows(repaired_rows)
                    raw = self._predictions_from_rows(raw_rows)
                    if not repaired and not raw:
                        return None
                    return repaired, raw

                def _write_detector_inference_cache(
                    cache_key: str,
                    repaired: Sequence[FramePrediction],
                    raw: Sequence[FramePrediction],
                ) -> None:
                    cache_dir = self._inference_cache_dir("detection", cache_key)
                    try:
                        os.makedirs(cache_dir, exist_ok=True)
                        with open(os.path.join(cache_dir, "predictions.json"), "w", encoding="utf-8") as f:
                            json.dump(self._prediction_rows(repaired), f, ensure_ascii=False, indent=2)
                        with open(os.path.join(cache_dir, "raw_predictions.json"), "w", encoding="utf-8") as f:
                            json.dump(self._prediction_rows(raw), f, ensure_ascii=False, indent=2)
                    except Exception:
                        pass
                # Determine models used and initialize prediction collectors
                use_models = models_list or models
                for model_name, _m in use_models:
                    display_name = getattr(_m, 'name', model_name)
                    predictions_all.setdefault(display_name, [])
                    raw_predictions_all.setdefault(display_name, [])
                    per_model_video_predictions.setdefault(display_name, {})
                    per_model_video_raw_predictions.setdefault(display_name, {})
                # iterate videos with optional progress bar
                iterable = dataset
                total_videos = None
                try:
                    total_videos = len(dataset)  # type: ignore
                except Exception:
                    total_videos = None
                if tqdm is not None:
                    iterable = tqdm(dataset, total=total_videos, desc="Videos", unit="vid")
                idx_video = 0
                for video_item in iterable:
                    idx_video += 1
                    if total_videos:
                        self._progress('eval_video', idx_video, total_videos, {'phase': phase, 'exp': exp_name})
                    vp = video_item["video_path"]
                    gt_json = os.path.splitext(vp)[0] + ".json"
                    gt = load_coco_vid(gt_json) if os.path.exists(gt_json) else {"frames": {}}
                    gt_frames_nonempty = {int(fi) for fi, boxes in gt.get("frames", {}).items() if boxes}
                    # reduce noisy console logs during progress; keep in file only when tqdm is present
                    self._log(f"Predicting video: {os.path.basename(vp)}", to_console=(tqdm is None))
                    pv_predictions = {}
                    per_video_infer_stats: Dict[str, Dict[str, float]] = {}
                    # per-video per-model bar
                    model_iter = use_models
                    if tqdm is not None and len(use_models) > 1:
                        model_iter = tqdm(use_models, desc=f"Models@{os.path.basename(vp)}", unit="mdl", leave=False)
                    for model_name, model in model_iter:
                        frames_targeted = None
                        disp = getattr(model, 'name', model_name)
                        if (not preserve_full_trajectory) and restrict_to_gt_frames and hasattr(model, 'predict_frames'):
                            frames_targeted = sorted([int(fi) for fi, boxes in gt.get("frames", {}).items() if boxes])
                        detector_cache_key: Optional[str] = None
                        cached_pair: Optional[Tuple[List[FramePrediction], List[FramePrediction]]] = None
                        if detector_infer_cache_enabled and phase == "test":
                            detector_cache_key = _detector_inference_cache_key(
                                model_name=str(model_name),
                                model=model,
                                video_path=vp,
                                frames_targeted=frames_targeted,
                            )
                            cached_pair = _read_detector_inference_cache(detector_cache_key)
                        if cached_pair is not None:
                            repaired_preds, raw_preds = cached_pair
                            preds = raw_preds
                            elapsed = 0.0
                            self._log(
                                f"[DetInferCache] Hit | model={disp} video={os.path.basename(vp)}",
                                to_console=(tqdm is None),
                            )
                        else:
                            start_time = time.perf_counter()
                            try:
                                # If we only evaluate GT frames and the model supports sparse inference,
                                # request predictions only on those frames (useful for detection-based ML models)
                                if frames_targeted is not None and hasattr(model, 'predict_frames'):
                                    preds = model.predict_frames(vp, list(frames_targeted))  # type: ignore[attr-defined]
                                else:
                                    preds = model.predict(vp)
                            except Exception as e:
                                # Log the failure and continue to next model/video
                                self._log(f"[ERROR] Predict failed | model={getattr(model,'name',model_name)} video={os.path.basename(vp)} error={e}")
                                preds = []
                            elapsed = time.perf_counter() - start_time
                            raw_preds = list(preds or [])
                            if preserve_full_trajectory:
                                repair_query_frames = _all_video_frame_indices(vp)
                                if not repair_query_frames:
                                    repair_query_frames = sorted({
                                        int(getattr(p, "frame_index", -1))
                                        for p in raw_preds
                                        if getattr(p, "frame_index", None) is not None and int(getattr(p, "frame_index", -1)) >= 0
                                    })
                            elif restrict_to_gt_frames and gt_frames_nonempty:
                                repair_query_frames = sorted(gt_frames_nonempty)
                            else:
                                repair_query_frames = sorted({
                                    int(getattr(p, "frame_index", -1))
                                    for p in raw_preds
                                    if getattr(p, "frame_index", None) is not None and int(getattr(p, "frame_index", -1)) >= 0
                                })
                            repaired_preds = repair_predictions_for_query_frames(
                                raw_preds,
                                query_frame_indices=repair_query_frames,
                                confidence_threshold=shared_conf_threshold_eval,
                                min_known_points=3,
                                interpolated_bbox_source=shared_interp_source,
                                missing_bbox_source="missing",
                                interpolation_max_gap=shared_interp_max_gap,
                            )
                            if detector_cache_key:
                                _write_detector_inference_cache(detector_cache_key, repaired_preds, raw_preds)
                        pv_predictions[disp] = repaired_preds
                        predictions_all.setdefault(disp, []).extend(repaired_preds)
                        raw_predictions_all.setdefault(disp, []).extend(raw_preds)
                        per_model_video_predictions.setdefault(disp, {})[vp] = list(repaired_preds)
                        per_model_video_raw_predictions.setdefault(disp, {})[vp] = list(raw_preds)
                        unique_frames = {int(getattr(p, 'frame_index', -1)) for p in preds if getattr(p, 'frame_index', None) is not None}
                        frames_processed = 0
                        if frames_targeted:
                            frames_processed = len(frames_targeted)
                        elif unique_frames:
                            frames_processed = len(unique_frames)
                        elif preds:
                            frames_processed = len(preds)
                        per_video_infer_stats[disp] = {
                            "time": per_video_infer_stats.get(disp, {}).get("time", 0.0) + float(elapsed),
                            "frames": per_video_infer_stats.get(disp, {}).get("frames", 0.0) + float(frames_processed),
                        }
                    # --- NEW: write per-video predictions for easier debugging/inspection ---
                    try:
                        vid_stem = os.path.splitext(os.path.basename(vp))[0]
                        _subj_id_pred = dm.video_subjects.get(vp, "unknown")
                        pred_dir = _per_video_artifact_dir(
                            os.path.join(out_dir_base, "predictions_by_video"),
                            _subj_id_pred,
                            vid_stem,
                        )
                        os.makedirs(pred_dir, exist_ok=True)
                        raw_pred_dir = _per_video_artifact_dir(
                            os.path.join(out_dir_base, "predictions_by_video_raw"),
                            _subj_id_pred,
                            vid_stem,
                        )
                        os.makedirs(raw_pred_dir, exist_ok=True)
                        for display_name, pl in pv_predictions.items():
                            outp_video = os.path.join(pred_dir, f"{display_name}.json")
                            with open(outp_video, "w", encoding="utf-8") as f:
                                json.dump(_serialize_predictions(pl), f, ensure_ascii=False, indent=2)
                        for display_name, pl in per_model_video_raw_predictions.items():
                            raw_video_path = os.path.join(raw_pred_dir, f"{display_name}.json")
                            with open(raw_video_path, "w", encoding="utf-8") as f:
                                json.dump(_serialize_predictions(pl.get(vp, []) or []), f, ensure_ascii=False, indent=2)
                        self._log(f"Per-video predictions saved: {pred_dir}", to_console=(tqdm is None))
                    except Exception:
                        pass
                    if evaluator:
                        if restrict_to_gt_frames and not gt_frames_nonempty:
                            self._log(
                                f"[Eval] Skip metrics for {os.path.basename(vp)} (no GT frames).",
                                to_console=(tqdm is None),
                            )
                            res = {}
                            # still keep per-model predictions in per_model_video_predictions
                            continue
                        # Filter predictions to GT frames only for evaluation (avoid penalizing unannotated frames)
                        if restrict_to_gt_frames:
                            gt_frames_set = gt_frames_nonempty
                            eval_pv_predictions = {}
                            if gt_frames_set:
                                min_gt = min(gt_frames_set)
                            for mn, pl in pv_predictions.items():
                                # original filter (no shift)
                                direct = [p for p in pl if int(getattr(p, 'frame_index', -1)) in gt_frames_set]
                                best = direct
                                # try alignment by constant offset: delta = min_gt - min_pred
                                try:
                                    if gt_frames_set and pl:
                                        min_pred = int(min(int(getattr(p, 'frame_index', 0)) for p in pl))
                                        delta = int(min_gt) - int(min_pred)
                                        if delta != 0:
                                            shifted = [
                                                FramePrediction(
                                                    frame_index=int(p.frame_index) + delta,
                                                    bbox=p.bbox,
                                                    score=p.score,
                                                    confidence=getattr(p, "confidence", None),
                                                    confidence_components=getattr(p, "confidence_components", None),
                                                    segmentation=getattr(p, "segmentation", None),
                                                    is_fallback=bool(getattr(p, "is_fallback", False)),
                                                )
                                                for p in pl
                                            ]
                                            shifted_f = [p for p in shifted if int(getattr(p, 'frame_index', -1)) in gt_frames_set]
                                            # choose the one with higher coverage on GT frames
                                            if len(shifted_f) > len(direct):
                                                best = shifted_f
                                except Exception:
                                    pass
                                eval_pv_predictions[mn] = best
                        else:
                            eval_pv_predictions = pv_predictions
                        # per-video evaluation directory to avoid overwriting (split by subject)
                        vid_stem = os.path.splitext(os.path.basename(vp))[0]
                        _subj_id_met = dm.video_subjects.get(vp, "unknown")
                        vid_met_dir = _per_video_artifact_dir(met_dir, _subj_id_met, vid_stem)
                        os.makedirs(vid_met_dir, exist_ok=True)
                        res = evaluator.evaluate(eval_pv_predictions, gt, vid_met_dir)
                        # --- Debug: log coverage stats per model (from evaluator summary) ---
                        try:
                            for _mn, _sm in res.items():
                                dbg_total_gt = _sm.get('debug_total_gt_frames')
                                dbg_total_pred = _sm.get('debug_total_pred_frames')
                                dbg_matched = _sm.get('debug_matched_frames')
                                dbg_cover = _sm.get('debug_coverage_ratio')
                                dbg_gt_rng = _sm.get('debug_gt_frame_range')
                                dbg_pred_rng = _sm.get('debug_pred_frame_range')
                                dbg_offset = _sm.get('debug_suggested_constant_offset')
                                self._log(
                                    f"[DebugCoverage] video={os.path.basename(vp)} model={_mn} "
                                    f"gt_frames={dbg_total_gt} pred_frames={dbg_total_pred} matched={dbg_matched} "
                                    f"coverage={dbg_cover:.3f} gt_range={dbg_gt_rng} pred_range={dbg_pred_rng} suggested_offset={dbg_offset}",
                                    to_console=(tqdm is None)
                                )
                        except Exception:
                            pass
                        # accumulate for dataset-level summary
                        for display_name, sm in res.items():
                            agg = dataset_agg.setdefault(display_name, {
                                "count": 0,
                                "sum_iou": 0.0, "sum_iou_sq": 0.0,
                                "sum_ce": 0.0, "sum_ce_sq": 0.0,
                                # detection aggregation
                                "tp_50": 0, "fp_50": 0, "fn_50": 0,
                                "tp_75": 0, "fp_75": 0, "fn_75": 0,
                                # Success AUC aggregation (average across videos)
                                "sum_success_auc": 0.0, "videos": 0,
                                # Inference performance aggregation
                                "sum_infer_time": 0.0, "sum_infer_frames": 0.0,
                                # Drift aggregation (per-video statistic)
                                "sum_drift_rate": 0.0, "drift_samples": 0,
                            })
                            agg["count"] += int(sm.get("count", 0))
                            agg["sum_iou"] += float(sm.get("sum_iou", 0.0))
                            agg["sum_iou_sq"] += float(sm.get("sum_iou_sq", 0.0))
                            agg["sum_ce"] += float(sm.get("sum_ce", 0.0))
                            agg["sum_ce_sq"] += float(sm.get("sum_ce_sq", 0.0))
                            agg["tp_50"] += int(sm.get("tp_50", 0))
                            agg["fp_50"] += int(sm.get("fp_50", 0))
                            agg["fn_50"] += int(sm.get("fn_50", 0))
                            agg["tp_75"] += int(sm.get("tp_75", 0))
                            agg["fp_75"] += int(sm.get("fp_75", 0))
                            agg["fn_75"] += int(sm.get("fn_75", 0))
                            # Success AUC per-video scalar average
                            if "success_auc" in sm:
                                agg["sum_success_auc"] += float(sm.get("success_auc", 0.0))
                                agg["videos"] += 1
                            stats = per_video_infer_stats.get(display_name)
                            if stats:
                                agg["sum_infer_time"] += float(stats.get("time", 0.0))
                                agg["sum_infer_frames"] += float(stats.get("frames", 0.0))
                            if "drift_rate" in sm:
                                agg["sum_drift_rate"] += float(sm.get("drift_rate", 0.0))
                                agg["drift_samples"] += 1
                        self._log(f"Evaluated metrics written to: {vid_met_dir}", to_console=(tqdm is None))

                        # Optional visualization: draw up to N GT frames per video with GT/pred boxes
                        if viz_enabled and viz_include_detection:
                            try:
                                import cv2  # type: ignore
                                vis_dir = _per_video_artifact_dir(
                                    os.path.join(out_dir_base, "visualizations"),
                                    _subj_id_met,
                                    vid_stem,
                                )
                                os.makedirs(vis_dir, exist_ok=True)
                                # Normalize GT frame keys to int so downstream lookup is stable.
                                gt_frames_map = {}
                                for fi_raw, boxes in (gt.get("frames", {}) or {}).items():
                                    if not boxes:
                                        continue
                                    try:
                                        fi_int = int(fi_raw)
                                    except Exception:
                                        continue
                                    gt_frames_map[fi_int] = boxes
                                gt_frames_sorted = sorted(gt_frames_map.keys())
                                if not gt_frames_sorted:
                                    self._log(
                                        f"[Viz] Skip detection visualization for {os.path.basename(vp)} (no GT frames).",
                                        to_console=(tqdm is None),
                                    )
                                    continue
                                cap = cv2.VideoCapture(vp)
                                selected_frames = _select_evenly_spaced(gt_frames_sorted, viz_samples)
                                # preload predictions by frame for each model
                                eval_pred_maps = {}
                                for mn, pl in (eval_pv_predictions.items() if restrict_to_gt_frames else pv_predictions.items()):
                                    m = {}
                                    for p in pl:
                                        m[int(p.frame_index)] = {
                                            "bbox": p.bbox,
                                            "fallback": bool(getattr(p, "is_fallback", False)),
                                        }
                                    eval_pred_maps[mn] = m
                                for fi in selected_frames:
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                                    ok, frame = cap.read()
                                    if not ok:
                                        continue
                                    # draw GT boxes in green
                                    for gtb in gt_frames_map.get(fi, []) or []:
                                        x, y, w, h = map(float, gtb)
                                        cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), (0,255,0), 2)
                                    # draw per-model pred in red (one per model)
                                    for mn, fmap in eval_pred_maps.items():
                                        pb_entry = fmap.get(fi)
                                        if pb_entry is None:
                                            continue
                                        if isinstance(pb_entry, dict):
                                            pb = pb_entry.get("bbox")
                                            is_fb = bool(pb_entry.get("fallback"))
                                        else:
                                            pb = pb_entry
                                            is_fb = False
                                        if pb is None:
                                            continue
                                        x, y, w, h = map(float, pb)
                                        color = (0, 165, 255) if is_fb else (0, 0, 255)
                                        label = f"{mn} (fallback)" if is_fb else mn
                                        cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), color, 2)
                                        cv2.putText(frame, label, (int(x), max(0, int(y)-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                                    out_path = os.path.join(vis_dir, f"frame_{fi:06d}.jpg")
                                    try:
                                        cv2.imwrite(out_path, frame)
                                    except Exception:
                                        pass
                                cap.release()
                                self._log(f"Visualization images saved: {vis_dir}", to_console=(tqdm is None))
                            except Exception as _e_viz:
                                self._log(f"[Warn] Visualization failed: {_e_viz}", to_console=(tqdm is None))
                # dataset-level summary across all videos
                if evaluator and dataset_agg:
                    summary_out = {}
                    for model_name, a in dataset_agg.items():
                        n = max(1, int(a.get("count", 0)))
                        i_mu = a["sum_iou"] / n
                        # E[X^2] - (E[X])^2, guard non-negative
                        i_var = max(0.0, a["sum_iou_sq"] / n - i_mu * i_mu)
                        i_sd = i_var ** 0.5
                        c_mu = a["sum_ce"] / n
                        c_var = max(0.0, a["sum_ce_sq"] / n - c_mu * c_mu)
                        c_sd = c_var ** 0.5
                        # micro-precision as AP at single threshold
                        tp50, fp50 = int(a.get("tp_50", 0)), int(a.get("fp_50", 0))
                        tp75, fp75 = int(a.get("tp_75", 0)), int(a.get("fp_75", 0))
                        success_rate_50 = (tp50 / (tp50 + fp50)) if (tp50 + fp50) > 0 else 0.0
                        success_rate_75 = (tp75 / (tp75 + fp75)) if (tp75 + fp75) > 0 else 0.0
                        # Average Success AUC across videos (if any present)
                        vcnt = max(1, int(a.get("videos", 0)))
                        success_auc_mean = float(a.get("sum_success_auc", 0.0)) / vcnt if int(a.get("videos", 0)) > 0 else 0.0
                        infer_time_total = float(a.get("sum_infer_time", 0.0))
                        infer_frames_total = float(a.get("sum_infer_frames", 0.0))
                        fps = (infer_frames_total / infer_time_total) if infer_time_total > 0.0 else 0.0
                        drift_samples = int(a.get("drift_samples", 0))
                        drift_rate_mean = (float(a.get("sum_drift_rate", 0.0)) / drift_samples) if drift_samples > 0 else 0.0
                        summary_out[model_name] = {
                            "frames_count": n,
                            "iou_mean": i_mu, "iou_std": i_sd,
                            "ce_mean": c_mu, "ce_std": c_sd,
                            "success_rate_50": success_rate_50, "success_rate_75": success_rate_75,
                            "success_auc": success_auc_mean,
                            "fps": fps,
                            "drift_rate": drift_rate_mean,
                        }
                    summary_path = os.path.join(met_dir, "summary.json")
                    with open(summary_path, "w", encoding="utf-8") as f:
                        json.dump(summary_out, f, ensure_ascii=False, indent=2)
                    self._log(f"Dataset metrics summary saved: {summary_path}", to_console=(tqdm is None))
                    stage_metrics_collector[phase] = {
                        "summary": summary_out,
                        "summary_path": summary_path,
                        "metrics_dir": met_dir,
                    }
                pred_dir = os.path.join(out_dir_base, "predictions")
                os.makedirs(pred_dir, exist_ok=True)
                raw_pred_dir = os.path.join(out_dir_base, "predictions_raw")
                os.makedirs(raw_pred_dir, exist_ok=True)
                for display_name, preds in predictions_all.items():
                    outp = os.path.join(pred_dir, f"{display_name}.json")
                    with open(outp, "w", encoding="utf-8") as f:
                        json.dump(_serialize_predictions(preds), f, ensure_ascii=False, indent=2)
                    self._log(f"Predictions saved: {outp}", to_console=(tqdm is None))
                for display_name, preds in raw_predictions_all.items():
                    outp = os.path.join(raw_pred_dir, f"{display_name}.json")
                    with open(outp, "w", encoding="utf-8") as f:
                        json.dump(_serialize_predictions(preds), f, ensure_ascii=False, indent=2)

                if phase in stage_metrics_collector:
                    stage_metrics_collector[phase]["predictions_dir"] = pred_dir
                    stage_metrics_collector[phase]["raw_predictions_dir"] = raw_pred_dir
                else:
                    stage_metrics_collector[phase] = {
                        "predictions_dir": pred_dir,
                        "raw_predictions_dir": raw_pred_dir,
                    }

                return per_model_video_predictions, per_model_video_raw_predictions

            # Detector-only k-fold validation is for holdout schedules.  For
            # full pipeline k-fold, each outer fold runs detector->seg->cls.
            detector_k_fold = 1 if full_kfold_enabled else k_fold
            if detector_k_fold > 1 and len(train_ds) > 0:
                with stage_scope(
                    "detector_kfold",
                    "detection",
                    {"folds": detector_k_fold, "train_videos": len(train_ds)},
                ) as stage_entry:
                    self._log(f"Running {detector_k_fold}-Fold validation on training set")
                    train_vids = [train_ds[i]["video_path"] for i in range(len(train_ds))]
                    rng = random.Random(self.seed)
                    vids = train_vids[:]
                    rng.shuffle(vids)
                    # Round-robin allocation for even fold sizes
                    fold_bins: list[list[str]] = [[] for _ in range(detector_k_fold)]
                    for _rr_idx, _rr_v in enumerate(vids):
                        fold_bins[_rr_idx % detector_k_fold].append(_rr_v)
                    fold_summaries = []
                    fold_iter = range(detector_k_fold)
                    if tqdm is not None:
                        fold_iter = tqdm(range(detector_k_fold), total=detector_k_fold, desc="K-Fold", unit="fold")
                    for fi in fold_iter:
                        phase_key = f"kfold-{fi+1}"
                        self._progress('kfold_fold', fi + 1, detector_k_fold, {'exp': exp_name})
                        val_vids = fold_bins[fi]
                        trn_vids = [v for v in vids if v not in set(val_vids)]
                        val_ds = SimpleDataset(val_vids, dm.ann_by_video)
                        trn_ds = SimpleDataset(trn_vids, dm.ann_by_video)
                        fold_dir = os.path.join(train_root, "detection", f"fold_{fi+1}")
                        os.makedirs(fold_dir, exist_ok=True)
                        fold_models = build_models()
                        fold_sig = _detector_signature(
                            exp,
                            scheme,
                            trn_ds,
                            f"kfold-{fi+1}",
                            fold_idx,
                            val_dataset=val_ds,
                        )
                        for model_name, model in fold_models:
                            if not hasattr(model, "train"):
                                continue
                            cached = detector_reuse_cache.get(fold_sig["key"], {}).get(model_name)
                            cached_ckpt = cached.get("checkpoint") if isinstance(cached, dict) else None
                            if cached_ckpt and os.path.exists(cached_ckpt) and hasattr(model, "load_checkpoint"):
                                try:
                                    model.load_checkpoint(cached_ckpt)
                                    try:
                                        setattr(model, "_codex_loaded_checkpoint", cached_ckpt)
                                    except Exception:
                                        pass
                                    self._log(
                                        f"[Train] Reuse detector k-fold | model={model_name} | fold={fi+1}/{detector_k_fold} | ckpt={cached_ckpt}",
                                        to_console=(tqdm is None),
                                    )
                                    continue
                                except Exception as e:
                                    self._log(
                                        f"[DetectorCache] k-fold cache load failed | model={model_name} | fold={fi+1}/{detector_k_fold} | error={e}",
                                        to_console=(tqdm is None),
                                    )
                            if len(trn_ds) == 0:
                                self._log(
                                    f"[Train] Skipped (no annotated data) | model={model_name} | fold={fi+1}/{detector_k_fold}"
                                )
                                continue
                            allow_train = getattr(model, "train_enabled", True)
                            should_train_cb = getattr(model, "should_train", None)
                            if allow_train and callable(should_train_cb):
                                try:
                                    allow_train = allow_train and bool(should_train_cb(trn_ds, val_ds))
                                except Exception:
                                    pass
                            if not allow_train:
                                self._log(
                                    f"[Train] Skipped (disabled) | model={model_name} | fold={fi+1}/{detector_k_fold}",
                                    to_console=(tqdm is None),
                                )
                                continue
                            self._log(
                                f"[Train] Fold {fi+1}/{detector_k_fold} | model={model_name} | train_videos={len(trn_ds)} val_videos={len(val_ds)}"
                            )
                            try:
                                ret = model.train(
                                    trn_ds,
                                    val_ds,
                                    seed=self.seed,
                                    output_dir=os.path.join(fold_dir, "train"),
                                )
                                if isinstance(ret, dict):
                                    self._log(f"[Train] Result: {ret}", to_console=(tqdm is None))
                                    best_ckpt = ret.get("best_ckpt") or ret.get("best_checkpoint") or ret.get("checkpoint")
                                    if best_ckpt and os.path.exists(best_ckpt):
                                        try:
                                            setattr(model, "_codex_loaded_checkpoint", best_ckpt)
                                        except Exception:
                                            pass
                                        cache_entry: Dict[str, Any] = {
                                            "checkpoint": best_ckpt,
                                            "signature": fold_sig.get("payload"),
                                            "trained_at": datetime.utcnow().isoformat() + "Z",
                                        }
                                        detector_reuse_cache.setdefault(fold_sig["key"], {})[model_name] = cache_entry
                                        self._save_entry_to_persistent_cache(
                                            fold_sig["key"], model_name, cache_entry
                                        )
                                        self._log(
                                            f"[DetectorCache] Saved k-fold detector | model={model_name} | fold={fi+1}/{detector_k_fold} | sig={fold_sig['key'][:16]}...",
                                            to_console=False,
                                        )
                            except Exception as e:
                                self._log(
                                    f"[ERROR] Training failed | model={model_name} fold={fi+1} error={e}\n{_tb.format_exc()}"
                                )
                        _, _ = run_on_dataset(val_ds, fold_dir, models_list=fold_models, phase=phase_key)
                        self._cleanup_experiment_runtime(
                            objects=[model for _, model in fold_models],
                            clear_global_caches=False,
                        )
                        fold_models.clear()
                        try:
                            with open(os.path.join(fold_dir, "metrics", "summary.json"), "r", encoding="utf-8") as f:
                                fold_summaries.append(json.load(f))
                        except Exception:
                            pass
                    agg = {}
                    for sm in fold_summaries:
                        for model_name, m in sm.items():
                            agg.setdefault(
                                model_name,
                                {"iou_mean": [], "ce_mean": [], "success_rate_50": [], "success_rate_75": [], "success_auc": [], "fps": [], "drift_rate": []},
                            )
                            agg[model_name]["iou_mean"].append(m.get("iou_mean", 0.0))
                            agg[model_name]["ce_mean"].append(m.get("ce_mean", 0.0))
                            if "success_rate_50" in m:
                                agg[model_name]["success_rate_50"].append(m.get("success_rate_50", 0.0))
                            elif "mAP_50" in m:
                                agg[model_name]["success_rate_50"].append(m.get("mAP_50", 0.0))
                            if "success_rate_75" in m:
                                agg[model_name]["success_rate_75"].append(m.get("success_rate_75", 0.0))
                            elif "mAP_75" in m:
                                agg[model_name]["success_rate_75"].append(m.get("mAP_75", 0.0))
                            if "success_auc" in m:
                                agg[model_name]["success_auc"].append(m.get("success_auc", 0.0))
                            if "fps" in m:
                                agg[model_name]["fps"].append(m.get("fps", 0.0))
                            if "drift_rate" in m:
                                agg[model_name]["drift_rate"].append(m.get("drift_rate", 0.0))
                    comp_dir = os.path.join(out_dir, "comparison")
                    os.makedirs(comp_dir, exist_ok=True)
                    agg_out = {}
                    for model_name, vals in agg.items():
                        def mean_std(arr):
                            if not arr:
                                return (0.0, 0.0)
                            mu = sum(arr) / len(arr)
                            sd = (sum((x - mu) ** 2 for x in arr) / len(arr)) ** 0.5
                            return (mu, sd)

                        i_mu, i_sd = mean_std(vals["iou_mean"])
                        c_mu, c_sd = mean_std(vals["ce_mean"])
                        agg_out[model_name] = {
                            "iou_mean_mean": i_mu,
                            "iou_mean_std": i_sd,
                            "ce_mean_mean": c_mu,
                            "ce_mean_std": c_sd,
                            "success_rate_50_mean": mean_std(vals.get("success_rate_50", []))[0],
                            "success_rate_50_std": mean_std(vals.get("success_rate_50", []))[1],
                            "success_rate_75_mean": mean_std(vals.get("success_rate_75", []))[0],
                            "success_rate_75_std": mean_std(vals.get("success_rate_75", []))[1],
                            "success_auc_mean": mean_std(vals.get("success_auc", []))[0],
                            "success_auc_std": mean_std(vals.get("success_auc", []))[1],
                            "fps_mean": mean_std(vals.get("fps", []))[0],
                            "fps_std": mean_std(vals.get("fps", []))[1],
                            "drift_rate_mean": mean_std(vals.get("drift_rate", []))[0],
                            "drift_rate_std": mean_std(vals.get("drift_rate", []))[1],
                        }
                    summary_file = os.path.join(comp_dir, "kfold_summary.json")
                    with open(summary_file, "w", encoding="utf-8") as f:
                        json.dump(agg_out, f, ensure_ascii=False, indent=2)
                    stage_entry["aggregated_metrics"] = agg_out
                    per_fold_details = {}
                    for fi in range(detector_k_fold):
                        key = f"kfold-{fi+1}"
                        info = stage_metrics_collector.get(key)
                        if info:
                            per_fold_details[key] = info
                    if per_fold_details:
                        stage_entry["per_fold_results"] = per_fold_details
                    stage_entry.setdefault("artifacts", {})["summary"] = summary_file
                    meta.setdefault("artifacts", {})["kfold_summary"] = summary_file
                    try:
                        import matplotlib.pyplot as plt  # type: ignore

                        labels = list(agg_out.keys())
                        i_means = [agg_out[k]["iou_mean_mean"] for k in labels]
                        i_stds = [agg_out[k]["iou_mean_std"] for k in labels]
                        plt.figure()
                        plt.bar(labels, i_means, yerr=i_stds, capsize=5)
                        plt.ylabel("IoU mean (±std)")
                        plt.title("K-Fold Aggregate IoU")
                        plt.xticks(rotation=30, ha='right')
                        plt.tight_layout()
                        plt.savefig(os.path.join(comp_dir, "kfold_iou_bar.png"))
                        plt.close()
                        c_means = [agg_out[k]["ce_mean_mean"] for k in labels]
                        c_stds = [agg_out[k]["ce_mean_std"] for k in labels]
                        plt.figure()
                        plt.bar(labels, c_means, yerr=c_stds, capsize=5)
                        plt.ylabel("Center Error (px) mean (±std)")
                        plt.title("K-Fold Aggregate Center Error")
                        plt.xticks(rotation=30, ha='right')
                        plt.tight_layout()
                        plt.savefig(os.path.join(comp_dir, "kfold_ce_bar.png"))
                        plt.close()
                    except Exception:
                        pass
                    meta.setdefault("artifacts", {})["kfold_dir"] = comp_dir
                    _dump_meta()
                    self._log("K-Fold validation finished. Aggregates saved.", to_console=(tqdm is None))
            elif detector_k_fold > 1:
                _record_stage_skip(
                    "detector_kfold",
                    "detection",
                    "no annotated training videos available",
                    {"folds": detector_k_fold, "train_videos": len(train_ds)},
                )

            # final training on full train and evaluate on test
            else:
                if detector_k_fold > 1:
                    self._log("[Train] Skipping k-fold validation (no annotated videos).")

            final_models = build_models()
            final_train_dir = os.path.join(train_root, "detection")
            os.makedirs(final_train_dir, exist_ok=True)
            det_sig = _detector_signature(exp, scheme, train_ds, subject, fold_idx)

            with stage_scope(
                "detector_train_full",
                "detection",
                {
                    "train_videos": len(train_ds),
                    "output_dir": final_train_dir,
                    "reuse_signature": det_sig.get("key"),
                },
            ) as stage_entry:
                model_reports: List[Dict[str, Any]] = []
                stage_entry["models"] = model_reports
                for model_name, model in final_models:
                    report: Dict[str, Any] = {"model": model_name, "train_videos": len(train_ds)}
                    model_reports.append(report)
                    cached = detector_reuse_cache.get(det_sig["key"], {}).get(model_name)
                    cached_ckpt = cached.get("checkpoint") if isinstance(cached, dict) else None
                    if cached_ckpt and os.path.exists(cached_ckpt) and hasattr(model, "load_checkpoint"):
                        try:
                            model.load_checkpoint(cached_ckpt)
                            try:
                                setattr(model, "_codex_loaded_checkpoint", cached_ckpt)
                            except Exception:
                                pass
                            report["status"] = "reused"
                            report["checkpoint"] = cached_ckpt
                            report["reuse_signature"] = det_sig.get("key")
                            self._log(
                                f"[Train] Reuse detector | model={model_name} | ckpt={cached_ckpt}",
                                to_console=(tqdm is None),
                            )
                            continue
                        except Exception as e:
                            report["reuse_error"] = {"type": type(e).__name__, "message": str(e)}
                    if not hasattr(model, "train"):
                        report["status"] = "unsupported"
                        continue
                    if len(train_ds) == 0:
                        report["status"] = "skipped_no_data"
                        self._log(
                            f"[Train] Skipped (no annotated data) | model={model_name}",
                            to_console=(tqdm is None),
                        )
                        continue
                    allow_train = getattr(model, "train_enabled", True)
                    should_train_cb = getattr(model, "should_train", None)
                    if allow_train and callable(should_train_cb):
                        try:
                            allow_train = allow_train and bool(should_train_cb(train_ds, None))
                        except Exception:
                            pass
                    if not allow_train:
                        report["status"] = "skipped_disabled"
                        self._log(
                            f"[Train] Skipped (disabled) | model={model_name}",
                            to_console=(tqdm is None),
                        )
                        continue
                    self._log(f"[Train] Full train | model={model_name} | train_videos={len(train_ds)}")
                    try:
                        ret = model.train(train_ds, None, seed=self.seed, output_dir=final_train_dir)
                        report["status"] = "trained"
                        if isinstance(ret, dict):
                            report["result"] = ret
                            self._log(f"[Train] Result: {ret}", to_console=(tqdm is None))
                            if ret.get("status") == "no_data":
                                self._log(
                                    "[Warn] No training samples found (check that each video has a matching .json annotation next to it).",
                                    to_console=(tqdm is None),
                                )
                            best_ckpt = ret.get("best_ckpt") or ret.get("best_checkpoint") or ret.get("checkpoint")
                            if best_ckpt and os.path.exists(best_ckpt):
                                try:
                                    setattr(model, "_codex_loaded_checkpoint", best_ckpt)
                                except Exception:
                                    pass
                                cache_entry: Dict[str, Any] = {
                                    "checkpoint": best_ckpt,
                                    "signature": det_sig.get("payload"),
                                    "trained_at": datetime.utcnow().isoformat() + "Z",
                                }
                                detector_reuse_cache.setdefault(det_sig["key"], {})[model_name] = cache_entry
                                report["checkpoint"] = best_ckpt
                                # Persist to disk so subsequent runs (and separate program
                                # sessions) can also skip re-training this detector.
                                self._save_entry_to_persistent_cache(
                                    det_sig["key"], model_name, cache_entry
                                )
                                self._log(
                                    f"[DetectorCache] Saved to persistent cache | sig={det_sig['key'][:16]}… | ckpt={best_ckpt}",
                                    to_console=False,
                                )
                    except Exception as e:
                        report["status"] = "train_failed"
                        report["error"] = {"type": type(e).__name__, "message": str(e)}
                        self._log(f"[ERROR] Training failed | model={model_name} error={e}\n{_tb.format_exc()}")
                _dump_meta()
            test_dir = os.path.join(out_dir, "test")
            os.makedirs(test_dir, exist_ok=True)
            detection_test_dir = os.path.join(test_dir, "detection")
            os.makedirs(detection_test_dir, exist_ok=True)
            with stage_scope(
                "detector_eval",
                "detection",
                {"dataset": "test", "output_dir": detection_test_dir},
            ) as stage_entry:
                test_predictions, raw_test_predictions = run_on_dataset(
                    test_ds,
                    detection_test_dir,
                    models_list=final_models,
                    phase="test",
                )
                detection_metrics = stage_metrics_collector.get("test", {})
                if detection_metrics:
                    stage_entry["metrics"] = detection_metrics.get("summary")
                    stage_entry.setdefault("artifacts", {})["summary_path"] = detection_metrics.get("summary_path")
                    stage_entry.setdefault("artifacts", {})["metrics_dir"] = detection_metrics.get("metrics_dir")
                    stage_entry.setdefault("artifacts", {})["predictions_dir"] = detection_metrics.get("predictions_dir")
                    stage_entry.setdefault("artifacts", {})["raw_predictions_dir"] = detection_metrics.get("raw_predictions_dir")
                _dump_meta()
                _detector_release = self._cleanup_experiment_runtime(
                    objects=[model for _, model in final_models],
                    clear_global_caches=False,
                )
                final_models.clear()
                if _detector_release.get("released_objects"):
                    self._log(
                        "[Runtime] Released detector models after detector_eval "
                        f"(count={_detector_release['released_objects']}, cuda_flushed={_detector_release['cuda_flushed']})",
                        to_console=False,
                    )

            if exp_detection_only:
                self._log(
                    "[Mode] detection_only enabled: skipping segmentation and classification.",
                    to_console=(tqdm is None),
                )
                _record_stage_skip("segmentation_train", "segmentation", "detection_only mode")
                _record_stage_skip("segmentation_infer", "segmentation", "detection_only mode")
                _record_stage_skip(
                    "classification",
                    "classification",
                    "detection_only mode",
                    {"config": self.cfg.get("classification", {}) or {}},
                )

                metrics_section = meta.setdefault("metrics", {})
                eval_meta_cfg = self.cfg.get("evaluation", {}) or {}
                include_localization_debug = bool(eval_meta_cfg.get("include_localization_debug_metrics", False))
                if stage_metrics_collector:
                    test_summary = stage_metrics_collector.get("test", {}).get("summary")
                    if test_summary:
                        metrics_section["detection"] = test_summary
                    if include_localization_debug:
                        metrics_section["detection_phases"] = stage_metrics_collector
                    detection_artifacts = meta.setdefault("artifacts", {}).setdefault("detection", {})
                    test_info = stage_metrics_collector.get("test", {})
                    for key in (
                        "summary_path",
                        "metrics_dir",
                        "predictions_dir",
                        "raw_predictions_dir",
                        "raw_summary_path",
                        "corrected_summary_path",
                        "filtered_candidate_summary_path",
                    ):
                        value = test_info.get(key)
                        if value:
                            detection_artifacts[key] = value

                meta["runtime"]["finished_at"] = datetime.utcnow().isoformat() + "Z"
                meta["runtime"]["duration_sec"] = max(0.0, time.perf_counter() - experiment_start)
                meta["runtime"]["stages"] = len(stage_records)
                _dump_meta()
                self._cleanup_experiment_runtime(
                    objects=[model for _, model in models],
                    collections=[
                        models,
                        final_models,
                        test_predictions,
                        raw_test_predictions,
                        stage_metrics_collector,
                        preprocs,
                        preprocs_roi,
                    ],
                    clear_global_caches=True,
                )
                continue

            # Keep an immutable copy of raw detector outputs for diagnostics/visual comparison.
            raw_test_predictions = copy.deepcopy(raw_test_predictions) if raw_test_predictions else {}

            # segmentation stage (mandatory)
            seg_cfg = dict(seg_cfg_runtime)
            seg_results_root = os.path.join(test_dir, "segmentation")
            os.makedirs(seg_results_root, exist_ok=True)
            seg_train_root = os.path.join(train_root, "segmentation")
            seg_workflow = SegmentationWorkflow(seg_cfg, self.dataset_root, seg_train_root, self._log)
            # Ensure preprocessing scheme is honored for segmentation:
            # - global preprocs: applied to full frames before ROI cropping
            # - roi preprocs: applied to ROI crops (after cropping) before model inference
            try:
                seg_global_preprocs = preprocs
                seg_roi_preprocs = preprocs_roi

                # Scheme B/C: segmentation should NOT receive global preprocs,
                # because it must crop from RAW frames (C) or keep detector raw (B).
                if scheme in {"B", "C"}:
                    seg_global_preprocs = []

                setattr(seg_workflow, "preprocs", seg_global_preprocs)
                setattr(seg_workflow, "roi_preprocs", seg_roi_preprocs)
            except Exception:
                pass
            train_video_paths = [train_ds[i]["video_path"] for i in range(len(train_ds))]
            train_annotations = _load_annotations_for_videos(train_video_paths)
            annotated_train_paths = list(train_annotations.keys())
            seg_metrics_by_model: Dict[str, Dict[str, Dict[str, float]]] = {}
            seg_seed = seg_cfg.get("seed", seg_workflow.cfg.seed or self.seed)
            val_ratio = seg_cfg.get("val_ratio", seg_workflow.cfg.val_ratio)
            train_enabled = bool(seg_workflow.cfg.train)
            inference_ckpt = getattr(seg_workflow, "inference_checkpoint", None)
            seg_summary_path: Optional[str] = None

            # --- Segmentation persistent cache check ---
            _seg_sig = _segmentation_signature(
                seg_cfg, seg_workflow.model_name,
                getattr(seg_workflow, "preprocs", []),
                getattr(seg_workflow, "roi_preprocs", []),
                annotated_train_paths, seg_seed, scheme, subject, fold_idx,
            )
            _seg_sig_key = _seg_sig["key"]
            _seg_cached_entry = (_seg_disk_cache.get(_seg_sig_key) or {}).get(seg_workflow.model_name)
            _seg_cached_ckpt: Optional[str] = (
                _seg_cached_entry.get("checkpoint")
                if isinstance(_seg_cached_entry, dict) else None
            )

            if _seg_cached_ckpt and os.path.exists(_seg_cached_ckpt):
                self._log(
                    f"[SegCache] Cache hit for model={seg_workflow.model_name} – loading from: {_seg_cached_ckpt}"
                )
                _record_stage_skip(
                    "segmentation_train", "segmentation", "cache hit",
                    {"model": seg_workflow.model_name, "cached_checkpoint": _seg_cached_ckpt},
                )
                seg_workflow.load_checkpoint(_seg_cached_ckpt)
                seg_workflow.best_checkpoint = _seg_cached_ckpt
            elif train_enabled:
                if annotated_train_paths:
                    with stage_scope(
                        "segmentation_train",
                        "segmentation",
                        {
                            "model": seg_workflow.model_name,
                            "train_videos": len(annotated_train_paths),
                            "seed": int(seg_seed),
                        },
                    ) as stage_entry:
                        train_targets = annotated_train_paths[:]
                        val_videos: Optional[Sequence[str]] = None
                        if isinstance(val_ratio, (int, float)) and float(val_ratio) > 0.0 and len(train_targets) > 1:
                            vr = max(0.0, min(float(val_ratio), 0.9))
                            val_count = max(1, int(len(train_targets) * vr))
                            # Clamp val_count so at least 1 video remains for training
                            val_count = min(val_count, len(train_targets) - 1)
                            rng = random.Random(int(seg_seed))
                            shuffled = train_targets[:]
                            rng.shuffle(shuffled)
                            val_videos = shuffled[:val_count]
                            train_targets = shuffled[val_count:]
                        stage_entry["train_targets"] = len(train_targets)
                        stage_entry["val_videos"] = len(val_videos) if val_videos else 0
                        self._log(
                            f"[Segmentation] Training model={seg_workflow.model_name} | train_videos={len(train_targets)}"
                            + (f" val_videos={len(val_videos)}" if val_videos else "")
                        )
                        train_summary = seg_workflow.train(train_targets, val_videos, seed=int(seg_seed))
                        if train_summary:
                            stage_entry["metrics"] = train_summary
                            def _fmt(v: object) -> str:
                                # Format numbers consistently; fall back to str for non-numerics
                                try:
                                    return f"{float(v):.4f}"
                                except (TypeError, ValueError):
                                    return str(v)

                            self._log(
                                "[Segmentation] Training summary: "
                                + ", ".join(f"{k}={_fmt(v)}" for k, v in train_summary.items()),
                                to_console=(tqdm is None),
                            )
                        seg_workflow.load_checkpoint()
                        best_ckpt = getattr(seg_workflow, "best_checkpoint", None)
                        if best_ckpt:
                            stage_entry.setdefault("artifacts", {})["best_checkpoint"] = best_ckpt
                            self._save_to_stage_cache(
                                self._persistent_seg_cache_file, _seg_sig_key,
                                seg_workflow.model_name,
                                {"checkpoint": best_ckpt, "model_name": seg_workflow.model_name},
                            )
                            self._log(f"[SegCache] Saved checkpoint to persistent cache: {best_ckpt}")
                            # also update in-memory so later folds in same run can reuse
                            _seg_disk_cache.setdefault(_seg_sig_key, {})[seg_workflow.model_name] = {
                                "checkpoint": best_ckpt
                            }
                        _dump_meta()
                else:
                    self._log("[Segmentation] Warning: no annotated training videos found; skipping training phase.")
                    _record_stage_skip(
                        "segmentation_train",
                        "segmentation",
                        "no annotated training videos",
                        {"model": seg_workflow.model_name},
                    )
                    seg_workflow.load_checkpoint(inference_ckpt)
            else:
                self._log("[Segmentation] Training disabled via config; skipping training phase.")
                _record_stage_skip(
                    "segmentation_train",
                    "segmentation",
                    "disabled via config",
                    {"model": seg_workflow.model_name},
                )
                seg_workflow.load_checkpoint(inference_ckpt)
            # Run inference only if we have predictions and a model object
            test_video_paths = sorted({vp for model_map in test_predictions.values() for vp in model_map.keys()})
            test_annotations = _load_annotations_for_videos(test_video_paths)
            seg_viz_cfg = (self.cfg.get("evaluation", {}) or {}).get("visualize", {}) or {}
            seg_model_name = getattr(seg_workflow, "model_name", "segmentation_model")
            predictions_root = os.path.join(seg_results_root, "predictions", seg_model_name)
            os.makedirs(predictions_root, exist_ok=True)
            with stage_scope(
                "segmentation_infer",
                "segmentation",
                {
                    "model": seg_model_name,
                    "detector_models": list(test_predictions.keys()),
                    "predictions_root": predictions_root,
                },
            ) as stage_entry:
                def _augment_detection_visuals_with_seg_roi(det_vis_dir: str, roi_trace_path: str, model_label: str) -> None:
                    cv2 = None
                    try:
                        import cv2 as _cv2  # type: ignore
                        cv2 = _cv2
                    except Exception:
                        return
                    try:
                        if not os.path.isdir(det_vis_dir) or not os.path.exists(roi_trace_path):
                            return
                        with open(roi_trace_path, "r", encoding="utf-8") as f:
                            trace = json.load(f) or {}
                        if not isinstance(trace, dict) or not trace:
                            return

                        trace_map: Dict[int, Dict[str, Any]] = {}
                        for key, value in trace.items():
                            try:
                                frame_idx = int(key)
                            except Exception:
                                continue
                            if isinstance(value, dict):
                                trace_map[frame_idx] = value
                        if not trace_map:
                            return

                        for fname in os.listdir(det_vis_dir):
                            if not (fname.startswith("frame_") and fname.endswith(".jpg")):
                                continue
                            try:
                                frame_idx = int(fname[len("frame_") : len("frame_") + 6])
                            except Exception:
                                continue
                            row = trace_map.get(frame_idx)
                            if not row:
                                continue
                            img_path = os.path.join(det_vis_dir, fname)
                            img = cv2.imread(img_path)
                            if img is None:
                                continue

                            raw_bbox = row.get("bbox")
                            try:
                                x, y, w, h = map(float, raw_bbox)
                            except Exception:
                                continue
                            if w <= 1.0 or h <= 1.0:
                                continue

                            is_fallback = bool(row.get("is_fallback", False))
                            bbox_source = str(row.get("bbox_source", "unknown") or "unknown")
                            color = (255, 0, 0)
                            if is_fallback:
                                _draw_dashed_rectangle(img, (x, y, w, h), color, thickness=2, dash=10)
                            else:
                                cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
                            label = f"{model_label} final [{bbox_source}]"
                            if is_fallback:
                                label = f"{model_label} final-fallback [{bbox_source}]"
                            cv2.putText(
                                img,
                                label,
                                (int(x), max(0, int(y) - 24)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                color,
                                1,
                                cv2.LINE_AA,
                            )
                            cv2.imwrite(img_path, img)
                    except Exception:
                        return

                def _draw_dashed_rectangle(img: Any, bbox: Sequence[float], color: Sequence[int], thickness: int = 2, dash: int = 10) -> None:
                    try:
                        import cv2  # type: ignore
                    except Exception:
                        return
                    try:
                        x, y, w, h = map(float, bbox)
                    except Exception:
                        return
                    if w <= 1.0 or h <= 1.0:
                        return
                    x1, y1 = int(round(x)), int(round(y))
                    x2, y2 = int(round(x + w)), int(round(y + h))
                    segments = [
                        ((x1, y1), (x2, y1)),
                        ((x2, y1), (x2, y2)),
                        ((x2, y2), (x1, y2)),
                        ((x1, y2), (x1, y1)),
                    ]
                    for (sx, sy), (ex, ey) in segments:
                        dx = ex - sx
                        dy = ey - sy
                        length = max(abs(dx), abs(dy))
                        if length <= 0:
                            continue
                        step = max(2, int(dash))
                        for offset in range(0, length, step * 2):
                            t0 = float(offset) / float(length)
                            t1 = float(min(length, offset + step)) / float(length)
                            p0 = (int(round(sx + dx * t0)), int(round(sy + dy * t0)))
                            p1 = (int(round(sx + dx * t1)), int(round(sy + dy * t1)))
                            cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)

                def _save_detection_comparison_visuals(
                    video_path: str,
                    raw_preds: Sequence[FramePrediction],
                    roi_trace_path: str,
                    gt: Dict[str, Any],
                    output_root: str,
                    sample_limit: int,
                ) -> None:
                    try:
                        import cv2  # type: ignore
                    except Exception:
                        return
                    try:
                        if not os.path.exists(roi_trace_path):
                            return
                        with open(roi_trace_path, "r", encoding="utf-8") as f:
                            trace = json.load(f) or {}
                    except Exception:
                        return
                    if not isinstance(trace, dict) or not trace:
                        return

                    trace_map: Dict[int, Dict[str, Any]] = {}
                    for key, value in trace.items():
                        try:
                            frame_idx = int(key)
                        except Exception:
                            continue
                        if isinstance(value, dict):
                            trace_map[frame_idx] = value
                    if not trace_map:
                        return

                    raw_map: Dict[int, Dict[str, Any]] = {}
                    for pred in raw_preds or []:
                        fi = int(pred.frame_index)
                        if fi in raw_map:
                            continue
                        raw_map[fi] = {
                            "bbox": list(pred.bbox) if getattr(pred, "bbox", None) is not None else None,
                            "fallback": bool(getattr(pred, "is_fallback", False)),
                            "bbox_source": str(getattr(pred, "bbox_source", "detector") or "detector"),
                        }

                    gt_frames_sorted = sorted(int(fi) for fi, boxes in (gt.get("frames", {}) or {}).items() if boxes)
                    if not gt_frames_sorted:
                        return

                    if sample_limit > 0 and len(gt_frames_sorted) > sample_limit:
                        if sample_limit == 1:
                            selected_frames = [gt_frames_sorted[len(gt_frames_sorted) // 2]]
                        else:
                            last_idx = len(gt_frames_sorted) - 1
                            selected_positions = sorted({
                                int(round(i * last_idx / max(1, sample_limit - 1)))
                                for i in range(sample_limit)
                            })
                            selected_frames = [gt_frames_sorted[pos] for pos in selected_positions]
                    else:
                        selected_frames = gt_frames_sorted

                    final_vs_gt_dir = os.path.join(output_root, "final_vs_gt")
                    raw_vs_final_dir = os.path.join(output_root, "raw_vs_final")
                    os.makedirs(final_vs_gt_dir, exist_ok=True)
                    os.makedirs(raw_vs_final_dir, exist_ok=True)

                    cap = cv2.VideoCapture(video_path)
                    try:
                        for fi in selected_frames:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                continue

                            trace_row = trace_map.get(fi) or {}
                            final_bbox = trace_row.get("bbox")
                            final_source = str(trace_row.get("bbox_source", "unknown") or "unknown")
                            raw_entry = raw_map.get(fi)
                            gt_boxes = gt.get("frames", {}).get(fi, []) or []

                            final_img = frame.copy()
                            for gtb in gt_boxes:
                                try:
                                    x, y, w, h = map(float, gtb)
                                except Exception:
                                    continue
                                cv2.rectangle(final_img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
                            if isinstance(final_bbox, (list, tuple)) and len(final_bbox) == 4:
                                x, y, w, h = map(float, final_bbox)
                                cv2.rectangle(final_img, (int(x), int(y)), (int(x + w), int(y + h)), (255, 0, 0), 2)
                                cv2.putText(
                                    final_img,
                                    f"final->seg [{final_source}]",
                                    (int(x), max(0, int(y) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 0, 0),
                                    1,
                                    cv2.LINE_AA,
                                )
                            else:
                                cv2.putText(
                                    final_img,
                                    "final->seg: no bbox",
                                    (10, 24),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (255, 0, 0),
                                    2,
                                    cv2.LINE_AA,
                                )
                            cv2.imwrite(os.path.join(final_vs_gt_dir, f"frame_{fi:06d}.jpg"), final_img)

                            compare_img = frame.copy()
                            if isinstance(final_bbox, (list, tuple)) and len(final_bbox) == 4:
                                x, y, w, h = map(float, final_bbox)
                                cv2.rectangle(compare_img, (int(x), int(y)), (int(x + w), int(y + h)), (255, 0, 0), 2)
                                cv2.putText(
                                    compare_img,
                                    f"final->seg [{final_source}]",
                                    (int(x), max(0, int(y) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 0, 0),
                                    1,
                                    cv2.LINE_AA,
                                )
                            if raw_entry and isinstance(raw_entry.get("bbox"), (list, tuple)) and len(raw_entry["bbox"]) == 4:
                                _draw_dashed_rectangle(compare_img, raw_entry["bbox"], (0, 165, 255), thickness=2, dash=10)
                                raw_source = str(raw_entry.get("bbox_source", "detector") or "detector")
                                raw_label = "raw detector"
                                if bool(raw_entry.get("fallback")):
                                    raw_label = f"raw fallback [{raw_source}]"
                                x, y, _, _ = map(float, raw_entry["bbox"])
                                cv2.putText(
                                    compare_img,
                                    raw_label,
                                    (int(x), max(0, int(y) - 22)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (0, 165, 255),
                                    1,
                                    cv2.LINE_AA,
                                )
                            else:
                                cv2.putText(
                                    compare_img,
                                    "raw detector: no output",
                                    (10, 24),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (0, 165, 255),
                                    2,
                                    cv2.LINE_AA,
                                )
                            cv2.imwrite(os.path.join(raw_vs_final_dir, f"frame_{fi:06d}.jpg"), compare_img)
                    finally:
                        cap.release()
                    try:
                        if not os.path.isdir(det_vis_dir) or not os.path.exists(roi_trace_path):
                            return
                        with open(roi_trace_path, "r", encoding="utf-8") as f:
                            trace = json.load(f) or {}
                        if not isinstance(trace, dict) or not trace:
                            return
                        # Build a lookup frame_index(int) -> row
                        trace_map: Dict[int, Dict[str, Any]] = {}
                        for k, v in trace.items():
                            try:
                                fi = int(k)
                            except Exception:
                                continue
                            if isinstance(v, dict):
                                trace_map[fi] = v
                        if not trace_map:
                            return

                        for fname in os.listdir(det_vis_dir):
                            if not (fname.startswith("frame_") and fname.endswith(".jpg")):
                                continue
                            try:
                                fi = int(fname[len("frame_") : len("frame_") + 6])
                            except Exception:
                                continue
                            row = trace_map.get(fi)
                            if not row:
                                continue
                    except Exception:
                        return

                def _roi_trace_fallback_stats(
                    roi_trace_path: str,
                    frame_indices: Optional[Sequence[int]] = None,
                ) -> Optional[Dict[str, float]]:
                    try:
                        if not os.path.exists(roi_trace_path):
                            return None
                        with open(roi_trace_path, "r", encoding="utf-8") as f:
                            trace = json.load(f) or {}
                        return compute_roi_fallback_stats_from_trace(trace, frame_indices=frame_indices)
                    except Exception:
                        return None

                def _gt_detection_eval_frame_indices(gt_payload: Dict[str, Any]) -> List[int]:
                    frames = (gt_payload or {}).get("frames", {}) or {}
                    out: List[int] = []
                    if not isinstance(frames, dict):
                        return out
                    for fi_raw, boxes in frames.items():
                        try:
                            fi = int(fi_raw)
                        except Exception:
                            continue
                        if boxes:
                            out.append(fi)
                    return sorted(set(out))

                def _scoped_roi_fallback_stats(
                    eval_stats: Optional[Dict[str, float]],
                    all_stats: Optional[Dict[str, float]],
                ) -> Optional[Dict[str, float]]:
                    scoped: Dict[str, float] = {}
                    if isinstance(eval_stats, dict):
                        eval_total = float(eval_stats.get("roi_total_frames", 0.0))
                        eval_fallback = float(eval_stats.get("roi_fallback_frames", 0.0))
                        eval_rate = float(eval_stats.get("roi_fallback_rate", 0.0))
                        scoped.update({
                            "roi_total_frames": eval_total,
                            "roi_fallback_frames": eval_fallback,
                            "roi_fallback_rate": eval_rate,
                            "roi_eval_total_frames": eval_total,
                            "roi_eval_fallback_frames": eval_fallback,
                            "roi_eval_fallback_rate": eval_rate,
                        })
                    if isinstance(all_stats, dict):
                        all_total = float(all_stats.get("roi_total_frames", 0.0))
                        all_fallback = float(all_stats.get("roi_fallback_frames", 0.0))
                        all_rate = float(all_stats.get("roi_fallback_rate", 0.0))
                        scoped.update({
                            "roi_all_total_frames": all_total,
                            "roi_all_fallback_frames": all_fallback,
                            "roi_all_fallback_rate": all_rate,
                        })
                    return scoped or None

                def _bbox_iou_eval(a: Sequence[float], b: Sequence[float]) -> float:
                    try:
                        ax, ay, aw, ah = map(float, a)
                        bx, by, bw, bh = map(float, b)
                    except Exception:
                        return 0.0
                    x1 = max(ax, bx)
                    y1 = max(ay, by)
                    x2 = min(ax + aw, bx + bw)
                    y2 = min(ay + ah, by + bh)
                    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    ua = aw * ah + bw * bh - inter
                    return float(inter / ua) if ua > 0.0 else 0.0

                def _center_error_eval(a: Sequence[float], b: Sequence[float]) -> float:
                    ax, ay, aw, ah = map(float, a)
                    bx, by, bw, bh = map(float, b)
                    acx, acy = ax + aw / 2.0, ay + ah / 2.0
                    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
                    return float(math.hypot(acx - bcx, acy - bcy))

                def _valid_bbox(raw_bbox: Any) -> Optional[Tuple[float, float, float, float]]:
                    try:
                        x, y, w, h = map(float, raw_bbox)
                    except Exception:
                        return None
                    if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(w) or not math.isfinite(h):
                        return None
                    if w <= 0.0 or h <= 0.0:
                        return None
                    return (x, y, w, h)

                def _det_counts_ap_from_pred_map(
                    pred_map: Dict[int, Tuple[float, float, float, float]],
                    gt_frames_map: Dict[int, List[Tuple[float, float, float, float]]],
                    thr: float,
                ) -> Dict[str, float]:
                    gt_frames = {fi for fi, boxes in gt_frames_map.items() if boxes}
                    all_frames = gt_frames | set(pred_map.keys())
                    tp = fp = fn = 0
                    for fi in all_frames:
                        has_gt = fi in gt_frames
                        has_pred = fi in pred_map
                        if has_gt and has_pred:
                            gtb = gt_frames_map.get(fi, [None])[0]
                            if gtb is None:
                                fp += 1
                            else:
                                iou = _bbox_iou_eval(pred_map[fi], gtb)
                                if iou >= thr:
                                    tp += 1
                                else:
                                    fp += 1
                        elif has_gt and not has_pred:
                            fn += 1
                        elif has_pred and not has_gt:
                            fp += 1
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    return {
                        "tp": float(tp),
                        "fp": float(fp),
                        "fn": float(fn),
                        "precision": float(precision),
                        "recall": float(recall),
                        "ap": float(precision),
                    }

                def _evaluate_roi_trace_detection_metrics(
                    trace: Dict[str, Any],
                    gt: Dict[str, Any],
                ) -> Dict[str, Any]:
                    frames_gt_raw = gt.get("frames", {}) or {}
                    gt_frames_map: Dict[int, List[Tuple[float, float, float, float]]] = {}
                    for fi_raw, boxes in frames_gt_raw.items():
                        try:
                            fi = int(fi_raw)
                        except Exception:
                            continue
                        parsed_boxes: List[Tuple[float, float, float, float]] = []
                        for box in boxes or []:
                            vb = _valid_bbox(box)
                            if vb is not None:
                                parsed_boxes.append(vb)
                        gt_frames_map[fi] = parsed_boxes

                    pred_map: Dict[int, Tuple[float, float, float, float]] = {}
                    for fi_raw, row in (trace or {}).items():
                        try:
                            fi = int(fi_raw)
                        except Exception:
                            continue
                        if not isinstance(row, dict):
                            continue
                        vb = _valid_bbox(row.get("bbox"))
                        if vb is not None:
                            pred_map[fi] = vb

                    gt_frames_nonempty = sorted(fi for fi, boxes in gt_frames_map.items() if boxes)
                    unique_pred_frames = sorted(set(pred_map.keys()))
                    matched_frames = len(set(gt_frames_nonempty) & set(unique_pred_frames))
                    total_gt_frames = len(gt_frames_nonempty)
                    total_pred_frames = len(unique_pred_frames)
                    coverage_ratio = (matched_frames / total_gt_frames) if total_gt_frames > 0 else 0.0
                    gt_frame_range = [min(gt_frames_nonempty), max(gt_frames_nonempty)] if gt_frames_nonempty else [None, None]
                    pred_frame_range = [min(unique_pred_frames), max(unique_pred_frames)] if unique_pred_frames else [None, None]
                    suggested_offset = None
                    if gt_frames_nonempty and unique_pred_frames:
                        suggested_offset = int(gt_frames_nonempty[0]) - int(unique_pred_frames[0])

                    ious: List[float] = []
                    ces: List[float] = []
                    for fi in gt_frames_nonempty:
                        pb = pred_map.get(fi)
                        if pb is None:
                            continue
                        gtb = gt_frames_map.get(fi, [None])[0]
                        if gtb is None:
                            continue
                        ious.append(_bbox_iou_eval(pb, gtb))
                        ces.append(_center_error_eval(pb, gtb))

                    success_auc = 0.0
                    if ious:
                        thresholds = [i / 100.0 for i in range(0, 101)]
                        total = float(len(ious))
                        success_rates = [sum(1 for val in ious if val >= thr) / total for thr in thresholds]
                        success_auc = float(sum(success_rates) / len(success_rates))

                    det50 = _det_counts_ap_from_pred_map(pred_map, gt_frames_map, 0.5)
                    det75 = _det_counts_ap_from_pred_map(pred_map, gt_frames_map, 0.75)
                    drift_rate = 0.0
                    if len(ces) > 1:
                        drift_rate = float(
                            sum(abs(ces[idx] - ces[idx - 1]) for idx in range(1, len(ces))) / (len(ces) - 1)
                        )

                    iou_mean = float(sum(ious) / len(ious)) if ious else 0.0
                    iou_std = float((sum((x - iou_mean) ** 2 for x in ious) / len(ious)) ** 0.5) if ious else 0.0
                    ce_mean = float(sum(ces) / len(ces)) if ces else 0.0
                    ce_std = float((sum((x - ce_mean) ** 2 for x in ces) / len(ces)) ** 0.5) if ces else 0.0
                    return {
                        "frames_count": int(len(ious)),
                        "iou_mean": iou_mean,
                        "iou_std": iou_std,
                        "ce_mean": ce_mean,
                        "ce_std": ce_std,
                        "success_rate_50": float(det50["ap"]),
                        "success_rate_75": float(det75["ap"]),
                        "success_auc": float(success_auc),
                        "fps": 0.0,
                        "drift_rate": float(drift_rate),
                        "count": int(len(ious)),
                        "sum_iou": float(sum(ious)),
                        "sum_iou_sq": float(sum(x * x for x in ious)),
                        "sum_ce": float(sum(ces)),
                        "sum_ce_sq": float(sum(x * x for x in ces)),
                        "tp_50": int(det50["tp"]),
                        "fp_50": int(det50["fp"]),
                        "fn_50": int(det50["fn"]),
                        "tp_75": int(det75["tp"]),
                        "fp_75": int(det75["fp"]),
                        "fn_75": int(det75["fn"]),
                        "debug_total_gt_frames": int(total_gt_frames),
                        "debug_total_pred_frames": int(total_pred_frames),
                        "debug_matched_frames": int(matched_frames),
                        "debug_coverage_ratio": float(coverage_ratio),
                        "debug_gt_frame_range": gt_frame_range,
                        "debug_pred_frame_range": pred_frame_range,
                        "debug_suggested_constant_offset": suggested_offset,
                        "metrics_source": "segmentation_roi_trace_interpolated",
                    }

                def _aggregate_corrected_detection_metrics(
                    per_video: Dict[str, Dict[str, Any]],
                    infer_stats: Optional[Dict[str, Dict[str, float]]] = None,
                    model_name_for_fps: str = "",
                ) -> Optional[Dict[str, Any]]:
                    if not per_video:
                        return None
                    total_count = 0
                    sum_iou = 0.0
                    sum_iou_sq = 0.0
                    sum_ce = 0.0
                    sum_ce_sq = 0.0
                    tp50 = fp50 = fn50 = 0
                    tp75 = fp75 = fn75 = 0
                    sum_success_auc = 0.0
                    success_auc_videos = 0
                    sum_drift = 0.0
                    drift_samples = 0
                    for sm in per_video.values():
                        total_count += int(sm.get("count", 0))
                        sum_iou += float(sm.get("sum_iou", 0.0))
                        sum_iou_sq += float(sm.get("sum_iou_sq", 0.0))
                        sum_ce += float(sm.get("sum_ce", 0.0))
                        sum_ce_sq += float(sm.get("sum_ce_sq", 0.0))
                        tp50 += int(sm.get("tp_50", 0))
                        fp50 += int(sm.get("fp_50", 0))
                        fn50 += int(sm.get("fn_50", 0))
                        tp75 += int(sm.get("tp_75", 0))
                        fp75 += int(sm.get("fp_75", 0))
                        fn75 += int(sm.get("fn_75", 0))
                        if "success_auc" in sm:
                            sum_success_auc += float(sm.get("success_auc", 0.0))
                            success_auc_videos += 1
                        if "drift_rate" in sm:
                            sum_drift += float(sm.get("drift_rate", 0.0))
                            drift_samples += 1

                    n = max(1, int(total_count))
                    iou_mean = sum_iou / n
                    iou_std = max(0.0, sum_iou_sq / n - iou_mean * iou_mean) ** 0.5
                    ce_mean = sum_ce / n
                    ce_std = max(0.0, sum_ce_sq / n - ce_mean * ce_mean) ** 0.5
                    sr50 = (tp50 / (tp50 + fp50)) if (tp50 + fp50) > 0 else 0.0
                    sr75 = (tp75 / (tp75 + fp75)) if (tp75 + fp75) > 0 else 0.0
                    success_auc = (sum_success_auc / success_auc_videos) if success_auc_videos > 0 else 0.0
                    drift_rate = (sum_drift / drift_samples) if drift_samples > 0 else 0.0

                    fps = 0.0
                    if infer_stats and model_name_for_fps:
                        st = infer_stats.get(model_name_for_fps) or {}
                        infer_time = float(st.get("time", 0.0))
                        infer_frames = float(st.get("frames", 0.0))
                        fps = (infer_frames / infer_time) if infer_time > 0.0 else 0.0

                    return {
                        "frames_count": int(n),
                        "iou_mean": float(iou_mean),
                        "iou_std": float(iou_std),
                        "ce_mean": float(ce_mean),
                        "ce_std": float(ce_std),
                        "success_rate_50": float(sr50),
                        "success_rate_75": float(sr75),
                        "success_auc": float(success_auc),
                        "fps": float(fps),
                        "drift_rate": float(drift_rate),
                        "metrics_source": "segmentation_roi_trace_interpolated",
                    }

                def _replace_detection_metrics_with_corrected(
                    model_label: str,
                    per_video_corrected: Dict[str, Dict[str, Any]],
                    dataset_corrected: Dict[str, Any],
                ) -> None:
                    if not dataset_corrected:
                        return
                    try:
                        for vp, sm in per_video_corrected.items():
                            _subj_id = os.path.basename(os.path.dirname(vp))
                            _vid_stem = os.path.splitext(os.path.basename(vp))[0]
                            vid_key = os.path.join(_subj_id, _vid_stem)
                            det_vid_summary = os.path.join(detection_test_dir, "metrics", vid_key, "summary.json")
                            if not os.path.exists(det_vid_summary):
                                continue
                            try:
                                with open(det_vid_summary, "r", encoding="utf-8") as f:
                                    data = json.load(f) or {}
                            except Exception:
                                data = {}
                            if not isinstance(data, dict):
                                data = {}
                            model_metrics = data.get(model_label)
                            if not isinstance(model_metrics, dict):
                                model_metrics = {}
                            model_metrics.update(sm)
                            data[model_label] = model_metrics
                            with open(det_vid_summary, "w", encoding="utf-8") as f:
                                json.dump(data, f, ensure_ascii=False, indent=2)

                        det_ds_summary = os.path.join(detection_test_dir, "metrics", "summary.json")
                        ds: Dict[str, Any] = {}
                        if os.path.exists(det_ds_summary):
                            try:
                                with open(det_ds_summary, "r", encoding="utf-8") as f:
                                    ds = json.load(f) or {}
                            except Exception:
                                ds = {}
                        if not isinstance(ds, dict):
                            ds = {}
                        model_summary = ds.get(model_label)
                        if not isinstance(model_summary, dict):
                            model_summary = {}
                        model_summary.update(dataset_corrected)
                        ds[model_label] = model_summary
                        with open(det_ds_summary, "w", encoding="utf-8") as f:
                            json.dump(ds, f, ensure_ascii=False, indent=2)

                        try:
                            test_stage = stage_metrics_collector.get("test", {}).get("summary")
                            if isinstance(test_stage, dict):
                                stage_model_summary = test_stage.get(model_label)
                                if not isinstance(stage_model_summary, dict):
                                    stage_model_summary = {}
                                stage_model_summary.update(dataset_corrected)
                                test_stage[model_label] = stage_model_summary
                        except Exception:
                            pass
                    except Exception:
                        return

                def _inject_roi_fallback_metrics_into_detection(
                    model_label: str,
                    vid_key: str,
                    stats: Dict[str, float],
                ) -> None:
                    """Update detection metrics JSON files in-place for viewer consumption.

                    ``vid_key`` is ``subject_id/vid_stem`` for per-video files, or
                    empty string for the dataset-level summary.
                    """
                    try:
                        # Per-video summary.json
                        if vid_key:
                            det_vid_summary = os.path.join(detection_test_dir, "metrics", vid_key, "summary.json")
                            if os.path.exists(det_vid_summary):
                                try:
                                    with open(det_vid_summary, "r", encoding="utf-8") as f:
                                        data = json.load(f) or {}
                                except Exception:
                                    data = {}
                                if isinstance(data, dict):
                                    model_metrics = data.get(model_label)
                                    if isinstance(model_metrics, dict):
                                        model_metrics.update(stats)
                                        data[model_label] = model_metrics
                                        with open(det_vid_summary, "w", encoding="utf-8") as f:
                                            json.dump(data, f, ensure_ascii=False, indent=2)
                        # Dataset-level summary.json. Only update this with an
                        # already aggregated dataset statistic; per-video stats
                        # are written exclusively to the per-video summary.
                        det_ds_summary = os.path.join(detection_test_dir, "metrics", "summary.json")
                        if not vid_key and os.path.exists(det_ds_summary):
                            try:
                                with open(det_ds_summary, "r", encoding="utf-8") as f:
                                    ds = json.load(f) or {}
                            except Exception:
                                ds = {}
                            if isinstance(ds, dict):
                                mm = ds.get(model_label)
                                if isinstance(mm, dict):
                                    mm.update(stats)
                                    ds[model_label] = mm
                                    with open(det_ds_summary, "w", encoding="utf-8") as f:
                                        json.dump(ds, f, ensure_ascii=False, indent=2)
                    except Exception:
                        return

                seg_cache_cfg = self.cfg.get("inference_cache", {})
                if not isinstance(seg_cache_cfg, dict):
                    seg_cache_cfg = {}
                seg_infer_cache_enabled = bool(seg_cache_cfg.get("segmentation", seg_cache_cfg.get("enabled", True)))

                def _seg_preproc_desc(preprocs_seq: Sequence[Any]) -> List[str]:
                    return [type(p).__name__ for p in (preprocs_seq or [])]

                def _seg_inference_config_signature(raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
                    cfg = dict(raw_cfg or {})
                    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
                    keys = (
                        "padding_inference",
                        "threshold",
                        "target_size",
                        "input_size",
                        "detection_conf_threshold",
                        "missing_roi_interpolation",
                        "device",
                    )
                    return {
                        "model": model_cfg,
                        **{key: cfg.get(key) for key in keys if key in cfg},
                    }

                def _rounded_prediction_rows_for_seg_cache(
                    predictions: Sequence[FramePrediction],
                ) -> List[Dict[str, Any]]:
                    rows: List[Dict[str, Any]] = []

                    def _round_or_none(value: Any) -> Optional[float]:
                        if value is None:
                            return None
                        try:
                            num = float(value)
                        except Exception:
                            return None
                        if not math.isfinite(num):
                            return None
                        return round(num, 4)

                    for pred in sorted(predictions or [], key=lambda p: int(getattr(p, "frame_index", -1))):
                        try:
                            bbox = [round(float(v), 4) for v in getattr(pred, "bbox", (0.0, 0.0, 0.0, 0.0))]
                        except Exception:
                            bbox = [0.0, 0.0, 0.0, 0.0]
                        rows.append(
                            {
                                "frame_index": int(getattr(pred, "frame_index", -1)),
                                "bbox": bbox,
                                "score": _round_or_none(getattr(pred, "score", None)),
                                "confidence": _round_or_none(getattr(pred, "confidence", None)),
                                "fallback": bool(getattr(pred, "is_fallback", False)),
                                "bbox_source": str(getattr(pred, "bbox_source", "detector") or "detector"),
                            }
                        )
                    return rows

                def _segmentation_inference_cache_key(
                    *,
                    det_model_name: str,
                    video_path: str,
                    predictions: Sequence[FramePrediction],
                ) -> str:
                    pred_rows = _rounded_prediction_rows_for_seg_cache(predictions)
                    payload = {
                        "schema": 2,
                        "stage": "segmentation_inference",
                        "seg_model": str(seg_model_name),
                        "det_model": str(det_model_name),
                        "video": self._path_fingerprint(video_path),
                        "checkpoint": self._path_fingerprint(getattr(seg_workflow, "best_checkpoint", None)),
                        "seg_config": _seg_inference_config_signature(seg_cfg),
                        "preproc_scheme": str(scheme),
                        "global_preprocs": _seg_preproc_desc(getattr(seg_workflow, "preprocs", [])),
                        "roi_preprocs": _seg_preproc_desc(getattr(seg_workflow, "roi_preprocs", [])),
                        "prediction_hash": self._stable_hash_payload(pred_rows),
                    }
                    return self._stable_hash_payload(payload)

                def _segmentation_raw_accum_from_dir(output_dir: str) -> Dict[str, List[float]]:
                    accum: Dict[str, List[float]] = {"dice": [], "iou": [], "centroid": [], "fps": []}
                    per_frame = _read_json_file(os.path.join(output_dir, "metrics_per_frame.json"))
                    if isinstance(per_frame, dict):
                        for row in per_frame.values():
                            if not isinstance(row, dict):
                                continue
                            for key in ("dice", "iou", "centroid"):
                                val = row.get(key)
                                if val is None:
                                    continue
                                try:
                                    accum.setdefault(key, []).append(float(val))
                                except Exception:
                                    pass
                    metrics = _read_json_file(os.path.join(output_dir, "metrics.json"))
                    if isinstance(metrics, dict) and metrics.get("fps") is not None:
                        try:
                            accum.setdefault("fps", []).append(float(metrics["fps"]))
                        except Exception:
                            pass
                    return accum

                def _attach_cached_segmentation(output_dir: str, predictions: Sequence[FramePrediction]) -> bool:
                    trace = _read_json_file(os.path.join(output_dir, "roi_trace.json"))
                    if not isinstance(trace, dict):
                        return False
                    per_frame_metrics = _read_json_file(os.path.join(output_dir, "metrics_per_frame.json"))
                    if not isinstance(per_frame_metrics, dict):
                        per_frame_metrics = {}
                    by_frame: Dict[int, List[FramePrediction]] = {}
                    for pred in predictions or []:
                        try:
                            by_frame.setdefault(int(pred.frame_index), []).append(pred)
                        except Exception:
                            continue
                    if not by_frame:
                        return False
                    try:
                        import cv2  # type: ignore
                        import numpy as np  # type: ignore
                    except Exception:
                        return False
                    attached = False
                    for frame_idx, frame_preds in by_frame.items():
                        row = trace.get(str(frame_idx))
                        if not isinstance(row, dict):
                            continue
                        mask_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")
                        if not os.path.exists(mask_path):
                            continue
                        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                        if mask is None:
                            continue
                        stats = compute_mask_stats((mask > 0).astype(np.uint8) * 255)
                        roi_bbox = None
                        raw_roi_bbox = row.get("roi_bbox")
                        if isinstance(raw_roi_bbox, (list, tuple)) and len(raw_roi_bbox) == 4:
                            try:
                                roi_bbox = tuple(float(v) for v in raw_roi_bbox)
                            except Exception:
                                roi_bbox = None
                        metric_row = per_frame_metrics.get(str(frame_idx), {})
                        centroid_error = None
                        if isinstance(metric_row, dict) and metric_row.get("centroid") is not None:
                            try:
                                centroid_error = float(metric_row["centroid"])
                            except Exception:
                                centroid_error = None
                        seg = SegmentationData(
                            mask_path=mask_path,
                            stats=stats,
                            roi_bbox=roi_bbox,  # type: ignore[arg-type]
                            centroid_error_px=centroid_error,
                        )
                        for pred in frame_preds:
                            pred.segmentation = seg
                            if isinstance(row.get("bbox"), (list, tuple)) and len(row["bbox"]) == 4:
                                try:
                                    pred.bbox = tuple(float(v) for v in row["bbox"])  # type: ignore[assignment]
                                except Exception:
                                    pass
                            try:
                                pred.bbox_source = str(row.get("bbox_source", getattr(pred, "bbox_source", "detector")) or "detector")
                            except Exception:
                                pass
                            try:
                                pred.is_fallback = bool(row.get("is_fallback", getattr(pred, "is_fallback", False)))
                            except Exception:
                                pass
                        attached = True
                    return attached

                def _predict_dataset_with_segmentation_cache(
                    *,
                    det_model_name: str,
                    preds_by_video: Dict[str, List[FramePrediction]],
                    output_root: str,
                ) -> Dict[str, Any]:
                    cached_metrics: Dict[str, Dict[str, Any]] = {}
                    uncached: Dict[str, List[FramePrediction]] = {}
                    cache_dirs_by_video: Dict[str, str] = {}

                    for video_path, preds in preds_by_video.items():
                        out_dir_video = _build_prediction_output_dir(output_root, video_path)
                        cache_key = _segmentation_inference_cache_key(
                            det_model_name=det_model_name,
                            video_path=video_path,
                            predictions=preds,
                        )
                        cache_dir = self._inference_cache_dir("segmentation", cache_key)
                        cache_dirs_by_video[video_path] = cache_dir
                        miss_reason = ""
                        if not seg_infer_cache_enabled:
                            miss_reason = "disabled"
                        elif not os.path.exists(os.path.join(cache_dir, "metrics.json")):
                            miss_reason = "missing metrics.json"
                        elif not os.path.exists(os.path.join(cache_dir, "roi_trace.json")):
                            miss_reason = "missing roi_trace.json"
                        if (
                            seg_infer_cache_enabled
                            and os.path.exists(os.path.join(cache_dir, "metrics.json"))
                            and os.path.exists(os.path.join(cache_dir, "roi_trace.json"))
                            and self._copy_tree_contents(cache_dir, out_dir_video)
                            and _attach_cached_segmentation(out_dir_video, preds)
                        ):
                            metrics = _read_json_file(os.path.join(out_dir_video, "metrics.json"))
                            cached_metrics[video_path] = metrics if isinstance(metrics, dict) else {}
                            self._log(
                                f"[SegInferCache] Hit | seg_model={seg_model_name} det_model={det_model_name} "
                                f"video={os.path.basename(video_path)}",
                                to_console=(tqdm is None),
                            )
                        else:
                            if seg_infer_cache_enabled and not miss_reason:
                                miss_reason = "copy/attach failed"
                            self._log(
                                f"[SegInferCache] Miss | reason={miss_reason or 'unknown'} "
                                f"key={cache_key[:12]} seg_model={seg_model_name} det_model={det_model_name} "
                                f"video={os.path.basename(video_path)}",
                                to_console=False,
                            )
                            uncached[video_path] = preds

                    if uncached:
                        seg_workflow.predict_dataset(
                            uncached,
                            output_root,
                            gt_annotations=test_annotations,
                            viz_settings=seg_viz_cfg,
                        )
                        if seg_infer_cache_enabled:
                            for video_path, preds in uncached.items():
                                out_dir_video = _build_prediction_output_dir(output_root, video_path)
                                if _attach_cached_segmentation(out_dir_video, preds):
                                    cache_dir = cache_dirs_by_video.get(video_path)
                                    if cache_dir:
                                        try:
                                            if os.path.exists(cache_dir):
                                                shutil.rmtree(cache_dir)
                                            os.makedirs(os.path.dirname(cache_dir), exist_ok=True)
                                            shutil.copytree(out_dir_video, cache_dir)
                                            manifest = {
                                                "schema": 2,
                                                "cached_at": datetime.utcnow().isoformat() + "Z",
                                                "seg_model": str(seg_model_name),
                                                "det_model": str(det_model_name),
                                                "video": os.path.abspath(video_path),
                                                "cache_key": os.path.basename(cache_dir),
                                            }
                                            with open(os.path.join(cache_dir, "cache_manifest.json"), "w", encoding="utf-8") as f:
                                                json.dump(manifest, f, ensure_ascii=False, indent=2)
                                        except Exception:
                                            pass

                    metrics_by_video: Dict[str, Dict[str, Any]] = {}
                    dataset_accum: Dict[str, List[float]] = {"dice": [], "iou": [], "centroid": [], "fps": []}
                    for video_path in preds_by_video.keys():
                        out_dir_video = _build_prediction_output_dir(output_root, video_path)
                        metrics = _read_json_file(os.path.join(out_dir_video, "metrics.json"))
                        metrics_by_video[video_path] = metrics if isinstance(metrics, dict) else cached_metrics.get(video_path, {})
                        raw_accum = _segmentation_raw_accum_from_dir(out_dir_video)
                        for key, values in raw_accum.items():
                            if values:
                                dataset_accum.setdefault(key, []).extend(values)

                    summary = summarise_segmentation_metrics(dataset_accum)
                    return {"summary": summary, "videos": metrics_by_video}

                for model_name, preds_by_video in test_predictions.items():
                    out_dir_model = os.path.join(predictions_root, model_name)
                    os.makedirs(out_dir_model, exist_ok=True)
                    metrics_payload = _predict_dataset_with_segmentation_cache(
                        det_model_name=str(model_name),
                        preds_by_video=preds_by_video,
                        output_root=out_dir_model,
                    )

                    # Compute ROI fallback rate per video from roi_trace.json and inject into detection metrics.
                    # Also aggregate across dataset using total frames as denominator (micro-average).
                    roi_eval_total_sum = 0.0
                    roi_eval_fallback_sum = 0.0
                    roi_all_total_sum = 0.0
                    roi_all_fallback_sum = 0.0
                    try:
                        for vp in preds_by_video.keys():
                            _subj_id_seg = os.path.basename(os.path.dirname(vp))
                            vid_stem = os.path.splitext(os.path.basename(vp))[0]
                            roi_trace_path = os.path.join(out_dir_model, _subj_id_seg, vid_stem, "roi_trace.json")
                            gt_payload = test_annotations.get(vp, {}) or {}
                            eval_frame_indices = _gt_detection_eval_frame_indices(gt_payload)
                            eval_stats = _roi_trace_fallback_stats(
                                roi_trace_path,
                                frame_indices=eval_frame_indices or None,
                            )
                            all_stats = _roi_trace_fallback_stats(roi_trace_path)
                            stats = _scoped_roi_fallback_stats(eval_stats, all_stats)
                            if not stats:
                                continue
                            roi_eval_total_sum += float(stats.get("roi_eval_total_frames", 0.0))
                            roi_eval_fallback_sum += float(stats.get("roi_eval_fallback_frames", 0.0))
                            roi_all_total_sum += float(stats.get("roi_all_total_frames", 0.0))
                            roi_all_fallback_sum += float(stats.get("roi_all_fallback_frames", 0.0))
                            vid_key = os.path.join(_subj_id_seg, vid_stem)
                            _inject_roi_fallback_metrics_into_detection(str(model_name), vid_key, stats)
                    except Exception:
                        pass
                    if roi_eval_total_sum > 0.0 or roi_all_total_sum > 0.0:
                        ds_stats: Dict[str, float] = {}
                        if roi_eval_total_sum > 0.0:
                            ds_eval_rate = float(roi_eval_fallback_sum) / float(roi_eval_total_sum)
                            ds_stats.update({
                                "roi_total_frames": float(roi_eval_total_sum),
                                "roi_fallback_frames": float(roi_eval_fallback_sum),
                                "roi_fallback_rate": float(ds_eval_rate),
                                "roi_eval_total_frames": float(roi_eval_total_sum),
                                "roi_eval_fallback_frames": float(roi_eval_fallback_sum),
                                "roi_eval_fallback_rate": float(ds_eval_rate),
                            })
                        if roi_all_total_sum > 0.0:
                            ds_stats.update({
                                "roi_all_total_frames": float(roi_all_total_sum),
                                "roi_all_fallback_frames": float(roi_all_fallback_sum),
                                "roi_all_fallback_rate": float(roi_all_fallback_sum) / float(roi_all_total_sum),
                            })
                        _inject_roi_fallback_metrics_into_detection(str(model_name), "", ds_stats)
                        try:
                            test_stage = stage_metrics_collector.get("test", {}).get("summary")
                            if isinstance(test_stage, dict) and isinstance(test_stage.get(str(model_name)), dict):
                                test_stage[str(model_name)].update(ds_stats)
                        except Exception:
                            pass

                    corrected_per_video_metrics: Dict[str, Dict[str, Any]] = {}
                    try:
                        for vp in preds_by_video.keys():
                            _subj_id_seg = os.path.basename(os.path.dirname(vp))
                            vid_stem = os.path.splitext(os.path.basename(vp))[0]
                            roi_trace_path = os.path.join(out_dir_model, _subj_id_seg, vid_stem, "roi_trace.json")
                            if not os.path.exists(roi_trace_path):
                                continue
                            try:
                                with open(roi_trace_path, "r", encoding="utf-8") as f:
                                    trace_payload = json.load(f) or {}
                            except Exception:
                                continue
                            if not isinstance(trace_payload, dict) or not trace_payload:
                                continue
                            gt_payload = test_annotations.get(vp, {}) or {}
                            corrected_summary = _evaluate_roi_trace_detection_metrics(trace_payload, gt_payload)
                            corrected_per_video_metrics[vp] = corrected_summary
                    except Exception:
                        corrected_per_video_metrics = {}

                    corrected_dataset_summary = _aggregate_corrected_detection_metrics(
                        corrected_per_video_metrics,
                        model_name_for_fps=str(model_name),
                    )
                    if corrected_dataset_summary:
                        _replace_detection_metrics_with_corrected(
                            str(model_name),
                            corrected_per_video_metrics,
                            corrected_dataset_summary,
                        )

                    # Post-process detection visualization JPGs to include ROI bbox derived from previous segmentation.
                    try:
                        for vp in preds_by_video.keys():
                            _subj_id_seg = os.path.basename(os.path.dirname(vp))
                            vid_stem = os.path.splitext(os.path.basename(vp))[0]
                            det_vis_dir = _per_video_artifact_dir(
                                os.path.join(detection_test_dir, "visualizations"),
                                _subj_id_seg,
                                vid_stem,
                            )
                            compare_vis_dir = _per_video_artifact_dir(
                                os.path.join(detection_test_dir, "visualizations_compare", str(model_name)),
                                _subj_id_seg,
                                vid_stem,
                            )
                            roi_trace_path = os.path.join(out_dir_model, _subj_id_seg, vid_stem, "roi_trace.json")
                            _augment_detection_visuals_with_seg_roi(det_vis_dir, roi_trace_path, str(model_name))
                            _save_detection_comparison_visuals(
                                video_path=vp,
                                raw_preds=(raw_test_predictions.get(model_name, {}) or {}).get(vp, []) or [],
                                roi_trace_path=roi_trace_path,
                                gt=test_annotations.get(vp, {}) or {},
                                output_root=compare_vis_dir,
                                sample_limit=int(seg_viz_cfg["samples"]) if "samples" in seg_viz_cfg else 8,
                            )
                    except Exception:
                        pass
                    summary_metrics = metrics_payload.get("summary", {})
                    per_video_metrics = metrics_payload.get("videos", {})
                    if per_video_metrics:
                        try:
                            with open(os.path.join(out_dir_model, "metrics_per_video.json"), "w", encoding="utf-8") as f:
                                json.dump(per_video_metrics, f, ensure_ascii=False, indent=2)
                        except Exception:
                            pass
                    seg_metrics_by_model.setdefault(seg_model_name, {})[model_name] = summary_metrics
                    if summary_metrics:
                        summary_text = ", ".join(f"{k}={v:.4f}" for k, v in summary_metrics.items())
                    else:
                        summary_text = "no metrics"
                    self._log(
                        f"[Segmentation] Summary metrics | seg_model={seg_model_name} det_model={model_name}: {summary_text}",
                        to_console=(tqdm is None),
                    )
                if seg_metrics_by_model:
                    seg_summary_path = os.path.join(seg_results_root, "metrics_summary.json")
                    with open(seg_summary_path, "w", encoding="utf-8") as f:
                        json.dump(seg_metrics_by_model, f, ensure_ascii=False, indent=2)
                    stage_entry["metrics"] = seg_metrics_by_model
                    stage_entry.setdefault("artifacts", {})["summary_path"] = seg_summary_path
                    stage_entry.setdefault("artifacts", {})["predictions_root"] = predictions_root
                _dump_meta()
                _seg_release = self._cleanup_experiment_runtime(
                    objects=[seg_workflow],
                    clear_global_caches=False,
                )
                if _seg_release.get("released_objects"):
                    self._log(
                        "[Runtime] Released segmentation model after segmentation_infer "
                        f"(cuda_flushed={_seg_release['cuda_flushed']})",
                        to_console=False,
                    )

            clf_cfg = self.cfg.get("classification", {}) or {}
            clf_enabled = bool(clf_cfg.get("enabled", True))
            if clf_enabled:
                with stage_scope(
                    "classification",
                    "classification",
                    {"config": clf_cfg},
                ) as stage_entry:
                    try:
                        # --- Classification persistent cache ---
                        _clf_train_paths: List[str] = []
                        try:
                            _clf_train_paths = sorted({
                                train_ds[i]["video_path"]
                                for i in range(len(train_ds))
                                if isinstance(train_ds[i], dict) and "video_path" in train_ds[i]
                            })
                        except Exception:
                            pass
                        _clf_seg_model_hint = getattr(seg_workflow, "model_name", "unknown")
                        _runtime_preproc_steps: List[Dict[str, Any]] = []
                        for _step in exp.get("pipeline", []) or []:
                            if not isinstance(_step, dict):
                                continue
                            if _step.get("type") != "preproc":
                                continue
                            _runtime_preproc_steps.append(
                                {
                                    "name": _step.get("name"),
                                    "params": _step.get("params", {}),
                                }
                            )
                        _runtime_preprocessing = {
                            "scheme": scheme,
                            "preproc_steps": _runtime_preproc_steps,
                        }
                        _split_name = split_method_name
                        _clf_sig = _classification_signature(
                            clf_cfg,
                            _clf_train_paths,
                            _clf_seg_model_hint,
                            subject,
                            fold_idx,
                            runtime_preprocessing=_runtime_preprocessing,
                            split_name=_split_name,
                            schema_version=2,
                        )
                        _clf_sig_key = _clf_sig["key"]
                        _clf_model_key = (
                            f"{(clf_cfg.get('feature_extractor') or {}).get('name', 'fe')}"
                            f"_{(clf_cfg.get('classifier') or {}).get('name', 'clf')}"
                        )
                        _clf_cached_entry = (_clf_disk_cache.get(_clf_sig_key) or {}).get(_clf_model_key)
                        _clf_cache_legacy = False
                        if not isinstance(_clf_cached_entry, dict):
                            _clf_legacy_sig = _classification_signature(
                                clf_cfg,
                                _clf_train_paths,
                                _clf_seg_model_hint,
                                subject,
                                fold_idx,
                                schema_version=1,
                            )
                            _legacy_entry = (_clf_disk_cache.get(_clf_legacy_sig["key"]) or {}).get(_clf_model_key)
                            if isinstance(_legacy_entry, dict):
                                _clf_cached_entry = _legacy_entry
                                _clf_cache_legacy = True
                                self._log(
                                    "[ClfCache] Legacy classifier cache hit; using classifier.pkl only. "
                                    "A refreshed full-cache entry will be saved for future runs.",
                                    to_console=(tqdm is None),
                                )
                        _clf_cached_ckpt: Optional[str] = (
                            _clf_cached_entry.get("checkpoint")
                            if isinstance(_clf_cached_entry, dict) else None
                        )
                        _clf_cached_fe_state: Optional[str] = None
                        _clf_cached_summary: Optional[str] = None
                        _clf_cached_artefacts: Optional[str] = None
                        _clf_cached_feature_cfg: Optional[Dict[str, Any]] = None
                        if isinstance(_clf_cached_entry, dict) and not _clf_cache_legacy:
                            _clf_cached_fe_state = _clf_cached_entry.get("feature_extractor_state")
                            _clf_cached_summary = _clf_cached_entry.get("summary")
                            _clf_cached_artefacts = _clf_cached_entry.get("artefacts")
                            if _clf_cached_ckpt:
                                _clf_cached_dir = os.path.dirname(_clf_cached_ckpt)
                                if not _clf_cached_fe_state:
                                    _candidate = os.path.join(_clf_cached_dir, "feature_extractor_state.pkl")
                                    if os.path.exists(_candidate):
                                        _clf_cached_fe_state = _candidate
                                if not _clf_cached_summary:
                                    _candidate = os.path.join(_clf_cached_dir, "summary.json")
                                    if os.path.exists(_candidate):
                                        _clf_cached_summary = _candidate
                                if not _clf_cached_artefacts:
                                    _candidate = os.path.join(_clf_cached_dir, "artefacts.json")
                                    if os.path.exists(_candidate):
                                        _clf_cached_artefacts = _candidate
                            _cached_art = _read_json_file(_clf_cached_artefacts) if _clf_cached_artefacts else None
                            if isinstance(_cached_art, dict) and isinstance(_cached_art.get("feature_extractor_config"), dict):
                                _clf_cached_feature_cfg = _cached_art.get("feature_extractor_config")
                        stage_entry["cache"] = {
                            "signature": _clf_sig_key,
                            "model_key": _clf_model_key,
                            "legacy_hit": bool(_clf_cache_legacy),
                            "classifier_hit": bool(_clf_cached_ckpt and os.path.exists(_clf_cached_ckpt)),
                            "full_cache_ready": bool(
                                (not _clf_cache_legacy)
                                and _clf_cached_ckpt
                                and os.path.exists(_clf_cached_ckpt)
                                and _clf_cached_fe_state
                                and os.path.exists(_clf_cached_fe_state)
                                and isinstance(_clf_cached_feature_cfg, dict)
                            ),
                        }
                        if stage_entry["cache"]["full_cache_ready"]:
                            self._log(
                                f"[ClfCache] Full cache ready | model_key={_clf_model_key} | sig={_clf_sig_key[:16]}...",
                                to_console=(tqdm is None),
                            )
                        elif stage_entry["cache"]["classifier_hit"]:
                            self._log(
                                f"[ClfCache] Classifier-only cache hit | model_key={_clf_model_key} | sig={_clf_sig_key[:16]}...",
                                to_console=(tqdm is None),
                            )
                        _clf_cfg_runtime = copy.deepcopy(clf_cfg)
                        _fold_test_subjects = _dataset_subjects(test_ds)
                        _clf_cfg_runtime["runtime_context"] = {
                            "split_method": _split_name,
                            "loso_subject": subject,
                            "loso_test_subjects": _fold_test_subjects,
                            "fold": fold_idx + 1,
                        }
                        _clf_cfg_runtime["runtime_preprocessing"] = _runtime_preprocessing
                        _clf_result = run_subject_classification(
                            _clf_cfg_runtime,
                            self.dataset_root,
                            train_ds,
                            test_predictions,
                            out_dir,
                            self._log,
                            split_method=_split_name,
                            cached_classifier_path=_clf_cached_ckpt,
                            cached_feature_extractor_state_path=_clf_cached_fe_state,
                            cached_classification_summary_path=_clf_cached_summary,
                            cached_classification_artefacts_path=_clf_cached_artefacts,
                            cached_feature_extractor_config=_clf_cached_feature_cfg,
                        )
                        if isinstance(_clf_result, dict):
                            stage_entry["metrics"] = _clf_result
                        # Save newly produced classifier to cache
                        _clf_produced_pkl = os.path.join(out_dir, "classification", "classifier.pkl")
                        if os.path.exists(_clf_produced_pkl):
                            _clf_dir = os.path.dirname(_clf_produced_pkl)
                            _clf_summary_path = os.path.join(_clf_dir, "summary.json")
                            _clf_artefacts_path = os.path.join(_clf_dir, "artefacts.json")
                            _clf_fe_state_path = os.path.join(_clf_dir, "feature_extractor_state.pkl")
                            _clf_cache_entry: Dict[str, Any] = {
                                "checkpoint": _clf_produced_pkl,
                                "model_key": _clf_model_key,
                                "signature": _clf_sig.get("payload"),
                                "cached_at": datetime.utcnow().isoformat() + "Z",
                            }
                            if os.path.exists(_clf_summary_path):
                                _clf_cache_entry["summary"] = _clf_summary_path
                            if os.path.exists(_clf_artefacts_path):
                                _clf_cache_entry["artefacts"] = _clf_artefacts_path
                            if os.path.exists(_clf_fe_state_path):
                                _clf_cache_entry["feature_extractor_state"] = _clf_fe_state_path
                            _artefacts_payload = _read_json_file(_clf_artefacts_path)
                            if isinstance(_artefacts_payload, dict) and isinstance(
                                _artefacts_payload.get("feature_extractor_config"), dict
                            ):
                                _clf_cache_entry["has_feature_extractor_config"] = True
                            self._save_to_stage_cache(
                                self._persistent_clf_cache_file, _clf_sig_key, _clf_model_key,
                                _clf_cache_entry,
                            )
                            self._log(
                                "[ClfCache] Saved full classifier cache: "
                                f"classifier={_clf_produced_pkl}, "
                                f"feature_state={_clf_cache_entry.get('feature_extractor_state')}"
                            )
                            _clf_disk_cache.setdefault(_clf_sig_key, {})[_clf_model_key] = _clf_cache_entry
                    except Exception as _e_cls:
                        stage_entry["status"] = "failed"
                        _tb_str = _tb.format_exc()
                        stage_entry["error"] = {"type": type(_e_cls).__name__, "message": str(_e_cls), "traceback": _tb_str}
                        self._log(f"[Classification] Error: {_e_cls}\n{_tb_str}")
                    finally:
                        _dump_meta()
            else:
                _record_stage_skip("classification", "classification", "disabled via config", {"config": clf_cfg})

            metrics_section = meta.setdefault("metrics", {})
            eval_meta_cfg = self.cfg.get("evaluation", {}) or {}
            include_localization_debug = bool(eval_meta_cfg.get("include_localization_debug_metrics", False))
            if stage_metrics_collector:
                test_summary = stage_metrics_collector.get("test", {}).get("summary")
                if test_summary:
                    metrics_section["detection"] = test_summary
                if include_localization_debug:
                    metrics_section["detection_phases"] = stage_metrics_collector
                detection_artifacts = meta.setdefault("artifacts", {}).setdefault("detection", {})
                test_info = stage_metrics_collector.get("test", {})
                for key in (
                    "summary_path",
                    "metrics_dir",
                    "predictions_dir",
                    "raw_predictions_dir",
                    "raw_summary_path",
                    "corrected_summary_path",
                    "filtered_candidate_summary_path",
                ):
                    value = test_info.get(key)
                    if value:
                        detection_artifacts[key] = value

            if seg_metrics_by_model:
                metrics_section["segmentation"] = seg_metrics_by_model
                seg_artifacts = meta.setdefault("artifacts", {}).setdefault("segmentation", {})
                if seg_summary_path:
                    seg_artifacts["summary_path"] = seg_summary_path
                seg_artifacts["predictions_root"] = predictions_root

            # Classification metrics: read from classification/summary.json produced by engine
            _clf_summary_path = os.path.join(out_dir, "classification", "summary.json")
            if os.path.exists(_clf_summary_path):
                try:
                    with open(_clf_summary_path, "r", encoding="utf-8") as f:
                        metrics_section["classification"] = json.load(f)
                except Exception:
                    pass
                if outer_cv_enabled:
                    _exp_fold_dirs = loso_clf_out_dirs.setdefault(exp_name, [])
                    _exp_fold_dirs.append(out_dir)

            meta["runtime"]["finished_at"] = datetime.utcnow().isoformat() + "Z"
            meta["runtime"]["duration_sec"] = max(0.0, time.perf_counter() - experiment_start)
            meta["runtime"]["stages"] = len(stage_records)
            _dump_meta()
            _exp_cleanup = self._cleanup_experiment_runtime(
                objects=[seg_workflow] + [model for _, model in models] + [model for _, model in final_models],
                collections=[
                    models,
                    final_models,
                    test_predictions,
                    raw_test_predictions,
                    test_annotations,
                    seg_metrics_by_model,
                    stage_metrics_collector,
                    preprocs,
                    preprocs_roi,
                ],
                clear_global_caches=True,
            )
            self._log(
                "[Runtime] Experiment cleanup finished "
                f"(released_objects={_exp_cleanup['released_objects']}, "
                f"cleared_collections={_exp_cleanup['cleared_collections']}, "
                f"caches={_exp_cleanup['caches']}, cuda_flushed={_exp_cleanup['cuda_flushed']})",
                to_console=False,
            )

        if outer_cv_enabled and loso_clf_out_dirs:
            for _exp_name, _fold_dirs in loso_clf_out_dirs.items():
                if not _fold_dirs:
                    continue
                _apply_loso_pooled_rev_opt(_exp_name, _fold_dirs)

            _run_all_deferred_fi_after_schedule(loso_clf_out_dirs)
