from __future__ import annotations

import json
import os
import csv
import pickle
import hashlib
import traceback
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..core.interfaces import FramePrediction
from ..core.registry import (
    CLASSIFIER_REGISTRY,
    FEATURE_EXTRACTOR_REGISTRY,
    PREPROC_REGISTRY,
)
from .feature_vector import FeatureVectoriser
from .metrics import summarise_classification
from . import feature_extractors as _load_feature_extractors  # noqa: F401
from . import classifiers as _load_classifiers  # noqa: F401
from . import classifiers_limix as _load_classifiers_limix  # noqa: F401
from . import fusion_modules as _load_fusion_modules  # noqa: F401
from .fusion_modules import create_fusion_module, is_learnable_fusion_module
from .feature_extractors.v6 import precompute_depth_scale_lookup_for_videos
from ..segmentation.dataset import attach_ground_truth_segmentation_full_trajectory
from ..utils.annotations import load_coco_vid


_TSC_V5_VARIANT_SUFFIXES = ("", "_gd", "_gm", "_dm", "_g", "_d", "_m")
_TSC_V5_STEP_SUFFIXES = ("", "_32", "_64", "_128", "_512")
_TSC_V5_FAMILY = {
    f"tsc_v5{variant}{step}"
    for variant in _TSC_V5_VARIANT_SUFFIXES
    for step in _TSC_V5_STEP_SUFFIXES
}
_TSC_VX_VARIANT_SUFFIXES = ("", "_gd", "_gm", "_dm", "_g", "_d", "_m")
_TSC_VX_STEP_SUFFIXES = ("", "_32", "_64", "_128", "_512")
_TSC_VX_FAMILY = {
    f"tsc_vx{variant}{step}"
    for variant in _TSC_VX_VARIANT_SUFFIXES
    for step in _TSC_VX_STEP_SUFFIXES
}
_TSC_XS_FAMILY = {
    f"tsc_xs{variant}{step}"
    for variant in _TSC_VX_VARIANT_SUFFIXES
    for step in _TSC_VX_STEP_SUFFIXES
}


_TEXTURE_BACKBONE_FEATURES = {
    "tab_v3_pro",
    "tab_v4",
    "tab_v5",
    "tab_v5_lite",
    "tab_v6",
    "tab_v6_lite",
    "tab_v7",
    "tab_v7_gd",
    "tab_v7_dm",
    "tab_v7_d",
    "tab_v8",
    "tab_v8_gd",
    "tab_v8_dm",
    "tab_v8_d",
    "tab_x",
    "tab_x_gd",
    "tab_x_dm",
    "tab_x_d",
    "tab_xs",
    "tab_xs_gd",
    "tab_xs_dm",
    "tab_xs_d",
    "tab_v9",
    "tab_v9_gd",
    "tab_v9_dm",
    "tab_v9_d",
    "tab_v2",
    "tab_v2_extend",
    "tsc_v2",
    "tsc_v2_extend",
    "tsc_v3_pro",
    "tsc_v4",
    # tsc_v5 family (full GDM + all ablation variants ? step sizes)
    *_TSC_V5_FAMILY,
    *_TSC_VX_FAMILY,
    *_TSC_XS_FAMILY,
}

_MOTION_PRETRAIN_FEATURES = {
    "tab_v5",
    "tab_v5_lite",
    "tab_v6",
    "tab_v6_lite",
    "tab_v7",
    "tab_v7_gm",
    "tab_v7_dm",
    "tab_v7_m",
    "tab_v8",
    "tab_v8_gm",
    "tab_v8_dm",
    "tab_v8_m",
    "tab_v9",
    "tab_v9_gm",
    "tab_v9_dm",
    "tab_v9_m",
}

_VIDEO_FEATURE_CACHE_MAX = int(os.environ.get("TRACKING_CLASSIFICATION_VIDEO_FEATURE_CACHE_MAX", "2048") or "2048")
_VIDEO_FEATURE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_AGE_RE = re.compile(r"(?:^|[_\\/\-])(\d{2,3})(?:yo|y)(?:[_\\/\-]|$)", re.IGNORECASE)

_FEATURE_EXTRACTOR_ALIAS_MAP = {
    "tab_latest": "tab_v8",
    "tabx": "tab_x",
    "tabX": "tab_x",
    "tsc_latest": "tsc_vx",
    "tscvx": "tsc_vx",
    "tabxs": "tab_xs",
    "tscxs": "tsc_xs",
}

_DATASET_DEPTH_SCALE_FEATURES = {
    "tab_v7",
    "tab_v7_gd",
    "tab_v7_gm",
    "tab_v7_dm",
    "tab_v7_g",
    "tab_v7_d",
    "tab_v7_m",
    # tab_v8 family (cm conversion)
    "tab_v8", "tab_v8_gd", "tab_v8_gm", "tab_v8_dm", "tab_v8_g", "tab_v8_d", "tab_v8_m",
    "tab_x", "tab_x_gd", "tab_x_gm", "tab_x_dm", "tab_x_g", "tab_x_d", "tab_x_m",
    "tab_xs", "tab_xs_gd", "tab_xs_gm", "tab_xs_dm", "tab_xs_g", "tab_xs_d", "tab_xs_m",
    "tab_v9", "tab_v9_gd", "tab_v9_gm", "tab_v9_dm", "tab_v9_g", "tab_v9_d", "tab_v9_m",
    # tsc_v5 family uses depth scale conversion (cm)
    *_TSC_V5_FAMILY,
    *_TSC_VX_FAMILY,
    *_TSC_XS_FAMILY,
}


def _canonical_feature_extractor_name(name: Any) -> str:
    token = str(name or "basic").strip().lower()
    if not token:
        token = "basic"
    return _FEATURE_EXTRACTOR_ALIAS_MAP.get(token, token)


def _collect_video_paths_for_depth_scale_precompute(
    train_video_paths: Sequence[str],
    test_predictions: Dict[str, Dict[str, List[FramePrediction]]],
) -> List[str]:
    all_paths: set[str] = set()
    for video_path in train_video_paths:
        if video_path:
            all_paths.add(str(video_path))

    for per_model in (test_predictions or {}).values():
        if not isinstance(per_model, dict):
            continue
        for video_path in per_model.keys():
            if video_path:
                all_paths.add(str(video_path))

    return sorted(all_paths)


def _normalise_subject_token(token: Optional[str]) -> Optional[str]:
    if token is None:
        return None
    cleaned = str(token).strip()
    if not cleaned:
        return None
    digits = []
    for ch in cleaned:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if digits:
        return "".join(digits)
    return cleaned


def _infer_texture_embedding_dim(feature_name: str, params: Dict[str, Any], tp_cfg: Dict[str, Any]) -> int:
    feature_name = _canonical_feature_extractor_name(feature_name)

    if "texture_dim" in params:
        return int(params.get("texture_dim", 32))

    if feature_name == "tab_v3_pro":
        try:
            from .feature_extractors_v3pro import MotionStaticV3ProFeatureExtractor

            default_cfg = dict(getattr(MotionStaticV3ProFeatureExtractor, "DEFAULT_CONFIG", {}) or {})
            return int(default_cfg.get("texture_dim", 10))
        except Exception:
            return 10
    if feature_name == "tab_v4":
        try:
            from .feature_extractors_v4 import TAB_V4_TOTAL_DIM, TAB_V4_MOTION_KEYS, TAB_V4_STATIC_KEYS

            return int(TAB_V4_TOTAL_DIM - len(TAB_V4_MOTION_KEYS) - len(TAB_V4_STATIC_KEYS))
        except Exception:
            return 11
    if feature_name == "tab_v5":
        try:
            from .feature_extractors_v5 import TAB_V5_TOTAL_DIM, TAB_V5_MOTION_KEYS, TAB_V5_STATIC_KEYS

            return int(TAB_V5_TOTAL_DIM - len(TAB_V5_MOTION_KEYS) - len(TAB_V5_STATIC_KEYS))
        except Exception:
            return 11
    if feature_name == "tab_v5_lite":
        try:
            from .feature_extractors_v5 import TAB_V5_LITE_TOTAL_DIM, TAB_V5_LITE_MOTION_KEYS

            return int(TAB_V5_LITE_TOTAL_DIM - len(TAB_V5_LITE_MOTION_KEYS))
        except Exception:
            return 15
    if feature_name == "tab_v6":
        try:
            from .feature_extractors_v5 import TAB_V5_TOTAL_DIM, TAB_V5_MOTION_KEYS
            from .feature_extractors_v4 import TAB_V4_STATIC_KEYS

            return int(TAB_V5_TOTAL_DIM - len(TAB_V5_MOTION_KEYS) - len(TAB_V4_STATIC_KEYS))
        except Exception:
            return 11
    if feature_name == "tab_v6_lite":
        try:
            from .feature_extractors_v5 import TAB_V5_LITE_TOTAL_DIM, TAB_V5_LITE_MOTION_KEYS

            return int(TAB_V5_LITE_TOTAL_DIM - len(TAB_V5_LITE_MOTION_KEYS))
        except Exception:
            return 15
    if feature_name in {
        "tab_v7", "tab_v7_gd", "tab_v7_dm", "tab_v7_d",
        "tab_v8", "tab_v8_gd", "tab_v8_dm", "tab_v8_d",
        "tab_v9", "tab_v9_gd", "tab_v9_dm", "tab_v9_d",
    }:
        return 8
    if feature_name in {
        "tab_x", "tab_x_gd", "tab_x_dm", "tab_x_d",
        "tab_xs", "tab_xs_gd", "tab_xs_dm", "tab_xs_d",
    }:
        try:
            from .feature_extractors.x import TAB_X_TEXTURE_EMBED_DIM

            return int(TAB_X_TEXTURE_EMBED_DIM)
        except Exception:
            return 5
    if feature_name in {
        "tab_v7_gm", "tab_v7_g", "tab_v7_m",
        "tab_v8_gm", "tab_v8_g", "tab_v8_m",
        "tab_x_gm", "tab_x_g", "tab_x_m",
        "tab_xs_gm", "tab_xs_g", "tab_xs_m",
        "tab_v9_gm", "tab_v9_g", "tab_v9_m",
    }:
        return 0
    if feature_name == "tsc_v3_pro":
        try:
            from .feature_extractors_v3pro_tsc import N_TEX_CHANNELS_V3PRO

            return int(N_TEX_CHANNELS_V3PRO)
        except Exception:
            return 3
    if feature_name == "tsc_v4":
        try:
            from .feature_extractors_v4_tsc import N_TEX_CHANNELS_V4

            return int(N_TEX_CHANNELS_V4)
        except Exception:
            return 5
    if feature_name.startswith("tsc_v5"):
        try:
            from .feature_extractors.v5_tsc import N_DEEP_TEX_EMBED_V5

            return int(N_DEEP_TEX_EMBED_V5)
        except Exception:
            return 3
    if feature_name.startswith("tsc_vx"):
        try:
            from .feature_extractors.vx_tsc import N_DEEP_TEX_EMBED_VX_HEAD

            return int(N_DEEP_TEX_EMBED_VX_HEAD)
        except Exception:
            return 5
    if feature_name.startswith("tsc_xs"):
        try:
            from .feature_extractors.xs_tsc import N_DEEP_TEX_EMBED_XS_HEAD

            return int(N_DEEP_TEX_EMBED_XS_HEAD)
        except Exception:
            return 5
    if feature_name == "tab_v2":
        try:
            from .feature_extractors import MOTION_FEATURE_KEYS
            from .feature_extractors_ext import CTS_STATIC_FEATURE_KEYS

            return int(len(MOTION_FEATURE_KEYS) + len(CTS_STATIC_FEATURE_KEYS))
        except Exception:
            return 66
    if feature_name == "tab_v2_extend":
        try:
            from .feature_extractors import MOTION_FEATURE_KEYS
            from .feature_extractors_ext import CTS_STATIC_V2_FEATURE_KEYS

            return int(len(MOTION_FEATURE_KEYS) + len(CTS_STATIC_V2_FEATURE_KEYS))
        except Exception:
            return 90
    if "embedding_dim" in tp_cfg:
        return int(tp_cfg.get("embedding_dim", 32))
    if feature_name == "tsc_v2":
        try:
            from .feature_extractors_ext import N_TEX_PCA_TS

            return int(params.get("tex_pca_dim", N_TEX_PCA_TS))
        except Exception:
            return int(params.get("tex_pca_dim", 8))
    if feature_name == "tsc_v2_extend":
        try:
            from .feature_extractors_ext import N_TEX_PCA_TS_V2

            return int(params.get("tex_pca_dim", N_TEX_PCA_TS_V2))
        except Exception:
            return int(params.get("tex_pca_dim", 8))
    return 32


_EXTRACTOR_STATE_ATTRS = (
    "_pca_mean",
    "_pca_components",
    "_proj_matrix",
    "_feat_mean",
    "_feat_std",
    "_channel_mean",
    "_channel_std",
    "_tex_pca_mean",
    "_tex_pca_components",
)


def _get_feature_extractor_state(feature_extractor) -> Optional[Dict[str, any]]:  # noqa: ANN001
    getter = getattr(feature_extractor, "get_state", None)
    if callable(getter):
        state = getter()
        if isinstance(state, dict) and state:
            return state

    state: Dict[str, any] = {}  # noqa: ANN001
    for attr in _EXTRACTOR_STATE_ATTRS:
        if hasattr(feature_extractor, attr):
            value = getattr(feature_extractor, attr)
            if value is not None:
                state[attr] = value
    return state if state else None


def _set_feature_extractor_state(feature_extractor, state: Dict[str, any]) -> None:  # noqa: ANN001
    setter = getattr(feature_extractor, "set_state", None)
    if callable(setter):
        setter(state)
        return
    for attr, value in (state or {}).items():
        if hasattr(feature_extractor, attr):
            setattr(feature_extractor, attr, value)


def _save_feature_extractor_state(
    feature_extractor,
    model_dir: str,
    logger: Callable[[str], None],
) -> Optional[str]:
    state = _get_feature_extractor_state(feature_extractor)
    if not state:
        return None
    out_path = os.path.join(model_dir, "feature_extractor_state.pkl")
    payload = {
        "extractor_class": feature_extractor.__class__.__name__,
        "state": state,
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    logger(f"[Classification] Saved feature extractor state: {out_path}")
    return out_path


def _try_load_feature_extractor_state(
    feature_extractor,
    config: Dict[str, any],  # noqa: ANN001
    logger: Callable[[str], None],
) -> Optional[str]:
    path = str((config or {}).get("feature_extractor_state_path", "")).strip()
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"feature_extractor_state_path not found: {path}")
    with open(path, "rb") as f:
        payload = pickle.load(f)
    state = payload.get("state") if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise RuntimeError("Invalid feature extractor state payload.")
    _set_feature_extractor_state(feature_extractor, state)
    logger(f"[Classification] Loaded feature extractor state: {path}")
    return path


def _read_json_dict(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    try:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _json_safe_payload(payload: Any) -> Any:
    try:
        return json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    except Exception:
        return None


def _feature_extraction_cache_identity(feature_cfg: Dict[str, Any], state_source: Optional[str] = None) -> str:
    payload = {
        "feature_extractor": _shared_raw_feature_cache_config(feature_cfg),
        "feature_extractor_state_source": (
            os.path.abspath(state_source) if state_source else None
        ),
    }
    packed = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def _sample_signature_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return round(float(value), 6)
    if isinstance(value, np.generic):
        return _sample_signature_value(value.item())
    if isinstance(value, dict):
        return {str(k): _sample_signature_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_sample_signature_value(v) for v in value]
    return str(value)


def _frame_prediction_signature(pred: FramePrediction) -> Dict[str, Any]:
    seg = getattr(pred, "segmentation", None)
    seg_payload = None
    if seg is not None:
        stats = getattr(seg, "stats", None)
        seg_payload = {
            "mask_path": getattr(seg, "mask_path", None),
            "score": getattr(seg, "score", None),
            "roi_bbox": getattr(seg, "roi_bbox", None),
            "centroid_error_px": getattr(seg, "centroid_error_px", None),
            "stats": (
                {
                    "area_px": getattr(stats, "area_px", None),
                    "bbox": getattr(stats, "bbox", None),
                    "centroid": getattr(stats, "centroid", None),
                    "perimeter_px": getattr(stats, "perimeter_px", None),
                    "equivalent_diameter_px": getattr(stats, "equivalent_diameter_px", None),
                }
                if stats is not None
                else None
            ),
        }
    return _sample_signature_value(
        {
            "frame_index": getattr(pred, "frame_index", None),
            "bbox": getattr(pred, "bbox", None),
            "score": getattr(pred, "score", None),
            "confidence": getattr(pred, "confidence", None),
            "confidence_components": getattr(pred, "confidence_components", None),
            "segmentation": seg_payload,
            "is_fallback": getattr(pred, "is_fallback", False),
            "bbox_source": getattr(pred, "bbox_source", None),
        }
    )


def _video_feature_cache_key(
    *,
    extraction_identity: Optional[str],
    video_path: str,
    samples: Sequence[FramePrediction],
) -> Optional[str]:
    if not extraction_identity:
        return None
    try:
        abs_video_path = os.path.abspath(video_path or "")
        stat = os.stat(abs_video_path) if abs_video_path else None
        payload = {
            "identity": extraction_identity,
            "video_path": abs_video_path,
            "video_size": int(stat.st_size) if stat is not None else None,
            "video_mtime_ns": int(stat.st_mtime_ns) if stat is not None else None,
            "samples": [_frame_prediction_signature(p) for p in samples],
        }
        packed = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(packed.encode("utf-8")).hexdigest()
    except Exception:
        return None


def _clone_video_feature_dict(feature: Dict[str, Any]) -> Dict[str, Any]:
    cloned: Dict[str, Any] = {}
    for key, value in feature.items():
        if isinstance(value, np.ndarray):
            cloned[key] = value.copy()
        elif isinstance(value, dict):
            cloned[key] = dict(value)
        elif isinstance(value, list):
            cloned[key] = list(value)
        else:
            cloned[key] = value
    return cloned


def _get_cached_video_feature(cache_key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not cache_key or _VIDEO_FEATURE_CACHE_MAX <= 0:
        return None
    cached = _VIDEO_FEATURE_CACHE.get(cache_key)
    if cached is None:
        return None
    _VIDEO_FEATURE_CACHE.move_to_end(cache_key)
    return _clone_video_feature_dict(cached)


def _put_cached_video_feature(cache_key: Optional[str], feature: Dict[str, Any]) -> None:
    if not cache_key or _VIDEO_FEATURE_CACHE_MAX <= 0:
        return
    _VIDEO_FEATURE_CACHE[cache_key] = _clone_video_feature_dict(feature)
    _VIDEO_FEATURE_CACHE.move_to_end(cache_key)
    while len(_VIDEO_FEATURE_CACHE) > _VIDEO_FEATURE_CACHE_MAX:
        _VIDEO_FEATURE_CACHE.popitem(last=False)


def _cacheable_feature_extractor_config(feature_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(feature_cfg or {}, ensure_ascii=False, default=str))
    params = dict(cfg.get("params") or {})
    # Dataset-specific scale lookup can be rebuilt cheaply and can be large.
    params.pop("depth_scale_lookup", None)
    params.pop("depth_scale_lookup_strict", None)
    cfg["params"] = params
    return cfg


def _shared_raw_feature_cache_config(feature_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return the cache identity for reusable raw video features.

    Ablation variants in the same extractor family often compute overlapping raw
    fields.  For example, tab_x and tab_x_gd share geometry + deep texture, while
    tab_x additionally computes motion.  Sharing the identity lets subset
    variants reuse superset raw features; callers still validate required keys
    before accepting a cache hit.
    """
    cfg = _cacheable_feature_extractor_config(feature_cfg)
    name = _canonical_feature_extractor_name(cfg.get("name"))
    params = dict(cfg.get("params") or {})

    if name in {
        "tab_x", "tab_x_gd", "tab_x_gm", "tab_x_dm", "tab_x_g", "tab_x_d", "tab_x_m",
    }:
        cfg["name"] = "tab_x"
        # Keep knobs that affect geometry / texture / motion values, but ignore
        # the ablation name itself so compatible subsets can share cached raw rows.
        cfg["params"] = params
        cfg["raw_feature_cache_family"] = "tab_x"
        return cfg

    if name in {
        "tab_xs", "tab_xs_gd", "tab_xs_gm", "tab_xs_dm", "tab_xs_g", "tab_xs_d", "tab_xs_m",
    }:
        cfg["name"] = "tab_xs"
        cfg["params"] = params
        cfg["raw_feature_cache_family"] = "tab_xs"
        return cfg

    return cfg


def _raw_video_feature_required_keys(feature_extractor: Any) -> List[str]:
    keys: List[str] = []
    for attr_name in ("_static_keys", "_texture_keys", "_motion_keys"):
        try:
            values = getattr(feature_extractor, attr_name, [])
        except Exception:
            values = []
        for key in values or []:
            if key not in keys:
                keys.append(str(key))
    if keys:
        return keys
    try:
        return [str(k) for k in feature_extractor.feature_order("video")]
    except Exception:
        return []


def _cached_video_feature_covers(feature: Dict[str, Any], required_keys: Sequence[str]) -> bool:
    return all(str(key) in feature for key in (required_keys or []))


def _feature_cfg_has_required_cached_ckpts(feature_name: str, feature_cfg: Dict[str, Any]) -> bool:
    params = dict((feature_cfg or {}).get("params") or {})

    texture_mode = _normalise_texture_mode_engine(params.get("texture_mode", "freeze"))
    if feature_name in _TEXTURE_BACKBONE_FEATURES and texture_mode == "pretrain":
        ckpt = params.get("texture_pretrain_ckpt")
        if not isinstance(ckpt, str) or not ckpt.strip() or not os.path.exists(ckpt):
            return False

    motion_mode = _normalise_motion_mode_engine(params.get("motion_mode", "freeze"))
    if feature_name in _MOTION_PRETRAIN_FEATURES and motion_mode == "pretrain":
        ckpt = params.get("motion_pretrain_ckpt")
        if not isinstance(ckpt, str) or not ckpt.strip() or not os.path.exists(ckpt):
            return False

    return True


def _resolve_feature_names(feature_keys: Sequence[str], n_features: int) -> List[str]:
    keys = list(feature_keys or [])
    if len(keys) == int(n_features):
        return keys
    return [f"f_{i:04d}" for i in range(int(n_features))]


def _positive_class_probabilities(classifier, X):  # noqa: ANN001
    prob_matrix = classifier.predict_proba(X)
    class_indices = getattr(classifier, "classes_", None)
    if class_indices is None and hasattr(classifier, "_model"):
        class_indices = getattr(getattr(classifier, "_model"), "classes_", None)
    if class_indices is not None and 1 in class_indices:
        pos_idx = int(np.where(class_indices == 1)[0][0])
    else:
        pos_idx = 1 if prob_matrix.shape[1] > 1 else 0
    return np.asarray(prob_matrix[:, pos_idx], dtype=np.float64)


def _positive_probabilities_from_estimator(estimator, X):  # noqa: ANN001
    prob_matrix = estimator.predict_proba(X)
    class_indices = getattr(estimator, "classes_", None)
    if class_indices is not None and 1 in class_indices:
        pos_idx = int(np.where(class_indices == 1)[0][0])
    else:
        pos_idx = 1 if prob_matrix.shape[1] > 1 else 0
    return np.asarray(prob_matrix[:, pos_idx], dtype=np.float64)


def _helpful_delta_from_probs(base_probs: np.ndarray, ablated_probs: np.ndarray, y_eval) -> float:
    y_arr = np.asarray(y_eval, dtype=np.int64).reshape(-1)
    base = np.asarray(base_probs, dtype=np.float64).reshape(-1)
    ablated = np.asarray(ablated_probs, dtype=np.float64).reshape(-1)
    n = min(y_arr.shape[0], base.shape[0], ablated.shape[0])
    if n <= 0:
        return 0.0
    y_arr = y_arr[:n]
    base = base[:n]
    ablated = ablated[:n]
    helpful = np.where(y_arr == 1, base - ablated, ablated - base)
    return float(np.mean(helpful))


def _compute_permutation_feature_importance(
    classifier,
    X,
    y,
    feature_names: Sequence[str],
    *,
    max_features: int = 96,
    max_samples: int = 256,
    random_state: int = 42,
    batch_size: int = 0,
) -> Optional[Dict[str, Any]]:  # noqa: ANN401
    Xn = np.asarray(X, dtype=np.float32)
    yn = np.asarray(y, dtype=np.int64)
    if Xn.ndim != 2 or Xn.shape[0] == 0 or Xn.shape[1] == 0:
        return None

    rng = np.random.default_rng(int(random_state))

    if Xn.shape[0] > int(max_samples):
        picked_rows = rng.choice(Xn.shape[0], size=int(max_samples), replace=False)
        X_eval = Xn[picked_rows]
        y_eval = yn[picked_rows]
    else:
        X_eval = Xn
        y_eval = yn

    feat_names = _resolve_feature_names(feature_names, X_eval.shape[1])
    if X_eval.shape[1] > int(max_features):
        var = np.var(X_eval, axis=0)
        keep_idx = np.argsort(var)[-int(max_features):]
        keep_idx = np.sort(keep_idx)
    else:
        keep_idx = np.arange(X_eval.shape[1])

    try:
        base_probs = _positive_class_probabilities(classifier, X_eval)
    except Exception:
        return None

    base_pred = (base_probs >= 0.5).astype(np.int64)
    base_acc = float(np.mean(base_pred == y_eval))

    keep_list = keep_idx.tolist()
    batch_size_i = int(batch_size)
    if batch_size_i <= 0:
        batch_size_i = len(keep_list)
    batch_size_i = max(1, min(batch_size_i, max(1, len(keep_list))))

    scored: List[Dict[str, Any]] = []
    for start in range(0, len(keep_list), batch_size_i):
        batch_features = keep_list[start : start + batch_size_i]
        X_batch = np.repeat(X_eval[None, :, :], len(batch_features), axis=0)
        for local_idx, j in enumerate(batch_features):
            X_batch[local_idx, :, j] = X_batch[
                local_idx,
                rng.permutation(X_batch.shape[1]),
                j,
            ]
        flat = X_batch.reshape(len(batch_features) * X_eval.shape[0], X_eval.shape[1])
        try:
            perm_probs_flat = _positive_class_probabilities(classifier, flat)
        except Exception:
            continue
        perm_probs = np.asarray(perm_probs_flat, dtype=np.float64).reshape(
            len(batch_features),
            X_eval.shape[0],
        )
        for local_idx, j in enumerate(batch_features):
            perm_pred = (perm_probs[local_idx] >= 0.5).astype(np.int64)
            perm_acc = float(np.mean(perm_pred == y_eval))
            scored.append(
                {
                    "feature_index": int(j),
                    "feature_name": str(feat_names[j]),
                    "importance": float(base_acc - perm_acc),
                    "base_accuracy": base_acc,
                    "permuted_accuracy": perm_acc,
                }
            )

    scored.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "method": "permutation_accuracy_drop_batched",
        "base_accuracy": base_acc,
        "n_samples_evaluated": int(X_eval.shape[0]),
        "n_features_total": int(X_eval.shape[1]),
        "n_features_evaluated": int(len(scored)),
        "batch_size": int(batch_size_i),
        "importances": scored,
    }


def _normalise_feature_importance_methods(cfg: Optional[Dict[str, Any]]) -> List[str]:
    cfg = dict(cfg or {})
    raw = cfg.get("methods", cfg.get("method"))
    if raw is None:
        return ["model_reported", "classifier_specific", "permutation"]
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, (list, tuple, set)):
        values = list(raw)
    else:
        values = []
    methods: List[str] = []
    for value in values:
        token = str(value or "").strip().lower()
        if not token:
            continue
        if token == "all":
            return ["model_reported", "classifier_specific", "permutation", "shap"]
        aliases = {
            "model": "model_reported",
            "classifier": "classifier_specific",
            "permutation_accuracy_drop": "permutation",
            "model_agnostic": "permutation",
        }
        token = aliases.get(token, token)
        if token not in methods:
            methods.append(token)
    return methods or ["model_reported", "classifier_specific", "permutation"]


def _is_tree_shap_candidate(model: Any) -> bool:
    if model is None:
        return False
    cls = model.__class__
    module = str(getattr(cls, "__module__", "")).lower()
    name = str(getattr(cls, "__name__", "")).lower()
    if "xgboost" in module or "lightgbm" in module or "catboost" in module:
        return True
    if "sklearn." in module and (
        "forest" in name
        or "tree" in name
        or "gradientboost" in name
        or "histgradient" in name
        or hasattr(model, "estimators_")
        or hasattr(model, "tree_")
    ):
        return True
    return False


def _tree_shap_inputs(
    classifier,
    X_eval: np.ndarray,
    X_background: np.ndarray,
    feature_names: Sequence[str],
) -> Optional[Dict[str, Any]]:
    model = getattr(classifier, "_model", None)
    if not _is_tree_shap_candidate(model):
        return None

    transform = getattr(classifier, "_transform_reduce", None)
    if callable(transform):
        X_eval_model = np.asarray(transform(X_eval), dtype=np.float32)
        X_bg_model = np.asarray(transform(X_background), dtype=np.float32)
    else:
        X_eval_model = np.asarray(X_eval, dtype=np.float32)
        X_bg_model = np.asarray(X_background, dtype=np.float32)

    if (
        X_eval_model.ndim != 2
        or X_bg_model.ndim != 2
        or X_eval_model.shape[1] == 0
        or X_bg_model.shape[1] != X_eval_model.shape[1]
    ):
        return None

    input_names = _resolve_feature_names(feature_names, X_eval.shape[1])
    if X_eval_model.shape[1] == X_eval.shape[1]:
        model_names = input_names
        model_indices = list(range(X_eval_model.shape[1]))
        feature_space = "input"
    else:
        keep_indices = None
        getter = getattr(classifier, "_get_corr_keep_indices", None)
        if callable(getter):
            try:
                keep_indices = np.asarray(getter(), dtype=np.int64).reshape(-1)
            except Exception:
                keep_indices = None
        if (
            keep_indices is not None
            and keep_indices.shape[0] == X_eval_model.shape[1]
            and int(np.max(keep_indices)) < len(input_names)
        ):
            model_names = [input_names[int(i)] for i in keep_indices.tolist()]
            model_indices = [int(i) for i in keep_indices.tolist()]
            feature_space = "input_after_correlation_filter"
        else:
            model_names = [f"transformed_f_{i:04d}" for i in range(X_eval_model.shape[1])]
            model_indices = list(range(X_eval_model.shape[1]))
            feature_space = "transformed"

    return {
        "model": model,
        "X_eval": X_eval_model,
        "X_background": X_bg_model,
        "feature_names": model_names,
        "feature_indices": model_indices,
        "feature_space": feature_space,
        "n_input_features": int(X_eval.shape[1]),
    }


def _normalise_shap_values(values: Any) -> Optional[np.ndarray]:
    if isinstance(values, list):
        if not values:
            return None
        picked = values[1] if len(values) > 1 else values[0]
        arr = np.asarray(picked, dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 1] if arr.shape[-1] > 1 else arr[..., 0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        return None
    return arr


def _compute_tree_shap_feature_importance(
    shap_module,
    classifier,
    X_eval: np.ndarray,
    X_background: np.ndarray,
    feature_names: Sequence[str],
    y_eval=None,
) -> Optional[Dict[str, Any]]:
    tree_inputs = _tree_shap_inputs(classifier, X_eval, X_background, feature_names)
    if tree_inputs is None:
        return None

    model = tree_inputs["model"]
    X_eval_model = tree_inputs["X_eval"]
    X_bg_model = tree_inputs["X_background"]
    try:
        explainer = shap_module.TreeExplainer(
            model,
            data=X_bg_model,
            feature_perturbation="interventional",
        )
    except Exception:
        explainer = shap_module.TreeExplainer(model)

    values = explainer.shap_values(X_eval_model)
    arr = _normalise_shap_values(values)
    if arr is None or arr.shape[1] != X_eval_model.shape[1]:
        return None

    scores = np.mean(np.abs(arr), axis=0)
    names = list(tree_inputs["feature_names"])
    indices = list(tree_inputs["feature_indices"])
    helpful_by_local: Dict[int, float] = {}
    helpful_error: Optional[str] = None
    if y_eval is not None:
        try:
            base_probs = _positive_probabilities_from_estimator(model, X_eval_model)
            baseline = np.median(X_bg_model, axis=0).astype(np.float32)
            for i in range(arr.shape[1]):
                X_ablated = X_eval_model.copy()
                X_ablated[:, i] = baseline[i]
                ablated_probs = _positive_probabilities_from_estimator(model, X_ablated)
                helpful_by_local[i] = _helpful_delta_from_probs(base_probs, ablated_probs, y_eval)
        except Exception as exc:  # noqa: BLE001
            helpful_error = f"{type(exc).__name__}: {exc}"
            helpful_by_local = {}
            if str(tree_inputs.get("feature_space")) == "input":
                try:
                    base_probs = _positive_class_probabilities(classifier, X_eval)
                    baseline = np.median(X_background, axis=0).astype(np.float32)
                    for i in range(arr.shape[1]):
                        feature_idx = int(indices[i])
                        X_ablated = X_eval.copy()
                        X_ablated[:, feature_idx] = baseline[feature_idx]
                        ablated_probs = _positive_class_probabilities(classifier, X_ablated)
                        helpful_by_local[i] = _helpful_delta_from_probs(base_probs, ablated_probs, y_eval)
                    helpful_error = None
                except Exception as fallback_exc:  # noqa: BLE001
                    helpful_error = (
                        f"{helpful_error}; classifier fallback failed: "
                        f"{type(fallback_exc).__name__}: {fallback_exc}"
                    )
    rows = [
        {
            "feature_index": int(indices[i]),
            "feature_name": str(names[i]),
            "importance": float(scores[i]),
            "shap": float(scores[i]),
            "mean_abs_shap": float(scores[i]),
            "helpful_delta": helpful_by_local.get(i),
        }
        for i in range(arr.shape[1])
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    payload = {
        "method": "tree_shap_mean_abs",
        "explainer": "TreeExplainer",
        "n_samples_explained": int(X_eval_model.shape[0]),
        "n_background_samples": int(X_bg_model.shape[0]),
        "n_features_total": int(tree_inputs["n_input_features"]),
        "n_features_evaluated": int(X_eval_model.shape[1]),
        "feature_selection": "all_tree_model_features",
        "feature_space": str(tree_inputs["feature_space"]),
        "importances": rows,
    }
    if helpful_error:
        payload["helpful_delta_error"] = helpful_error
    return payload


def _select_importance_eval_matrices(
    *,
    X_explain,
    y_explain=None,
    X_background=None,
    max_features: int = 96,
    max_samples: int = 64,
    background_samples: int = 32,
    random_state: int = 42,
) -> Optional[Dict[str, Any]]:
    Xn = np.asarray(X_explain, dtype=np.float32)
    if Xn.ndim != 2 or Xn.shape[0] == 0 or Xn.shape[1] == 0:
        return None

    bg = np.asarray(X_background if X_background is not None else Xn, dtype=np.float32)
    if bg.ndim != 2 or bg.shape[0] == 0 or bg.shape[1] != Xn.shape[1]:
        bg = Xn

    rng = np.random.default_rng(int(random_state))

    if Xn.shape[0] > int(max_samples):
        picked_rows = rng.choice(Xn.shape[0], size=int(max_samples), replace=False)
        X_eval = Xn[picked_rows]
        y_eval = np.asarray(y_explain, dtype=np.int64)[picked_rows] if y_explain is not None else None
    else:
        X_eval = Xn
        y_eval = np.asarray(y_explain, dtype=np.int64) if y_explain is not None else None

    if bg.shape[0] > int(background_samples):
        bg_rows = rng.choice(bg.shape[0], size=int(background_samples), replace=False)
        X_bg = bg[bg_rows]
    else:
        X_bg = bg

    n_features = int(X_eval.shape[1])
    max_features_i = int(max_features)
    if max_features_i > 0 and n_features > max_features_i:
        selection_basis = np.vstack([X_bg, X_eval])
        variances = np.var(selection_basis, axis=0)
        keep_idx = np.argsort(variances)[-max_features_i:]
        keep_idx = np.sort(keep_idx)
        selection = "top_variance"
    else:
        keep_idx = np.arange(n_features, dtype=np.int64)
        selection = "all"

    return {
        "X_eval": X_eval,
        "y_eval": y_eval,
        "X_background": X_bg,
        "keep_idx": keep_idx,
        "selection": selection,
        "n_features": n_features,
    }


def _compute_batched_ablation_feature_importance(
    classifier,
    X_eval: np.ndarray,
    X_background: np.ndarray,
    keep_idx: np.ndarray,
    feature_names: Sequence[str],
    *,
    y_eval=None,
    batch_size: int = 0,
) -> Optional[Dict[str, Any]]:
    if keep_idx.size == 0:
        return None
    baseline = np.median(X_background, axis=0).astype(np.float32)
    feat_names = _resolve_feature_names(feature_names, X_eval.shape[1])
    try:
        base_probs = _positive_class_probabilities(classifier, X_eval)
    except Exception:
        return None

    keep_list = keep_idx.tolist()
    batch_size_i = int(batch_size)
    if batch_size_i <= 0:
        batch_size_i = len(keep_list)
    batch_size_i = max(1, min(batch_size_i, max(1, len(keep_list))))

    rows: List[Dict[str, Any]] = []
    for start in range(0, len(keep_list), batch_size_i):
        batch_features = keep_list[start : start + batch_size_i]
        X_batch = np.repeat(X_eval[None, :, :], len(batch_features), axis=0)
        for local_idx, j in enumerate(batch_features):
            X_batch[local_idx, :, j] = baseline[j]
        flat = X_batch.reshape(len(batch_features) * X_eval.shape[0], X_eval.shape[1])
        try:
            ablated_probs_flat = _positive_class_probabilities(classifier, flat)
        except Exception:
            continue
        ablated_probs = np.asarray(ablated_probs_flat, dtype=np.float64).reshape(
            len(batch_features),
            X_eval.shape[0],
        )
        for local_idx, j in enumerate(batch_features):
            delta = np.asarray(base_probs, dtype=np.float64) - ablated_probs[local_idx]
            score = float(np.mean(np.abs(delta)))
            helpful_delta = (
                _helpful_delta_from_probs(base_probs, ablated_probs[local_idx], y_eval)
                if y_eval is not None
                else None
            )
            rows.append(
                {
                    "feature_index": int(j),
                    "feature_name": str(feat_names[int(j)]),
                    "importance": score,
                    "mean_abs_delta_proba": score,
                    "mean_delta_proba": float(np.mean(delta)),
                    "helpful_delta": helpful_delta,
                }
            )

    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "method": "batched_ablation_mean_abs_delta",
        "explainer": "BatchedAblation",
        "n_samples_explained": int(X_eval.shape[0]),
        "n_background_samples": int(X_background.shape[0]),
        "n_features_total": int(X_eval.shape[1]),
        "n_features_evaluated": int(len(rows)),
        "feature_selection": "preselected",
        "batch_size": int(batch_size_i),
        "importances": rows,
    }


def _compute_shap_feature_importance(
    classifier,
    X_explain,
    y_explain,
    feature_names: Sequence[str],
    *,
    X_background=None,
    max_features: int = 96,
    max_samples: int = 64,
    background_samples: int = 32,
    random_state: int = 42,
    max_evals: Optional[int] = None,
    algorithm: str = "auto",
    batch_size: int = 0,
) -> Optional[Dict[str, Any]]:  # noqa: ANN401
    selected = _select_importance_eval_matrices(
        X_explain=X_explain,
        y_explain=y_explain,
        X_background=X_background,
        max_features=max_features,
        max_samples=max_samples,
        background_samples=background_samples,
        random_state=random_state,
    )
    if selected is None:
        return None
    X_eval = selected["X_eval"]
    y_eval = selected["y_eval"]
    X_bg = selected["X_background"]
    keep_idx = selected["keep_idx"]
    selection = selected["selection"]
    n_features = int(selected["n_features"])

    algorithm_lc = str(algorithm or "auto").strip().lower()
    needs_tree = algorithm_lc in {"auto", "auto_fast", "fast", "tree", "treeshap", "tree_shap"}
    if needs_tree:
        try:
            import shap  # type: ignore  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            if algorithm_lc in {"tree", "treeshap", "tree_shap", "auto"}:
                raise RuntimeError("SHAP is not installed. Install the optional 'shap' package.") from exc
            shap = None  # type: ignore[assignment]
        if shap is not None:
            tree_payload = _compute_tree_shap_feature_importance(
                shap,
                classifier,
                X_eval,
                X_bg,
                feature_names,
                y_eval=y_eval,
            )
            if tree_payload is not None:
                return tree_payload
        if algorithm_lc in {"tree", "treeshap", "tree_shap"}:
            return None

    if algorithm_lc in {"auto_fast", "fast", "ablation", "batched_ablation"}:
        payload = _compute_batched_ablation_feature_importance(
            classifier,
            X_eval,
            X_bg,
            keep_idx,
            feature_names,
            y_eval=y_eval,
            batch_size=batch_size,
        )
        if payload is not None:
            payload["feature_selection"] = selection
        return payload

    try:
        import shap  # type: ignore  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("SHAP is not installed. Install the optional 'shap' package.") from exc
    if algorithm_lc in {"auto", "tree", "treeshap", "tree_shap"}:
        tree_payload = _compute_tree_shap_feature_importance(
            shap,
            classifier,
            X_eval,
            X_bg,
            feature_names,
            y_eval=y_eval,
        )
        if tree_payload is not None:
            return tree_payload
        if algorithm_lc in {"tree", "treeshap", "tree_shap"}:
            return None

    feat_names = _resolve_feature_names(feature_names, n_features)
    baseline = np.median(X_bg, axis=0).astype(np.float32)
    X_bg_sel = X_bg[:, keep_idx]
    X_eval_sel = X_eval[:, keep_idx]

    def _predict_selected(X_selected):  # noqa: ANN001
        selected = np.asarray(X_selected, dtype=np.float32)
        if selected.ndim == 1:
            selected = selected.reshape(1, -1)
        full = np.tile(baseline, (selected.shape[0], 1))
        full[:, keep_idx] = selected
        return _positive_class_probabilities(classifier, full)

    explainer = shap.Explainer(_predict_selected, X_bg_sel, algorithm="permutation")
    call_kwargs: Dict[str, Any] = {}
    if max_evals is not None:
        call_kwargs["max_evals"] = int(max_evals)
    else:
        # SHAP's default can be much larger than necessary.  One full
        # forward/backward permutation pass is the fastest useful estimate.
        call_kwargs["max_evals"] = int(2 * keep_idx.shape[0] + 1)
    try:
        explanation = explainer(X_eval_sel, **call_kwargs)
    except TypeError:
        explanation = explainer(X_eval_sel)

    values = np.asarray(getattr(explanation, "values", explanation), dtype=np.float64)
    if values.ndim == 3:
        values = values[..., -1]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != keep_idx.shape[0]:
        return None

    scores = np.mean(np.abs(values), axis=0)
    helpful_by_global: Dict[int, float] = {}
    if y_eval is not None:
        try:
            base_probs = _positive_class_probabilities(classifier, X_eval)
            for global_idx in keep_idx.tolist():
                X_ablated = X_eval.copy()
                X_ablated[:, int(global_idx)] = baseline[int(global_idx)]
                ablated_probs = _positive_class_probabilities(classifier, X_ablated)
                helpful_by_global[int(global_idx)] = _helpful_delta_from_probs(
                    base_probs,
                    ablated_probs,
                    y_eval,
                )
        except Exception:
            helpful_by_global = {}
    rows = [
        {
            "feature_index": int(global_idx),
            "feature_name": str(feat_names[int(global_idx)]),
            "importance": float(scores[local_idx]),
            "shap": float(scores[local_idx]),
            "mean_abs_shap": float(scores[local_idx]),
            "helpful_delta": helpful_by_global.get(int(global_idx)),
        }
        for local_idx, global_idx in enumerate(keep_idx.tolist())
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "method": "shap_permutation_mean_abs",
        "explainer": "PermutationExplainer",
        "n_samples_explained": int(X_eval.shape[0]),
        "n_background_samples": int(X_bg.shape[0]),
        "n_features_total": n_features,
        "n_features_evaluated": int(keep_idx.shape[0]),
        "feature_selection": selection,
        "importances": rows,
    }


def _collect_feature_importance_payload(
    *,
    classifier,
    train_info: Optional[Dict[str, Any]],
    X_eval,
    y_eval,
    X_background=None,
    feature_names: Sequence[str],
    config: Optional[Dict[str, Any]] = None,
    logger: Callable[[str], None],
) -> Optional[Dict[str, Any]]:
    payload: Dict[str, Any] = {}
    fi_cfg = dict(config or {})
    if fi_cfg and not bool(fi_cfg.get("enabled", True)):
        return None
    methods = set(_normalise_feature_importance_methods(fi_cfg))

    if "model_reported" in methods and isinstance(train_info, dict) and isinstance(train_info.get("feature_importances"), list):
        values = [float(v) for v in train_info.get("feature_importances", [])]
        names = _resolve_feature_names(feature_names, len(values))
        rows = [
            {
                "feature_index": int(i),
                "feature_name": str(names[i]),
                "importance": float(values[i]),
            }
            for i in range(len(values))
        ]
        rows.sort(key=lambda r: r["importance"], reverse=True)
        payload["model_reported"] = {
            "method": "model_reported",
            "importances": rows,
        }

    getter = getattr(classifier, "get_feature_importance", None)
    if "classifier_specific" in methods and callable(getter):
        try:
            custom = getter(X_eval, y_eval, feature_names=_resolve_feature_names(feature_names, np.asarray(X_eval).shape[1]))
            if isinstance(custom, dict) and custom:
                payload["classifier_specific"] = custom
        except Exception as exc:  # noqa: BLE001
            logger(f"[Classification] Warning: classifier-specific feature importance failed: {exc}")

    if "permutation" in methods:
        try:
            perm_cfg = dict(fi_cfg.get("permutation") or {})
            perm = _compute_permutation_feature_importance(
                classifier,
                X_eval,
                y_eval,
                feature_names=_resolve_feature_names(feature_names, np.asarray(X_eval).shape[1]),
                max_features=int(perm_cfg.get("max_features", fi_cfg.get("max_features", 96))),
                max_samples=int(perm_cfg.get("max_samples", fi_cfg.get("max_samples", 256))),
                random_state=int(perm_cfg.get("random_state", fi_cfg.get("random_state", 42))),
                batch_size=int(
                    perm_cfg.get(
                        "batch_size",
                        fi_cfg.get("batch_size", 0),
                    )
                ),
            )
            if perm:
                payload["model_agnostic"] = perm
        except Exception as exc:  # noqa: BLE001
            logger(f"[Classification] Warning: permutation feature importance failed: {exc}")

    if "shap" in methods:
        try:
            shap_cfg = dict(fi_cfg.get("shap") or {})
            shap_payload = _compute_shap_feature_importance(
                classifier,
                X_eval,
                y_eval,
                feature_names=_resolve_feature_names(feature_names, np.asarray(X_eval).shape[1]),
                X_background=X_background,
                max_features=int(shap_cfg.get("max_features", fi_cfg.get("max_features", 96))),
                max_samples=int(shap_cfg.get("max_samples", fi_cfg.get("max_samples", 64))),
                background_samples=int(
                    shap_cfg.get(
                        "background_samples",
                        shap_cfg.get(
                            "max_background",
                            fi_cfg.get("background_samples", fi_cfg.get("max_background", 32)),
                        ),
                    )
                ),
                random_state=int(shap_cfg.get("random_state", fi_cfg.get("random_state", 42))),
                max_evals=(
                    int(shap_cfg["max_evals"])
                    if shap_cfg.get("max_evals") is not None
                    else None
                ),
                algorithm=str(shap_cfg.get("algorithm", fi_cfg.get("shap_algorithm", "auto"))),
                batch_size=int(
                    shap_cfg.get(
                        "batch_size",
                        fi_cfg.get("batch_size", 0),
                    )
                ),
            )
            if shap_payload:
                payload["model_agnostic"] = shap_payload
        except Exception as exc:  # noqa: BLE001
            logger(f"[Classification] Warning: SHAP feature importance failed: {exc}")

    return payload or None


def _feature_importance_defer_enabled(config: Optional[Dict[str, Any]]) -> bool:
    fi_cfg = dict(config or {})
    if not fi_cfg or not bool(fi_cfg.get("enabled", True)):
        return False
    try:
        parallel_folds = int(fi_cfg.get("parallel_folds", 0) or 0)
    except Exception:
        parallel_folds = 0
    return bool(
        fi_cfg.get("defer")
        or fi_cfg.get("defer_until_all_folds_done")
        or fi_cfg.get("posthoc")
        or parallel_folds > 1
    )


def _feature_importance_payload_has_helpful(path: str) -> bool:
    try:
        if not path or not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return False
        sections = []
        model_agnostic = payload.get("model_agnostic")
        if isinstance(model_agnostic, dict):
            sections.append(model_agnostic)
        classifier_specific = payload.get("classifier_specific")
        if isinstance(classifier_specific, dict):
            for section in classifier_specific.values():
                if isinstance(section, dict):
                    sections.append(section)
        for section in sections:
            rows = section.get("importances")
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and row.get("helpful_delta") is not None:
                    return True
    except Exception:
        return False
    return False


def _save_feature_importance_job(
    *,
    path: str,
    classifier_name: str,
    classifier_params: Dict[str, Any],
    classifier_path: str,
    train_info: Optional[Dict[str, Any]],
    X_eval,
    y_eval,
    X_background,
    feature_names: Sequence[str],
    config: Optional[Dict[str, Any]],
    output_path: str,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "classifier_name": classifier_name,
        "classifier_params": classifier_params,
        "classifier_path": classifier_path,
        "train_info": train_info,
        "X_eval": np.asarray(X_eval, dtype=np.float32),
        "y_eval": np.asarray(y_eval, dtype=np.int64),
        "X_background": np.asarray(X_background, dtype=np.float32),
        "feature_names": list(feature_names),
        "config": dict(config or {}),
        "output_path": output_path,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def _compute_deferred_feature_importance_job(job_path: str) -> Dict[str, Any]:
    messages: List[str] = []

    def _job_logger(message: str) -> None:
        messages.append(str(message))

    try:
        with open(job_path, "rb") as f:
            job = pickle.load(f)

        classifier_name = str(job["classifier_name"])
        classifier_cls = CLASSIFIER_REGISTRY.get(classifier_name)
        if classifier_cls is None:
            raise KeyError(f"Unknown classifier: {classifier_name}")
        classifier = classifier_cls(job.get("classifier_params") or None)
        classifier.load(str(job["classifier_path"]))

        payload = _collect_feature_importance_payload(
            classifier=classifier,
            train_info=job.get("train_info"),
            X_eval=job["X_eval"],
            y_eval=job["y_eval"],
            X_background=job.get("X_background"),
            feature_names=job.get("feature_names") or [],
            config=job.get("config"),
            logger=_job_logger,
        )
        output_path = str(job.get("output_path") or os.path.join(os.path.dirname(job_path), "feature_importance.json"))
        if payload is not None:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

        artefacts_path = os.path.join(os.path.dirname(output_path), "artefacts.json")
        if os.path.exists(artefacts_path):
            try:
                with open(artefacts_path, "r", encoding="utf-8") as f:
                    artefacts = json.load(f)
                if isinstance(artefacts, dict):
                    artefacts["feature_importance_deferred"] = False
                    artefacts["feature_importance_file"] = os.path.basename(output_path) if payload is not None else None
                    artefacts["feature_importance_job_file"] = os.path.basename(job_path)
                    with open(artefacts_path, "w", encoding="utf-8") as f:
                        json.dump(_json_safe_payload(artefacts), f, ensure_ascii=False, indent=2)
            except Exception as exc:  # noqa: BLE001
                messages.append(f"[Classification] Warning: failed to update artefacts for deferred FI: {exc}")

        return {
            "job_path": job_path,
            "output_path": output_path if payload is not None else None,
            "ok": bool(payload is not None),
            "messages": messages,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "job_path": job_path,
            "output_path": None,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "messages": messages,
        }


def run_deferred_feature_importance_jobs(
    job_paths: Sequence[str],
    *,
    max_workers: int = 1,
    logger: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    paths = [str(p) for p in job_paths if p and os.path.exists(str(p))]
    if not paths:
        return []
    workers = max(1, int(max_workers or 1))
    workers = min(workers, len(paths))
    logger(f"[Classification] Deferred feature importance jobs: {len(paths)} job(s), workers={workers}")
    results: List[Dict[str, Any]] = []
    if workers <= 1:
        for path in paths:
            result = _compute_deferred_feature_importance_job(path)
            results.append(result)
            for msg in result.get("messages") or []:
                logger(str(msg))
            if result.get("ok"):
                logger(f"[Classification] Deferred feature importance saved: {result.get('output_path')}")
            else:
                logger(
                    f"[Classification] Warning: deferred feature importance failed for {path}: "
                    f"{result.get('error') or 'empty payload'}"
                )
        return results

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_path = {
            executor.submit(_compute_deferred_feature_importance_job, path): path
            for path in paths
        }
        for future in as_completed(future_to_path):
            path = future_to_path[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {
                    "job_path": path,
                    "output_path": None,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)
            for msg in result.get("messages") or []:
                logger(str(msg))
            if result.get("ok"):
                logger(f"[Classification] Deferred feature importance saved: {result.get('output_path')}")
            else:
                logger(
                    f"[Classification] Warning: deferred feature importance failed for {path}: "
                    f"{result.get('error') or 'empty payload'}"
                )
    return results


def _crop_roi_safe(frame, bbox, pad_ratio: float = 0.2):
    if frame is None or bbox is None or len(bbox) != 4:
        return None
    h_img, w_img = frame.shape[:2]
    x, y, w, h = map(float, bbox)
    if w <= 1.0 or h <= 1.0:
        return None

    pad_ratio = max(0.0, float(pad_ratio))
    pw = w * pad_ratio
    ph = h * pad_ratio
    x1 = int(max(0, min(w_img - 1, round(x - pw))))
    y1 = int(max(0, min(h_img - 1, round(y - ph))))
    x2 = int(max(x1 + 1, min(w_img, round(x + w + pw))))
    y2 = int(max(y1 + 1, min(h_img, round(y + h + ph))))
    roi = frame[y1:y2, x1:x2]
    if roi is None or roi.size == 0:
        return None
    return roi


def _apply_preprocs_frame_like_segmentation(frame: np.ndarray, preprocs: Sequence[Any]) -> np.ndarray:
    import cv2  # noqa: PLC0415

    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if not preprocs:
        return frame
    if frame.ndim == 2:
        out = frame
        for p in preprocs:
            out = p.apply_to_frame(out)
        return out
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    for p in preprocs:
        rgb = p.apply_to_frame(rgb)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _build_runtime_preprocs(classification_cfg: Dict[str, Any]) -> Tuple[List[Any], List[Any]]:
    runtime = dict((classification_cfg or {}).get("runtime_preprocessing") or {})
    scheme_raw = runtime.get("scheme", "A")
    scheme = str(scheme_raw).strip().upper()
    if scheme in {"GLOBAL", "A"}:
        scheme = "A"
    elif scheme in {"ROI", "B"}:
        scheme = "B"
    elif scheme in {"HYBRID", "C"}:
        scheme = "C"
    else:
        scheme = "A"

    step_defs = runtime.get("preproc_steps") or []
    if isinstance(step_defs, (str, bytes)) or not isinstance(step_defs, Sequence):
        return [], []

    global_preprocs: List[Any] = []
    roi_preprocs: List[Any] = []
    for step in step_defs:
        if not isinstance(step, dict):
            continue
        name = step.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        cls = PREPROC_REGISTRY.get(name)
        if cls is None:
            continue
        params = step.get("params", {})
        if scheme == "A":
            global_preprocs.append(cls(params))
        elif scheme == "B":
            roi_preprocs.append(cls(params))
        else:
            # Scheme C follows segmentation runtime behavior:
            # detector keeps global preprocs, but segmentation (and texture-pretrain
            # ROI extraction that mirrors segmentation) crops from RAW then applies
            # ROI preprocs. Therefore classification-side ROI generation should not
            # apply any global preprocs here.
            roi_preprocs.append(cls(params))
    return global_preprocs, roi_preprocs


def _inject_runtime_preprocessing_into_feature_cfg(
    classification_cfg: Dict[str, Any],
    feature_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Attach runtime preprocessing config to texture-capable feature extractors.

    This keeps inference-time texture ROI extraction aligned with texture pretrain
    ROI generation, which already consumes ``runtime_preprocessing`` from
    classification config.
    """
    cfg = dict(feature_cfg or {})
    feature_name = _canonical_feature_extractor_name(cfg.get("name", ""))
    cfg["name"] = feature_name
    if feature_name not in _TEXTURE_BACKBONE_FEATURES:
        return cfg

    runtime_cfg = dict((classification_cfg or {}).get("runtime_preprocessing") or {})
    params = dict(cfg.get("params") or {})
    params["_runtime_texture_preprocessing"] = runtime_cfg
    cfg["params"] = params
    return cfg


def _normalise_texture_mode_engine(mode: Any) -> str:
    mode_lc = str(mode or "freeze").strip().lower()
    aliases = {
        "freez": "freeze",
        "frozen": "freeze",
        "pretrained": "pretrain",
    }
    mode_lc = aliases.get(mode_lc, mode_lc)
    if mode_lc not in {"freeze", "learnable", "pretrain"}:
        return "freeze"
    return mode_lc


def _infer_texture_roi_pad_ratio_default(params: Dict[str, Any]) -> float:
    mode = _normalise_texture_mode_engine(params.get("texture_mode", "freeze"))
    pretrained_enabled = mode == "pretrain" or bool(params.get("pretrained_backbone", True))
    return 0.2 if pretrained_enabled else 0.0


def _resolve_texture_roi_pad_ratio(
    *,
    params: Dict[str, Any],
    texture_pretrain_cfg: Optional[Dict[str, Any]] = None,
) -> float:
    tp_cfg = dict(texture_pretrain_cfg or {})
    raw = params.get("roi_pad_ratio", None)
    if raw is None:
        raw = tp_cfg.get("roi_pad_ratio", None)
    if raw is None:
        raw = _infer_texture_roi_pad_ratio_default(params)
    try:
        return max(0.0, float(raw))
    except Exception:
        return _infer_texture_roi_pad_ratio_default(params)


def _inject_texture_roi_pad_ratio_default(feature_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(feature_cfg or {})
    feature_name = _canonical_feature_extractor_name(cfg.get("name", ""))
    cfg["name"] = feature_name
    if feature_name not in _TEXTURE_BACKBONE_FEATURES:
        return cfg

    params = dict(cfg.get("params") or {})
    if params.get("roi_pad_ratio") is not None:
        return cfg

    params["roi_pad_ratio"] = _infer_texture_roi_pad_ratio_default(params)
    cfg["params"] = params
    return cfg


def _build_texture_pretrain_auto_root(
    *,
    cache_dir: Path,
    dataset_root: str,
    train_videos: Dict[str, List[FramePrediction]],
    feature_name: str,
    backbone: str,
    embedding_dim: int,
    input_size: int,
    max_frames_per_video: int,
    val_ratio: float,
    roi_pad_ratio: float,
    seed: int,
    runtime_preprocessing: Optional[Dict[str, Any]] = None,
) -> Path:
    runtime_cfg = dict(runtime_preprocessing or {})
    step_defs = runtime_cfg.get("preproc_steps") or []
    normalized_steps: List[Dict[str, Any]] = []
    if isinstance(step_defs, Sequence) and not isinstance(step_defs, (str, bytes)):
        for step in step_defs:
            if not isinstance(step, dict):
                continue
            name = str(step.get("name", "")).strip()
            if not name:
                continue
            normalized_steps.append(
                {
                    "name": name,
                    "params": step.get("params", {}) or {},
                }
            )
    identity = {
        "schema": "texture_pretrain_auto_data_v3",
        "dataset_root": str(Path(dataset_root).resolve()),
        "train_videos": sorted(str(v) for v in train_videos.keys()),
        "feature_name": str(feature_name),
        "backbone": str(backbone),
        "embedding_dim": int(embedding_dim),
        "input_size": int(input_size),
        "max_frames_per_video": int(max_frames_per_video),
        "val_ratio": float(val_ratio),
        "roi_pad_ratio": float(roi_pad_ratio),
        "seed": int(seed),
        "runtime_preprocessing": {
            "scheme": str(runtime_cfg.get("scheme", "A")).strip().upper(),
            "preproc_steps": normalized_steps,
        },
    }
    packed = json.dumps(identity, ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256(packed.encode("utf-8")).hexdigest()[:24]
    return cache_dir / "auto_data" / f"shared_{key}"


def _ensure_texture_pretrain_ckpt(
    *,
    classification_cfg: Dict[str, any],  # noqa: ANN001
    feature_cfg: Dict[str, any],  # noqa: ANN001
    dataset_root: str,
    train_videos: Dict[str, List[FramePrediction]],
    labels: Dict[str, int],
    results_dir: str,
    logger: Callable[[str], None],
) -> Dict[str, any]:  # noqa: ANN001
    cfg = dict(feature_cfg or {})
    feature_name = _canonical_feature_extractor_name(cfg.get("name", ""))
    cfg["name"] = feature_name
    params = dict(cfg.get("params") or {})

    if feature_name not in _TEXTURE_BACKBONE_FEATURES:
        return cfg

    mode = str(params.get("texture_mode", "")).strip().lower()

    if mode != "pretrain":
        return cfg

    ckpt = params.get("texture_pretrain_ckpt")
    if isinstance(ckpt, str) and ckpt.strip() and os.path.exists(ckpt):
        return cfg

    logger(
        "[Classification] texture_mode=pretrain detected without valid checkpoint; "
        "auto-running Stage-1 texture pretraining (with cache)."
    )
    tp_cfg = dict((classification_cfg or {}).get("texture_pretrain") or {})
    embedding_dim = _infer_texture_embedding_dim(feature_name, params, tp_cfg)

    backbone = str(params.get("texture_backbone", tp_cfg.get("backbone", "convnext_tiny")))
    input_size = int(tp_cfg.get("input_size", params.get("texture_image_size", 96)))
    max_frames_per_video = int(tp_cfg.get("max_frames_per_video", 16))
    val_ratio = float(tp_cfg.get("val_ratio", 0.2))
    roi_pad_ratio = _resolve_texture_roi_pad_ratio(params=params, texture_pretrain_cfg=tp_cfg)

    tp_seed = int(tp_cfg.get("seed", 42))
    cache_dir = Path(tp_cfg.get("cache_dir", "ckpt/texture_pretrain_cache")).resolve()
    runtime_cfg = dict((classification_cfg or {}).get("runtime_preprocessing") or {})
    auto_root = _build_texture_pretrain_auto_root(
        cache_dir=cache_dir,
        dataset_root=dataset_root,
        train_videos=train_videos,
        feature_name=feature_name,
        backbone=backbone,
        embedding_dim=embedding_dim,
        input_size=input_size,
        max_frames_per_video=max_frames_per_video,
        val_ratio=val_ratio,
        roi_pad_ratio=roi_pad_ratio,
        seed=tp_seed,
        runtime_preprocessing=runtime_cfg,
    )
    roi_dir = auto_root / "roi_images"
    roi_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = auto_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = manifest_dir / "train.csv"
    val_manifest = manifest_dir / "val.csv"
    reuse_roi_manifests = bool(train_manifest.exists() and train_manifest.stat().st_size > 0)
    if reuse_roi_manifests:
        logger(f"[Classification] Auto texture pretrain ROI manifest cache hit: {train_manifest}")
    else:
        rows: List[Tuple[str, int, str]] = []  # (subject, label, image_path)
        runtime_global_preprocs, runtime_roi_preprocs = _build_runtime_preprocs(classification_cfg)
        for video_path, preds in sorted(train_videos.items(), key=lambda kv: kv[0]):
            subject = _subject_from_video_path(video_path, dataset_root)
            if subject not in labels:
                continue
            label = int(labels[subject])
            if not preds:
                continue

            idx_pick = np.linspace(
                0,
                max(0, len(preds) - 1),
                num=min(max_frames_per_video, len(preds)),
                dtype=int,
            )
            idx_pick = sorted(set(int(v) for v in idx_pick.tolist()))

            try:
                import cv2  # noqa: PLC0415
                cap = cv2.VideoCapture(video_path)
            except Exception:
                cap = None

            if cap is None or not cap.isOpened():
                continue

            try:
                for i in idx_pick:
                    p = preds[i]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(p.frame_index))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue

                    frame_for_crop = frame
                    if runtime_global_preprocs:
                        frame_for_crop = _apply_preprocs_frame_like_segmentation(frame_for_crop, runtime_global_preprocs)

                    seg = getattr(p, "segmentation", None)
                    seg_roi_bbox = getattr(seg, "roi_bbox", None) if seg is not None else None
                    use_bbox = tuple(seg_roi_bbox) if seg_roi_bbox is not None else p.bbox
                    pad = 0.0 if seg_roi_bbox is not None else roi_pad_ratio

                    roi = _crop_roi_safe(frame_for_crop, use_bbox, pad_ratio=pad)
                    if roi is None:
                        continue

                    if runtime_roi_preprocs:
                        roi = _apply_preprocs_frame_like_segmentation(roi, runtime_roi_preprocs)

                    fn = f"{subject}__{Path(video_path).stem}__f{int(p.frame_index):06d}.png"
                    out_path = roi_dir / fn
                    cv2.imwrite(str(out_path), roi)
                    rows.append((subject, label, str(out_path.resolve())))
            finally:
                cap.release()

        if not rows:
            raise RuntimeError(
                "Auto texture pretraining failed: no ROI samples could be generated from training videos."
            )

        # subject-level split
        subjects = sorted(set(r[0] for r in rows))
        rng = np.random.default_rng(int(tp_cfg.get("seed", 42)))
        rng.shuffle(subjects)
        n_val = int(round(len(subjects) * val_ratio)) if len(subjects) > 1 else 0
        n_val = max(0, min(n_val, max(0, len(subjects) - 1)))
        val_subjects = set(subjects[:n_val])

        train_rows = [r for r in rows if r[0] not in val_subjects]
        val_rows = [r for r in rows if r[0] in val_subjects]

        with train_manifest.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            for _, lbl, img in train_rows:
                w.writerow([img, lbl])

        with val_manifest.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            for _, lbl, img in val_rows:
                w.writerow([img, lbl])

    pretrain_yaml = auto_root / "texture_pretrain_auto.yaml"
    pretrain_save = Path(tp_cfg.get("save_path", str(auto_root / "best.pth"))).resolve()
    needs_texture_head = (
        feature_name.startswith("tab_x")
        or feature_name.startswith("tsc_v5")
        or feature_name.startswith("tsc_vx")
        or feature_name.startswith("tsc_xs")
    )
    save_backbone_only = bool(tp_cfg.get("save_backbone_only", True))
    if needs_texture_head:
        save_backbone_only = False
    payload = {
        "texture_pretrain": {
            "enable": True,
            "backbone": backbone,
            "num_classes": int(tp_cfg.get("num_classes", 2)),
            "embedding_dim": int(tp_cfg.get("embedding_dim", embedding_dim)),
            "input_size": input_size,
            "batch_size": int(tp_cfg.get("batch_size", 32)),
            "epochs": int(tp_cfg.get("epochs", 30)),
            "lr": float(tp_cfg.get("lr", 1e-4)),
            "weight_decay": float(tp_cfg.get("weight_decay", 1e-4)),
            "save_path": str(pretrain_save),
            "save_backbone_only": save_backbone_only,
            "optimizer": str(tp_cfg.get("optimizer", "adamw")),
            "scheduler": str(tp_cfg.get("scheduler", "cosine")),
            "num_workers": int(tp_cfg.get("num_workers", 0)),
            "device": str(tp_cfg.get("device", "auto")),
            "amp": bool(tp_cfg.get("amp", True)),
            "head_type": str(tp_cfg.get("head_type", "linear")),
            "hidden_dim": int(tp_cfg.get("hidden_dim", 256)),
            "dropout": float(tp_cfg.get("dropout", 0.2)),
            "pretrained_imagenet": bool(tp_cfg.get("pretrained_imagenet", True)),
            "force_official_pretrained": bool(tp_cfg.get("force_official_pretrained", True)),
            "cache_enabled": bool(tp_cfg.get("cache_enabled", True)),
            "cache_dir": str(cache_dir),
            "train_manifest": str(train_manifest.resolve()),
            "val_manifest": (
                str(val_manifest.resolve())
                if val_manifest.exists() and val_manifest.stat().st_size > 0
                else None
            ),
        }
    }

    with pretrain_yaml.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    try:
        import yaml as _yaml  # noqa: PLC0415

        with pretrain_yaml.open("w", encoding="utf-8") as f:
            _yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    except Exception:
        pass

    from ..texture_pretrain.train_texture import run_from_config as _run_texture_pretrain  # noqa: PLC0415

    summary = _run_texture_pretrain(str(pretrain_yaml))
    best_ckpt = str(summary.get("best_ckpt") or "").strip()
    if not best_ckpt or not os.path.exists(best_ckpt):
        raise RuntimeError("Auto texture pretraining finished but no valid best_ckpt was produced.")

    params["texture_mode"] = "pretrain"
    params["texture_pretrain_ckpt"] = best_ckpt
    _cached = bool(summary.get("cached", False))
    _epochs = summary.get("epochs")
    _device = summary.get("device")
    _best_metric = summary.get("best_metric")
    logger(
        "[Classification] Auto texture pretrain summary: "
        f"cached={_cached}, epochs={_epochs}, device={_device}, best_metric={_best_metric}"
    )
    logger(f"[Classification] Auto texture pretrain ready: ckpt={best_ckpt}")
    if summary.get("cache_key"):
        logger(f"[Classification] Auto texture pretrain cache_key={summary.get('cache_key')}")

    updated = dict(cfg)
    updated["params"] = params
    return updated


def _normalise_motion_mode_engine(mode: Any) -> str:
    mode_lc = str(mode or "freeze").strip().lower()
    aliases = {
        "freez": "freeze",
        "frozen": "freeze",
        "pretrained": "pretrain",
    }
    return aliases.get(mode_lc, mode_lc)


def _resolve_torch_device(device: str):  # noqa: ANN001
    import torch  # noqa: PLC0415

    dev = str(device or "auto").strip().lower()
    if dev == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev)


def _motion_pretrain_cache_path(
    *,
    cache_dir: Path,
    dataset_root: str,
    feature_name: str,
    train_videos: Dict[str, List[FramePrediction]],
    labels: Dict[str, int],
    params: Dict[str, Any],
    mp_cfg: Dict[str, Any],
) -> Tuple[Path, str, Dict[str, Any]]:
    train_items: List[Dict[str, Any]] = []
    for video_path in sorted(train_videos.keys()):
        subject = _subject_from_video_path(video_path, dataset_root)
        if subject not in labels:
            continue
        train_items.append(
            {
                "path": str(Path(video_path).resolve()),
                "subject": str(subject),
                "label": int(labels[subject]),
            }
        )

    identity = {
        "schema": "moment_motion_pretrain_v1",
        "dataset_root": str(Path(dataset_root).resolve()),
        "feature_name": str(feature_name),
        "train_items": train_items,
        "moment_model_name": str(params.get("moment_model_name", "AutonLab/MOMENT-1-base")),
        "moment_input_steps": int(params.get("moment_input_steps", 256)),
        "motion_dim": int(params.get("moment_pca_dim", 12)),
        "motion_projection_seed": int(mp_cfg.get("seed", params.get("motion_projection_seed", 42))),
        "epochs": int(mp_cfg.get("epochs", 30)),
        "lr": float(mp_cfg.get("lr", 1e-3)),
        "weight_decay": float(mp_cfg.get("weight_decay", 1e-4)),
        "batch_size": int(mp_cfg.get("batch_size", 32)),
        "val_ratio": float(mp_cfg.get("val_ratio", 0.2)),
        "scale_source": "feature_extractor_runtime",
    }
    packed = json.dumps(identity, ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256(packed.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"moment_motion_{key}.pth", key, identity


def _save_motion_projection_checkpoint(
    *,
    ckpt_path: Path,
    input_dim: int,
    motion_dim: int,
    projection_state_dict: Dict[str, Any],
    identity: Dict[str, Any],
    summary: Dict[str, Any],
) -> None:
    import torch  # noqa: PLC0415

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "moment_motion_pretrain_projection",
        "schema": "moment_motion_pretrain_v1",
        "motion_input_dim": int(input_dim),
        "motion_embedding_dim": int(motion_dim),
        "projection_state_dict": {k: v.detach().cpu() for k, v in projection_state_dict.items()},
        "identity": identity,
        "summary": summary,
    }
    torch.save(payload, str(ckpt_path))
    meta_path = ckpt_path.with_suffix(".json")
    meta_payload = {
        "ckpt": str(ckpt_path),
        "motion_input_dim": int(input_dim),
        "motion_embedding_dim": int(motion_dim),
        "identity": identity,
        "summary": summary,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False, indent=2)


def _fit_motion_projection_pretrain(
    *,
    X: np.ndarray,
    y: np.ndarray,
    motion_dim: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    val_ratio: float,
    subjects: Sequence[str],
    device: Any,
) -> Dict[str, Any]:
    import torch  # noqa: PLC0415
    import torch.nn as _nn  # noqa: PLC0415

    rng = np.random.default_rng(int(seed))
    X = np.asarray(X, dtype=np.float32)
    y_raw = np.asarray(y, dtype=np.int64)
    class_values = sorted(int(v) for v in set(y_raw.tolist()))
    class_to_idx = {value: idx for idx, value in enumerate(class_values)}
    y_idx = np.asarray([class_to_idx[int(v)] for v in y_raw], dtype=np.int64)

    input_dim = int(X.shape[1])
    n_classes = int(len(class_values))
    with torch.random.fork_rng():
        torch.manual_seed(int(seed))
        projection = _nn.Sequential(
            _nn.Linear(input_dim, int(motion_dim)),
            _nn.LayerNorm(int(motion_dim)),
            _nn.GELU(),
        )
        head = _nn.Linear(int(motion_dim), n_classes)

    model = _nn.Sequential(projection, head).to(device)
    unique_subjects = sorted(set(str(s) for s in subjects))
    rng.shuffle(unique_subjects)
    n_val = int(round(len(unique_subjects) * float(val_ratio))) if len(unique_subjects) > 1 else 0
    n_val = max(0, min(n_val, max(0, len(unique_subjects) - 1)))
    val_subjects = set(unique_subjects[:n_val])
    val_idx = np.asarray([i for i, s in enumerate(subjects) if str(s) in val_subjects], dtype=np.int64)
    train_idx = np.asarray([i for i, s in enumerate(subjects) if str(s) not in val_subjects], dtype=np.int64)
    if train_idx.size == 0:
        train_idx = np.arange(X.shape[0], dtype=np.int64)
        val_idx = np.asarray([], dtype=np.int64)

    x_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_idx, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    criterion = _nn.CrossEntropyLoss()

    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    train_idx_np = train_idx.copy()
    for epoch in range(1, int(epochs) + 1):
        model.train()
        rng.shuffle(train_idx_np)
        losses: List[float] = []
        bs = max(1, int(batch_size))
        for start in range(0, int(train_idx_np.size), bs):
            idx_np = train_idx_np[start : start + bs]
            idx = torch.tensor(idx_np, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(x_t.index_select(0, idx))
            loss = criterion(logits, y_t.index_select(0, idx))
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        model.eval()
        with torch.no_grad():
            if val_idx.size > 0:
                idx = torch.tensor(val_idx, dtype=torch.long, device=device)
                logits = model(x_t.index_select(0, idx))
                pred = logits.argmax(dim=1)
                score = float((pred == y_t.index_select(0, idx)).float().mean().cpu().item())
            else:
                idx = torch.tensor(train_idx, dtype=torch.long, device=device)
                logits = model(x_t.index_select(0, idx))
                loss = criterion(logits, y_t.index_select(0, idx))
                score = -float(loss.detach().cpu().item())

        if score > best_score:
            best_score = score
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in projection.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in projection.state_dict().items()}

    return {
        "projection_state_dict": best_state,
        "best_score": float(best_score),
        "best_epoch": int(best_epoch),
        "n_classes": n_classes,
        "class_values": class_values,
        "train_n": int(train_idx.size),
        "val_n": int(val_idx.size),
    }


def _ensure_motion_pretrain_ckpt(
    *,
    classification_cfg: Dict[str, any],  # noqa: ANN001
    feature_cfg: Dict[str, any],  # noqa: ANN001
    dataset_root: str,
    train_videos: Dict[str, List[FramePrediction]],
    labels: Dict[str, int],
    results_dir: str,
    logger: Callable[[str], None],
) -> Dict[str, any]:  # noqa: ANN001
    cfg = dict(feature_cfg or {})
    feature_name = _canonical_feature_extractor_name(cfg.get("name", ""))
    cfg["name"] = feature_name
    params = dict(cfg.get("params") or {})
    if feature_name not in _MOTION_PRETRAIN_FEATURES:
        return cfg

    feature_cls = FEATURE_EXTRACTOR_REGISTRY.get(feature_name)
    if feature_cls is None:
        raise KeyError(f"Unknown feature extractor for motion pretrain: {feature_name}")
    default_params = dict(getattr(feature_cls, "DEFAULT_CONFIG", {}) or {})
    effective_params = {**default_params, **params}

    mode = _normalise_motion_mode_engine(effective_params.get("motion_mode", "freeze"))
    if mode != "pretrain":
        return cfg

    ckpt = params.get("motion_pretrain_ckpt")
    if isinstance(ckpt, str) and ckpt.strip() and os.path.exists(ckpt):
        return cfg

    mp_cfg = dict((classification_cfg or {}).get("motion_pretrain") or {})
    cache_enabled = bool(mp_cfg.get("cache_enabled", True))
    cache_dir = Path(mp_cfg.get("cache_dir", "ckpt/motion_pretrain_cache")).resolve()
    if not cache_enabled:
        cache_dir = Path(results_dir).resolve() / "motion_pretrain_auto"

    cache_path, cache_key, identity = _motion_pretrain_cache_path(
        cache_dir=cache_dir,
        dataset_root=dataset_root,
        feature_name=feature_name,
        train_videos=train_videos,
        labels=labels,
        params=effective_params,
        mp_cfg=mp_cfg,
    )
    if cache_enabled and cache_path.exists():
        params["motion_mode"] = "pretrain"
        params["motion_pretrain_ckpt"] = str(cache_path)
        updated = dict(cfg)
        updated["params"] = params
        logger(f"[Classification] Auto MOMENT motion pretrain cache hit: ckpt={cache_path}")
        logger(f"[Classification] Auto MOMENT motion pretrain cache_key={cache_key}")
        return updated

    logger(
        "[Classification] motion_mode=pretrain detected without valid checkpoint; "
        "auto-training frozen-MOMENT projection head (with cache)."
    )

    import torch  # noqa: PLC0415
    import torch.nn as _nn  # noqa: PLC0415

    embed_params = dict(effective_params)
    embed_params["motion_mode"] = "freeze"
    embed_params.setdefault("texture_mode", "freeze")
    embed_extractor = feature_cls(embed_params)

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    subjects: List[str] = []
    for video_path, samples in sorted(train_videos.items(), key=lambda kv: kv[0]):
        subject = _subject_from_video_path(video_path, dataset_root)
        if subject not in labels or not samples:
            continue
        motion_samples = samples
        scaler = getattr(embed_extractor, "_scaled_samples_for_video", None)
        if callable(scaler):
            motion_samples = scaler(samples, video_path)
        motion_info = embed_extractor._extract_moment_motion_vector(motion_samples)
        raw_motion = motion_info.get("_raw_moment_embedding")
        if raw_motion is None:
            continue
        arr = np.asarray(raw_motion, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        X_rows.append(arr)
        y_rows.append(int(labels[subject]))
        subjects.append(str(subject))

    if not X_rows:
        raise RuntimeError("Auto MOMENT motion pretraining failed: no MOMENT embeddings could be extracted.")

    X = np.vstack(X_rows).astype(np.float32)
    y = np.asarray(y_rows, dtype=np.int64)
    motion_dim = int(effective_params.get("moment_pca_dim", X.shape[1]))
    seed = int(mp_cfg.get("seed", effective_params.get("motion_projection_seed", 42)))
    device = _resolve_torch_device(str(mp_cfg.get("device", effective_params.get("moment_device", "auto"))))

    if len(set(y.tolist())) < 2:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            projection = _nn.Sequential(
                _nn.Linear(int(X.shape[1]), int(motion_dim)),
                _nn.LayerNorm(int(motion_dim)),
                _nn.GELU(),
            )
        summary = {
            "cached": False,
            "trained": False,
            "reason": "single_class_training_fold",
            "n_samples": int(X.shape[0]),
            "n_classes": 1,
            "cache_key": cache_key,
        }
        _save_motion_projection_checkpoint(
            ckpt_path=cache_path,
            input_dim=int(X.shape[1]),
            motion_dim=motion_dim,
            projection_state_dict=projection.state_dict(),
            identity=identity,
            summary=summary,
        )
        logger(
            "[Classification] WARNING: MOMENT motion pretrain saw only one class; "
            "cached deterministic projection instead."
        )
    else:
        fit_summary = _fit_motion_projection_pretrain(
            X=X,
            y=y,
            motion_dim=motion_dim,
            seed=seed,
            epochs=int(mp_cfg.get("epochs", 30)),
            batch_size=int(mp_cfg.get("batch_size", 32)),
            lr=float(mp_cfg.get("lr", 1e-3)),
            weight_decay=float(mp_cfg.get("weight_decay", 1e-4)),
            val_ratio=float(mp_cfg.get("val_ratio", 0.2)),
            subjects=subjects,
            device=device,
        )
        summary = {
            "cached": False,
            "trained": True,
            "n_samples": int(X.shape[0]),
            "cache_key": cache_key,
            **{k: v for k, v in fit_summary.items() if k != "projection_state_dict"},
        }
        _save_motion_projection_checkpoint(
            ckpt_path=cache_path,
            input_dim=int(X.shape[1]),
            motion_dim=motion_dim,
            projection_state_dict=fit_summary["projection_state_dict"],
            identity=identity,
            summary=summary,
        )

    params["motion_mode"] = "pretrain"
    params["motion_pretrain_ckpt"] = str(cache_path)
    updated = dict(cfg)
    updated["params"] = params
    logger(
        "[Classification] Auto MOMENT motion pretrain ready: "
        f"ckpt={cache_path}, cache_key={cache_key}, samples={len(X_rows)}"
    )
    return updated


def _subject_from_video_path(path: str, dataset_root: str | None = None) -> str:
    """Derive subject ID from video path.

    Strategy:
    1. If *dataset_root* is given, compute the relative path; if there is a
       parent directory component, use the first directory name as subject.
    2. Otherwise, fall back to extracting leading digits from the filename stem.
    """
    # Try directory-based derivation first
    if dataset_root:
        try:
            rel = os.path.relpath(path, dataset_root)
            parts = Path(rel).parts
            if len(parts) > 1:
                # e.g. "n001/D.avi" ??subject = "n001"
                subject = _normalise_subject_token(parts[0])
                if subject:
                    return subject
        except Exception:
            pass

    # Fallback: leading digits from filename
    stem = os.path.splitext(os.path.basename(path))[0]
    digits = []
    for ch in stem:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if digits:
        return "".join(digits)
    if "_" in stem:
        prefix = _normalise_subject_token(stem.split("_")[0])
        if prefix:
            return prefix
    return _normalise_subject_token(stem) or stem


def _annotation_to_predictions(annotation: Dict[str, any]) -> List[FramePrediction]:  # noqa: ANN001
    frames = annotation.get("frames", {})
    samples: List[FramePrediction] = []
    for fi_str, boxes in frames.items():
        try:
            fi = int(fi_str)
        except Exception:
            try:
                fi = int(float(fi_str))
            except Exception:
                continue
        if not boxes:
            continue
        bbox = boxes[0]
        if bbox is None:
            continue
        try:
            x, y, w, h = map(float, bbox)
        except Exception:
            continue
        samples.append(FramePrediction(fi, (x, y, w, h), None))
    samples.sort(key=lambda s: s.frame_index)
    return samples


def _load_subject_labels(label_path: str) -> Dict[str, int]:
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"Label file not found: {label_path}")
    mapping: Dict[str, int] = {}
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            subj, label = parts[0], parts[1]
            try:
                mapping[subj] = int(label)
            except Exception:
                continue
    return mapping


def _texture_age_residual_cfg(config: Dict[str, Any]) -> Dict[str, Any]:
    fe_cfg = (config or {}).get("feature_engineering")
    if isinstance(fe_cfg, dict):
        cfg = fe_cfg.get("texture_age_residual")
        if isinstance(cfg, dict):
            return dict(cfg)
    legacy = (config or {}).get("texture_age_residual")
    return dict(legacy) if isinstance(legacy, dict) else {}


def _tsc_texture_age_residual_cfg(config: Dict[str, Any]) -> Dict[str, Any]:
    fe_cfg = (config or {}).get("feature_engineering")
    if isinstance(fe_cfg, dict):
        cfg = fe_cfg.get("tsc_texture_age_residual")
        if isinstance(cfg, dict):
            return dict(cfg)
    legacy = (config or {}).get("tsc_texture_age_residual")
    return dict(legacy) if isinstance(legacy, dict) else {}


def _extract_subject_age_years(*tokens: Any) -> Optional[float]:
    for token in tokens:
        if token is None:
            continue
        text = str(token)
        match = _AGE_RE.search(text)
        if match is None:
            continue
        try:
            age = float(match.group(1))
        except Exception:
            continue
        if 0.0 < age < 130.0:
            return age
    return None


def _entity_age_array(
    entities: Sequence[str],
    owners: Dict[str, str],
    sources: Dict[str, List[str]],
    fallback: float,
) -> np.ndarray:
    ages: List[float] = []
    for entity in entities:
        source_tokens: List[Any] = []
        for source in sources.get(entity, []) or []:
            source_tokens.extend([source, os.path.basename(str(source)), os.path.dirname(str(source))])
        age = _extract_subject_age_years(entity, owners.get(entity), *source_tokens)
        ages.append(float(age) if age is not None else float(fallback))
    return np.asarray(ages, dtype=np.float64)


def _fit_texture_age_residual_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_entities: Sequence[str],
    train_owner: Dict[str, str],
    train_sources: Dict[str, List[str]],
    feature_names: Sequence[str],
    config: Dict[str, Any],
    logger: Callable[[str], None],
) -> Tuple[np.ndarray, List[str], Optional[Dict[str, Any]]]:
    cfg = _texture_age_residual_cfg(config)
    if not bool(cfg.get("enabled", False)):
        return X_train, list(feature_names), None

    names = list(feature_names)
    score_key = str(cfg.get("score_key", "cnn_disease_soft_ratio"))
    if score_key not in names:
        logger(f"[Classification] texture_age_residual skipped: feature '{score_key}' not found.")
        return X_train, names, None

    if X_train.ndim != 2 or X_train.shape[0] == 0:
        return X_train, names, None

    score_idx = int(names.index(score_key))
    raw_ages = np.asarray(
        [
            _extract_subject_age_years(
                entity,
                train_owner.get(entity),
                *([
                    token
                    for source in (train_sources.get(entity, []) or [])
                    for token in (source, os.path.basename(str(source)), os.path.dirname(str(source)))
                ]),
            )
            for entity in train_entities
        ],
        dtype=object,
    )
    finite_age_values = np.asarray(
        [float(v) for v in raw_ages if v is not None and np.isfinite(float(v))],
        dtype=np.float64,
    )
    fallback_age = float(np.nanmedian(finite_age_values)) if finite_age_values.size else float(cfg.get("fallback_age", 65.0))
    ages = _entity_age_array(train_entities, train_owner, train_sources, fallback_age)
    age_mean = float(np.mean(ages)) if ages.size else fallback_age
    age_std = float(np.std(ages)) if ages.size else 1.0
    if not np.isfinite(age_std) or age_std < 1e-9:
        age_std = 1.0
    age_z = (ages - age_mean) / age_std

    controls_only = bool(cfg.get("controls_only", True))
    fit_mask = (np.asarray(y_train, dtype=np.int64) == 0) if controls_only else np.ones_like(y_train, dtype=bool)
    min_fit = max(2, int(cfg.get("min_fit_samples", 2)))
    score = np.asarray(X_train[:, score_idx], dtype=np.float64)
    if int(np.sum(fit_mask)) >= min_fit:
        design = np.column_stack([np.ones(int(np.sum(fit_mask)), dtype=np.float64), age_z[fit_mask]])
        try:
            coef, *_ = np.linalg.lstsq(design, score[fit_mask], rcond=None)
            intercept = float(coef[0])
            slope = float(coef[1]) if len(coef) > 1 else 0.0
        except Exception:
            intercept = float(np.mean(score[fit_mask]))
            slope = 0.0
    else:
        intercept = float(np.mean(score[fit_mask])) if int(np.sum(fit_mask)) else float(np.mean(score))
        slope = 0.0

    expected = intercept + slope * age_z
    residual = score - expected

    append_residual = bool(cfg.get("append_residual", True))
    append_age = bool(cfg.get("append_age", True))
    append_expected = bool(cfg.get("append_expected", False))
    appended: List[Tuple[str, np.ndarray]] = []
    if append_residual:
        appended.append((f"{score_key}_age_residual", residual))
    if append_age:
        appended.append(("subject_age_z", age_z))
    if append_expected:
        appended.append((f"{score_key}_age_expected_control", expected))

    if not appended:
        return X_train, names, None

    extra = np.column_stack([values for _name, values in appended]).astype(np.float32)
    X_out = np.hstack([X_train, extra])
    appended_names = [name for name, _values in appended]
    names.extend(appended_names)
    state: Dict[str, Any] = {
        "score_key": score_key,
        "score_index": score_idx,
        "age_mean": age_mean,
        "age_std": age_std,
        "fallback_age": fallback_age,
        "intercept": intercept,
        "slope": slope,
        "append_residual": append_residual,
        "append_age": append_age,
        "append_expected": append_expected,
        "appended_names": appended_names,
        "controls_only": controls_only,
        "n_fit_samples": int(np.sum(fit_mask)),
    }
    logger(
        "[Classification] texture_age_residual enabled: "
        f"score_key={score_key}, appended={appended_names}, "
        f"control_baseline={intercept:.4f}+{slope:.4f}*age_z, n_fit={state['n_fit_samples']}"
    )
    return X_out, names, state


def _apply_texture_age_residual_features(
    X: np.ndarray,
    entities: Sequence[str],
    owners: Dict[str, str],
    sources: Dict[str, List[str]],
    state: Optional[Dict[str, Any]],
) -> np.ndarray:
    if not state or X.ndim != 2 or X.shape[0] == 0:
        return X
    score_idx = int(state.get("score_index", -1))
    if score_idx < 0 or score_idx >= X.shape[1]:
        return X
    ages = _entity_age_array(
        entities,
        owners,
        sources,
        float(state.get("fallback_age", 65.0)),
    )
    age_z = (ages - float(state.get("age_mean", 0.0))) / max(float(state.get("age_std", 1.0)), 1e-9)
    score = np.asarray(X[:, score_idx], dtype=np.float64)
    expected = float(state.get("intercept", 0.0)) + float(state.get("slope", 0.0)) * age_z
    residual = score - expected
    extra_cols: List[np.ndarray] = []
    if bool(state.get("append_residual", True)):
        extra_cols.append(residual)
    if bool(state.get("append_age", True)):
        extra_cols.append(age_z)
    if bool(state.get("append_expected", False)):
        extra_cols.append(expected)
    if not extra_cols:
        return X
    extra = np.column_stack(extra_cols).astype(np.float32)
    return np.hstack([X, extra])


def _infer_tsc_texture_layout(
    config: Dict[str, Any],
    n_features: int,
) -> Tuple[Optional[int], Optional[int], Optional[int], str]:
    feature_cfg = dict((config or {}).get("feature_extractor") or {})
    params = dict(feature_cfg.get("params") or {})
    feature_name = _canonical_feature_extractor_name(feature_cfg.get("name"))
    if not (feature_name.startswith("tsc_vx") or feature_name.startswith("tsc_xs")):
        return None, None, None, feature_name

    cfg = _tsc_texture_age_residual_cfg(config)
    n_steps = int(cfg.get("n_steps", params.get("n_steps", 256)))
    if n_steps <= 0:
        n_steps = 256

    variant = ""
    for suffix in ("_gd", "_gm", "_dm", "_g", "_d", "_m"):
        if feature_name.startswith(f"tsc_vx{suffix}") or feature_name.startswith(f"tsc_xs{suffix}"):
            variant = suffix
            break

    texture_soft_by_variant = {
        "": 3,
        "_gd": 1,
        "_dm": 2,
        "_d": 0,
    }
    n_vars_by_variant = {
        "": 4,
        "_gd": 2,
        "_gm": 3,
        "_dm": 3,
        "_g": 1,
        "_d": 1,
        "_m": 2,
    }
    if variant not in texture_soft_by_variant:
        return None, n_vars_by_variant.get(variant), n_steps, feature_name

    n_vars = int(cfg.get("n_vars", n_vars_by_variant.get(variant, 4)))
    if n_vars <= 0 or n_features != n_vars * n_steps:
        if n_steps > 0 and n_features % n_steps == 0:
            n_vars = int(n_features // n_steps)
        elif n_vars > 0 and n_features % n_vars == 0:
            n_steps = int(n_features // n_vars)
        else:
            return None, None, None, feature_name

    soft_channel = int(cfg.get("soft_channel", texture_soft_by_variant[variant]))
    if soft_channel < 0 or soft_channel >= n_vars:
        return None, n_vars, n_steps, feature_name
    return n_vars, n_steps, soft_channel, feature_name


def _fit_tsc_texture_age_residual_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_entities: Sequence[str],
    train_owner: Dict[str, str],
    train_sources: Dict[str, List[str]],
    config: Dict[str, Any],
    logger: Callable[[str], None],
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    cfg = _tsc_texture_age_residual_cfg(config)
    if not bool(cfg.get("enabled", False)):
        return X_train, None
    if X_train.ndim != 2 or X_train.shape[0] == 0:
        return X_train, None

    n_vars, n_steps, soft_channel, feature_name = _infer_tsc_texture_layout(config, X_train.shape[1])
    if n_vars is None or n_steps is None or soft_channel is None:
        logger(f"[Classification] tsc_texture_age_residual skipped for feature '{feature_name}'.")
        return X_train, None

    raw_ages = np.asarray(
        [
            _extract_subject_age_years(
                entity,
                train_owner.get(entity),
                *([
                    token
                    for source in (train_sources.get(entity, []) or [])
                    for token in (source, os.path.basename(str(source)), os.path.dirname(str(source)))
                ]),
            )
            for entity in train_entities
        ],
        dtype=object,
    )
    finite_age_values = np.asarray(
        [float(v) for v in raw_ages if v is not None and np.isfinite(float(v))],
        dtype=np.float64,
    )
    fallback_age = float(np.nanmedian(finite_age_values)) if finite_age_values.size else float(cfg.get("fallback_age", 65.0))
    ages = _entity_age_array(train_entities, train_owner, train_sources, fallback_age)
    age_mean = float(np.mean(ages)) if ages.size else fallback_age
    age_std = float(np.std(ages)) if ages.size else 1.0
    if not np.isfinite(age_std) or age_std < 1e-9:
        age_std = 1.0
    age_z = (ages - age_mean) / age_std

    controls_only = bool(cfg.get("controls_only", True))
    fit_mask = (np.asarray(y_train, dtype=np.int64) == 0) if controls_only else np.ones_like(y_train, dtype=bool)
    min_fit = max(2, int(cfg.get("min_fit_samples", 2)))

    mats = np.asarray(X_train, dtype=np.float32).reshape(X_train.shape[0], n_vars, n_steps)
    score = np.asarray(mats[:, soft_channel, :], dtype=np.float64)
    n_fit = int(np.sum(fit_mask))
    if n_fit >= min_fit:
        design = np.column_stack([np.ones(n_fit, dtype=np.float64), age_z[fit_mask]])
        try:
            coef, *_ = np.linalg.lstsq(design, score[fit_mask], rcond=None)
            intercept = np.asarray(coef[0], dtype=np.float64)
            slope = np.asarray(coef[1], dtype=np.float64) if coef.shape[0] > 1 else np.zeros((n_steps,), dtype=np.float64)
        except Exception:
            intercept = np.mean(score[fit_mask], axis=0)
            slope = np.zeros((n_steps,), dtype=np.float64)
    else:
        base = score[fit_mask] if n_fit else score
        intercept = np.mean(base, axis=0)
        slope = np.zeros((n_steps,), dtype=np.float64)

    expected = intercept.reshape(1, -1) + age_z.reshape(-1, 1) * slope.reshape(1, -1)
    mats[:, soft_channel, :] = (score - expected).astype(np.float32)
    X_out = mats.reshape(X_train.shape[0], n_vars * n_steps)

    state: Dict[str, Any] = {
        "feature_name": feature_name,
        "n_vars": int(n_vars),
        "n_steps": int(n_steps),
        "soft_channel": int(soft_channel),
        "age_mean": age_mean,
        "age_std": age_std,
        "fallback_age": fallback_age,
        "intercept": intercept.astype(float).tolist(),
        "slope": slope.astype(float).tolist(),
        "controls_only": controls_only,
        "n_fit_samples": n_fit,
    }
    logger(
        "[Classification] tsc_texture_age_residual enabled: "
        f"feature={feature_name}, soft_channel={soft_channel}, "
        f"n_vars={n_vars}, n_steps={n_steps}, n_fit={n_fit}"
    )
    return X_out.astype(np.float32), state


def _apply_tsc_texture_age_residual_features(
    X: np.ndarray,
    entities: Sequence[str],
    owners: Dict[str, str],
    sources: Dict[str, List[str]],
    state: Optional[Dict[str, Any]],
) -> np.ndarray:
    if not state or X.ndim != 2 or X.shape[0] == 0:
        return X
    n_vars = int(state.get("n_vars", 0) or 0)
    n_steps = int(state.get("n_steps", 0) or 0)
    soft_channel = int(state.get("soft_channel", -1))
    if n_vars <= 0 or n_steps <= 0 or soft_channel < 0 or soft_channel >= n_vars:
        return X
    if X.shape[1] != n_vars * n_steps:
        return X

    ages = _entity_age_array(
        entities,
        owners,
        sources,
        float(state.get("fallback_age", 65.0)),
    )
    age_z = (ages - float(state.get("age_mean", 0.0))) / max(float(state.get("age_std", 1.0)), 1e-9)
    intercept = np.asarray(state.get("intercept", [0.0] * n_steps), dtype=np.float64).reshape(1, n_steps)
    slope = np.asarray(state.get("slope", [0.0] * n_steps), dtype=np.float64).reshape(1, n_steps)
    mats = np.asarray(X, dtype=np.float32).reshape(X.shape[0], n_vars, n_steps)
    score = np.asarray(mats[:, soft_channel, :], dtype=np.float64)
    expected = intercept + age_z.reshape(-1, 1) * slope
    mats[:, soft_channel, :] = (score - expected).astype(np.float32)
    return mats.reshape(X.shape[0], n_vars * n_steps).astype(np.float32)


def _load_annotations_for_videos(video_paths: Sequence[str]) -> Dict[str, Dict[str, any]]:  # noqa: ANN401
    annotations: Dict[str, Dict[str, any]] = {}
    for video_path in video_paths:
        json_path = os.path.splitext(video_path)[0] + ".json"
        if not os.path.exists(json_path):
            continue
        try:
            annotations[video_path] = load_coco_vid(json_path)
        except Exception:
            continue
    return annotations


def _prepare_entity_features(
    feature_extractor,
    videos: Dict[str, List[FramePrediction]],
    level: str,
    logger: Callable[[str], None],
    dataset_root: str | None = None,
    *,
    fit_batch: bool = True,
    feature_cache_identity: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str], Dict[str, List[str]]]:
    """Extract features for every entity (video or subject).

    If the feature_extractor exposes a ``finalize_batch`` method (e.g. for
    batch PCA on texture features), it is called on the collected video-level
    feature dicts **before** subject aggregation.

    Parameters
    ----------
    fit_batch : bool
        Forwarded to ``finalize_batch(fit=...)``.  Use ``True`` for the
        training set (to fit PCA etc.) and ``False`` for the test set.
    """
    level_lc = str(level).lower()
    features: Dict[str, Dict[str, float]] = {}
    owners: Dict[str, str] = {}
    sources: Dict[str, List[str]] = {}
    has_finalize = callable(getattr(feature_extractor, "finalize_batch", None))
    required_raw_keys = _raw_video_feature_required_keys(feature_extractor)

    def _extract_video_features_cached(video_path: str, samples: Sequence[FramePrediction]) -> Tuple[Dict[str, Any], bool]:
        cache_key = _video_feature_cache_key(
            extraction_identity=feature_cache_identity,
            video_path=video_path,
            samples=samples,
        )
        cached = _get_cached_video_feature(cache_key)
        if cached is not None and _cached_video_feature_covers(cached, required_raw_keys):
            return cached, True
        vf = feature_extractor.extract_video(samples, video_path=video_path)
        _put_cached_video_feature(cache_key, vf)
        return _clone_video_feature_dict(vf), False

    if level_lc == "subject":
        # 1) Extract video-level features
        subject_video_feats: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        source_paths: Dict[str, List[str]] = defaultdict(list)
        all_video_feats: List[Dict[str, float]] = []
        video_meta: List[Tuple[str, int]] = []  # (subject, idx_in_subject_list)

        for video_path, samples in videos.items():
            subject = _subject_from_video_path(video_path, dataset_root)
            vf, cache_hit = _extract_video_features_cached(video_path, samples)
            idx = len(subject_video_feats[subject])
            subject_video_feats[subject].append(vf)
            source_paths[subject].append(video_path)
            all_video_feats.append(vf)
            video_meta.append((subject, idx))
            if cache_hit:
                video_id = os.path.splitext(os.path.basename(video_path))[0]
                logger(
                    f"[Classification] Video {video_id} (subject={subject}): reused cached raw features "
                    f"for {len(samples)} sample(s)"
                )

        # 2) Batch finalize (PCA etc.) on video-level features
        if has_finalize and all_video_feats:
            all_video_feats = list(feature_extractor.finalize_batch(all_video_feats, fit=fit_batch))
            # Rebuild per-subject dict from updated flat list
            subject_video_feats_new: Dict[str, List[Dict[str, float]]] = defaultdict(list)
            for (subj, _local_idx), vf in zip(video_meta, all_video_feats):
                subject_video_feats_new[subj].append(vf)
            subject_video_feats = subject_video_feats_new

        # 3) Aggregate to subject level
        for subject, feats in subject_video_feats.items():
            features[subject] = feature_extractor.aggregate_subject(feats)
            owners[subject] = subject
            sources[subject] = source_paths[subject]
            logger(f"[Classification] Subject {subject}: aggregated {len(feats)} video(s)")
    else:
        all_video_feats_flat: List[Dict[str, float]] = []
        entity_ids: List[str] = []

        for video_path, samples in videos.items():
            video_id = os.path.splitext(os.path.basename(video_path))[0]
            subject = _subject_from_video_path(video_path, dataset_root)
            # Use subject/video_id as the unique entity key to avoid collision when
            # multiple subjects share the same video filename (e.g. 001/Grasp.avi
            # and 004/Grasp.avi both mapping to entity_id "Grasp").
            unique_eid = f"{subject}/{video_id}"
            vf, cache_hit = _extract_video_features_cached(video_path, samples)
            all_video_feats_flat.append(vf)
            entity_ids.append(unique_eid)
            owners[unique_eid] = subject
            sources[unique_eid] = [video_path]
            if cache_hit:
                logger(
                    f"[Classification] Video {video_id} (subject={subject}): reused cached raw features "
                    f"for {len(samples)} sample(s)"
                )
            else:
                logger(f"[Classification] Video {video_id} (subject={subject}): extracted {len(samples)} sample(s)")

        if has_finalize and all_video_feats_flat:
            all_video_feats_flat = list(feature_extractor.finalize_batch(all_video_feats_flat, fit=fit_batch))

        for eid, vf in zip(entity_ids, all_video_feats_flat):
            features[eid] = vf

    return features, owners, sources


def _build_vectoriser(
    feature_extractor,
    level: str,
) -> FeatureVectoriser:
    order = feature_extractor.feature_order(level)
    return FeatureVectoriser(order)


def _filter_entities(
    entity_features: Dict[str, Dict[str, float]],
    entity_to_subject: Dict[str, str],
    labels: Dict[str, int],
    logger: Callable[[str], None],
) -> Sequence[str]:
    kept: List[str] = []
    for entity in sorted(entity_features.keys()):
        subject = entity_to_subject.get(entity)
        if subject is None or subject not in labels:
            logger(
                f"[Classification] Skip entity {entity}: "
                + ("missing subject mapping" if subject is None else "label not found")
            )
            continue
        kept.append(entity)
    return kept


def _exclude_loso_subjects(
    train_entities: Sequence[str],
    entity_to_subject: Dict[str, str],
    blocked_subjects: Sequence[str],
) -> Tuple[List[str], int, List[str]]:
    blocked = {
        _normalise_subject_token(str(token))
        for token in blocked_subjects
        if token is not None and _normalise_subject_token(str(token))
    }
    if not blocked:
        return list(train_entities), 0, []

    kept = [
        entity
        for entity in train_entities
        if _normalise_subject_token(entity_to_subject.get(entity)) not in blocked
    ]
    removed = int(len(train_entities) - len(kept))
    overlap = sorted(
        {
            _normalise_subject_token(entity_to_subject.get(entity))
            for entity in kept
            if _normalise_subject_token(entity_to_subject.get(entity)) in blocked
        }
    )
    return kept, removed, [str(v) for v in overlap if v is not None]


def _find_youden_threshold(
    y_true: np.ndarray,
    proba_positive: np.ndarray,
) -> Tuple[float, float]:
    """Find optimal decision threshold using Youden's Index.

    J(t) = Sensitivity(t) + Specificity(t) - 1 = TPR(t) + TNR(t) - 1

    Scanns all midpoint candidates between unique probabilities.

    Returns
    -------
    threshold : float
        Optimal decision threshold in [0, 1].
    j_score : float
        Youden's J statistic at the optimal threshold.
    """
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba_positive, dtype=float)

    unique_labels = np.unique(y_true)
    if len(unique_labels) != 2:
        return 0.5, 0.0  # degenerate: need exactly two classes
    neg_label, pos_label = int(unique_labels[0]), int(unique_labels[1])

    pos_total = int(np.sum(y_true == pos_label))
    neg_total = int(np.sum(y_true == neg_label))
    if pos_total == 0 or neg_total == 0:
        return 0.5, 0.0  # degenerate case

    unique_probs = np.unique(proba)
    if len(unique_probs) > 1:
        midpoints = (unique_probs[:-1] + unique_probs[1:]) / 2.0
        candidates = np.concatenate([[0.0, 0.5], unique_probs, midpoints])
    else:
        candidates = np.array([0.0, 0.5, float(unique_probs[0])])
    candidates = np.clip(np.sort(np.unique(candidates)), 0.0, 1.0)

    best_j = -2.0
    best_t = 0.5

    for t in candidates:
        y_hat = (proba >= t).astype(int)
        tp = int(np.sum((y_hat == 1) & (y_true == pos_label)))
        tn = int(np.sum((y_hat == 0) & (y_true == neg_label)))
        sensitivity = tp / pos_total
        specificity = tn / neg_total
        j = sensitivity + specificity - 1.0
        if j > best_j or (j == best_j and abs(t - 0.5) < abs(best_t - 0.5)):
            best_j = j
            best_t = float(t)

    return best_t, best_j


def _find_min_specificity_threshold(
    y_true: np.ndarray,
    proba_positive: np.ndarray,
    *,
    target_specificity: float = 0.80,
) -> Tuple[float, Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba_positive, dtype=float)

    unique_labels = np.unique(y_true)
    if len(unique_labels) != 2:
        return 0.5, {"sensitivity": 0.0, "specificity": 0.0, "accuracy": 0.0}
    neg_label, pos_label = int(unique_labels[0]), int(unique_labels[1])

    pos_total = int(np.sum(y_true == pos_label))
    neg_total = int(np.sum(y_true == neg_label))
    if pos_total == 0 or neg_total == 0:
        return 0.5, {"sensitivity": 0.0, "specificity": 0.0, "accuracy": 0.0}

    unique_probs = np.unique(proba)
    if len(unique_probs) > 1:
        midpoints = (unique_probs[:-1] + unique_probs[1:]) / 2.0
        candidates = np.concatenate([[0.0, 0.5, 1.0], unique_probs, midpoints])
    else:
        candidates = np.array([0.0, 0.5, 1.0, float(unique_probs[0])])
    candidates = np.clip(np.sort(np.unique(candidates)), 0.0, 1.0)

    target = max(0.0, min(1.0, float(target_specificity)))
    best: Optional[Tuple[Tuple[float, float, float, float], float, Dict[str, float]]] = None
    fallback: Optional[Tuple[Tuple[float, float, float, float], float, Dict[str, float]]] = None

    for t in candidates:
        y_hat = (proba >= t).astype(int)
        tp = int(np.sum((y_hat == 1) & (y_true == pos_label)))
        tn = int(np.sum((y_hat == 0) & (y_true == neg_label)))
        fp = int(np.sum((y_hat == 1) & (y_true == neg_label)))
        fn = int(np.sum((y_hat == 0) & (y_true == pos_label)))
        sensitivity = tp / pos_total
        specificity = tn / neg_total
        accuracy = (tp + tn) / max(1, y_true.size)
        metrics = {
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "accuracy": float(accuracy),
        }
        feasible_key = (sensitivity, accuracy, specificity, -abs(float(t) - 0.5))
        fallback_key = (specificity, sensitivity, accuracy, -abs(float(t) - 0.5))
        if specificity >= target and (best is None or feasible_key > best[0]):
            best = (feasible_key, float(t), metrics)
        if fallback is None or fallback_key > fallback[0]:
            fallback = (fallback_key, float(t), metrics)

    chosen = best if best is not None else fallback
    if chosen is None:
        return 0.5, {"sensitivity": 0.0, "specificity": 0.0, "accuracy": 0.0}
    return chosen[1], chosen[2]


def _binary_auc_score(y_true: np.ndarray, proba_positive: np.ndarray) -> Optional[float]:
    """Compute binary AUROC without requiring sklearn at call-site."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba_positive, dtype=float)
    if y_true.shape[0] != proba.shape[0] or y_true.size == 0:
        return None
    finite = np.isfinite(proba)
    y_true = y_true[finite]
    proba = proba[finite]
    labels = np.unique(y_true)
    if y_true.size == 0 or labels.size != 2:
        return None
    neg_label, pos_label = int(labels[0]), int(labels[1])
    pos_scores = proba[y_true == pos_label]
    neg_scores = proba[y_true == neg_label]
    if pos_scores.size == 0 or neg_scores.size == 0:
        return None
    greater = (pos_scores[:, None] > neg_scores[None, :]).sum(dtype=np.float64)
    ties = (pos_scores[:, None] == neg_scores[None, :]).sum(dtype=np.float64)
    auc = (greater + 0.5 * ties) / float(pos_scores.size * neg_scores.size)
    return float(auc)


def _loo_calib_probabilities(
    train_entities: Sequence[str],
    train_features: Dict[str, Dict[str, float]],
    entity_to_subject: Dict[str, str],
    labels: Dict[str, int],
    vectoriser,
    classifier_cls,
    classifier_cfg: Dict,
    logger: Callable[[str], None],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute out-of-sample probabilities for Youden calibration via
    leave-one-subject-out on the training set.

    For every unique training subject we:
      1. Train a temporary classifier on all other training subjects.
      2. Predict probabilities for the left-out subject's entities.

    This guarantees that every prediction is truly out-of-sample regardless
    of how few subjects are available (works with as few as 2 training
    subjects total), and that both class labels appear in the combined
    probability array.

    Returns
    -------
    y_loo : np.ndarray  (N,)  true labels
    p_loo : np.ndarray  (N,)  predicted prob_positive
    """
    entities = list(train_entities)
    subjects = sorted({entity_to_subject[e] for e in entities if entity_to_subject.get(e) in labels})

    if len(subjects) < 2:
        return np.array([], dtype=int), np.array([], dtype=float)

    y_loo: List[int] = []
    p_loo: List[float] = []

    # For iterative deep-learning classifiers (e.g. PatchTST, TimeMachine) the
    # LOO fold training can be very slow with the full epoch budget.  Cap
    # training at a lighter setting so calibration remains feasible.
    # Detect by checking (1) user-supplied params, or (2) the class DEFAULT_CONFIG.
    _base_params: Dict = dict(classifier_cfg.get("params") or {})
    _default_cfg: Dict = getattr(classifier_cls, "DEFAULT_CONFIG", {}) or {}
    _effective_epochs   = int(_base_params.get("epochs",   _default_cfg.get("epochs",   0)))
    _effective_patience = int(_base_params.get("patience", _default_cfg.get("patience", 0)))
    if _effective_epochs > 0:
        _loo_max_epochs = min(_effective_epochs, 25)
        _loo_patience   = min(_effective_patience, 8) if _effective_patience > 0 else 5
        _loo_params: Dict = {**_default_cfg, **_base_params, "epochs": _loo_max_epochs, "patience": _loo_patience}
    else:
        _loo_params = _base_params

    logger(
        f"[Classification] Youden LOO calibration: {len(subjects)} folds"
        + (
            f" (epochs capped at {_loo_params.get('epochs')}, patience={_loo_params.get('patience')})"
            if _effective_epochs > 0
            else ""
        )
    )

    for _fold_idx, held_out in enumerate(subjects, 1):
        fit_ents = [e for e in entities if entity_to_subject.get(e) != held_out]
        val_ents = [e for e in entities if entity_to_subject.get(e) == held_out]

        if not fit_ents or not val_ents:
            logger(f"[Classification] LOO fold {_fold_idx}/{len(subjects)}: skip {held_out} (empty split)")
            continue

        # Ensure at least 2 distinct labels in fit set so classifier can learn
        fit_labels_set = {labels[entity_to_subject[e]] for e in fit_ents}
        if len(fit_labels_set) < 2:
            logger(f"[Classification] LOO fold {_fold_idx}/{len(subjects)}: skip {held_out} (single-class fit set)")
            continue

        logger(f"[Classification] LOO fold {_fold_idx}/{len(subjects)}: held-out={held_out}, fit_n={len(fit_ents)}, val_n={len(val_ents)}")
        X_fit = vectoriser.transform(train_features[e] for e in fit_ents)
        y_fit = np.asarray([labels[entity_to_subject[e]] for e in fit_ents], dtype=np.int64)
        X_val = vectoriser.transform(train_features[e] for e in val_ents)
        y_val_true = [labels[entity_to_subject[e]] for e in val_ents]

        try:
            clf = classifier_cls(_loo_params if _loo_params else None)
            clf.fit(X_fit, y_fit)
            prob_mat = clf.predict_proba(X_val)
            classes_ = getattr(clf, "classes_", None)
            if classes_ is None and hasattr(clf, "_model"):
                classes_ = getattr(getattr(clf, "_model"), "classes_", None)
            if classes_ is not None and 1 in classes_:
                pos_idx = int(np.where(classes_ == 1)[0][0])
            else:
                pos_idx = 1 if prob_mat.shape[1] > 1 else 0
            y_loo.extend(y_val_true)
            p_loo.extend(prob_mat[:, pos_idx].tolist())
        except Exception as _e:
            logger(f"[Classification] LOO calib: skip subject {held_out} ({_e})")
            continue

    return np.asarray(y_loo, dtype=int), np.asarray(p_loo, dtype=float)


def run_subject_classification(
    config: Dict[str, any],  # noqa: ANN001
    dataset_root: str,
    train_dataset,
    test_predictions: Dict[str, Dict[str, List[FramePrediction]]],
    results_dir: str,
    logger: Callable[[str], None],
    *,
    split_method: str = "video_level",
    cached_classifier_path: Optional[str] = None,
    cached_feature_extractor_state_path: Optional[str] = None,
    cached_classification_summary_path: Optional[str] = None,
    cached_classification_artefacts_path: Optional[str] = None,
    cached_feature_extractor_config: Optional[Dict[str, Any]] = None,
    cached_seg_path: Optional[str] = None,  # deprecated ??kept for API compatibility; no longer used
) -> Optional[Dict[str, float]]:
    import traceback as _traceback_mod
    try:
        return _run_subject_classification_impl(
            config, dataset_root, train_dataset, test_predictions, results_dir, logger,
            split_method=split_method,
            cached_classifier_path=cached_classifier_path,
            cached_feature_extractor_state_path=cached_feature_extractor_state_path,
            cached_classification_summary_path=cached_classification_summary_path,
            cached_classification_artefacts_path=cached_classification_artefacts_path,
            cached_feature_extractor_config=cached_feature_extractor_config,
        )
    except Exception as _exc:
        logger(f"[Classification] TRACEBACK:\n{_traceback_mod.format_exc()}")
        raise


def _run_subject_classification_impl(
    config: Dict[str, any],  # noqa: ANN001
    dataset_root: str,
    train_dataset,
    test_predictions: Dict[str, Dict[str, List[FramePrediction]]],
    results_dir: str,
    logger: Callable[[str], None],
    *,
    split_method: str = "video_level",
    cached_classifier_path: Optional[str] = None,
    cached_feature_extractor_state_path: Optional[str] = None,
    cached_classification_summary_path: Optional[str] = None,
    cached_classification_artefacts_path: Optional[str] = None,
    cached_feature_extractor_config: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, float]]:
    if not config.get("enabled", False):
        logger("[Classification] Stage disabled via config.")
        return None

    cached_summary_payload = _read_json_dict(cached_classification_summary_path)
    cached_artefacts_payload = _read_json_dict(cached_classification_artefacts_path)
    if cached_feature_extractor_config is None and isinstance(cached_artefacts_payload, dict):
        cached_cfg_obj = cached_artefacts_payload.get("feature_extractor_config")
        if isinstance(cached_cfg_obj, dict):
            cached_feature_extractor_config = cached_cfg_obj

    fast_cache_candidate = bool(
        cached_classifier_path
        and os.path.exists(cached_classifier_path)
        and cached_feature_extractor_state_path
        and os.path.exists(cached_feature_extractor_state_path)
        and isinstance(cached_feature_extractor_config, dict)
    )
    if fast_cache_candidate and _feature_importance_defer_enabled(config.get("feature_importance")):
        cached_fi_ready = False
        if isinstance(cached_artefacts_payload, dict) and cached_classification_artefacts_path:
            cached_fi_name = cached_artefacts_payload.get("feature_importance_file")
            if isinstance(cached_fi_name, str) and cached_fi_name:
                cached_fi_path = os.path.join(os.path.dirname(cached_classification_artefacts_path), cached_fi_name)
                cached_fi_ready = _feature_importance_payload_has_helpful(cached_fi_path)
        if not cached_fi_ready:
            logger(
                "[Classification] Full cache hit has no feature importance artefact with helpful_delta; "
                "using classifier cache only so a deferred feature-importance job can be prepared."
            )
            fast_cache_candidate = False

    feature_cfg = (
        cached_feature_extractor_config
        if fast_cache_candidate and isinstance(cached_feature_extractor_config, dict)
        else config.get("feature_extractor", {"name": "basic", "params": {}})
    )
    feature_cfg = _inject_runtime_preprocessing_into_feature_cfg(config, feature_cfg)
    feature_cfg = _inject_texture_roi_pad_ratio_default(feature_cfg)
    feature_name = _canonical_feature_extractor_name(feature_cfg.get("name", "basic"))
    feature_cfg = dict(feature_cfg)
    feature_cfg["name"] = feature_name
    feature_cls = FEATURE_EXTRACTOR_REGISTRY.get(feature_name)
    if feature_cls is None:
        raise KeyError(f"Unknown feature extractor: {feature_name}")
    feature_extractor = feature_cls(feature_cfg.get("params"))

    classifier_cfg = config.get("classifier", {"name": "limix", "params": {}})
    classifier_name = classifier_cfg.get("name", "limix")
    classifier_cls = CLASSIFIER_REGISTRY.get(classifier_name)
    if classifier_cls is None:
        raise KeyError(f"Unknown classifier: {classifier_name}")

    fusion_cfg = config.get("fusion_module") if isinstance(config.get("fusion_module"), dict) else None
    fusion_name = str((fusion_cfg or {}).get("name", "")).strip().lower()
    fusion_learnable = is_learnable_fusion_module(fusion_name) if fusion_name else False
    differentiable_classifiers = {
        "mlp",
        "mlp_head",
        "mlp_linear_head",
        "linear_head",
        "patchtst",
        "timemachine",
        "transformer",
        "fusion_mlp",
        "fusion_gating_mlp",
        "v3pro_fusion",
    }

    clf_params = dict(classifier_cfg.get("params") or {})
    if fusion_cfg is not None:
        if fusion_learnable:
            classifier_name_lc = str(classifier_name).strip().lower()
            if classifier_name_lc not in differentiable_classifiers:
                raise RuntimeError(
                    "Learnable fusion module requires a differentiable classifier. "
                    f"Got fusion_module={fusion_name}, classifier={classifier_name}."
                )
            clf_params["fusion_module"] = fusion_cfg
            logger(
                "[Classification] Learnable fusion_module is enabled and passed to downstream differentiable classifier."
            )
        else:
            # Non-learnable fusion (e.g., concat) runs as an independent transform stage in engine.
            pass

    classifier = classifier_cls(clf_params if clf_params else None)

    def _detect_backend_used() -> Optional[str]:
        name_lc = str(classifier_name).strip().lower()
        if "tabpfn" in name_lc:
            try:
                if bool(getattr(classifier, "_fallback", False)):
                    fb_name = str(getattr(classifier, "_fallback_name", "")).strip() or "unknown"
                    return f"fallback_{fb_name}"
            except Exception:
                pass
            return "tabpfn_2_5"
        return None

    def _validate_tabpfn_backend(train_info_obj: Optional[Dict[str, Any]], *, loaded_from_cache: bool) -> Optional[str]:
        name_lc = str(classifier_name).strip().lower()
        if "tabpfn" not in name_lc:
            return None

        backend = None
        if isinstance(train_info_obj, dict):
            raw_backend = train_info_obj.get("backend")
            if isinstance(raw_backend, str) and raw_backend.strip():
                backend = raw_backend.strip()
        if backend is None:
            backend = _detect_backend_used()

        require_native_backend = bool((classifier_cfg.get("params") or {}).get("require_native_backend", True))
        if backend is not None and backend.lower().startswith("fallback_"):
            msg = (
                f"[Classification] TabPFN is running with fallback backend ({backend}) "
                f"({'cache load' if loaded_from_cache else 'training time'})."
            )
            if require_native_backend:
                raise RuntimeError(
                    msg
                    + " Please install/configure TabPFN correctly (including gated model access), "
                      "or set classifier.params.require_native_backend=false to allow fallback explicitly."
                )
            logger(msg + " Proceeding because require_native_backend=false.")
        return backend

    legacy_level = config.get("target_level", None)
    if legacy_level is not None:
        logger("[Classification] 'target_level' is deprecated; using dataset split method instead.")
    _explicit_level = str(config.get("level") or "").strip().lower()
    if _explicit_level in {"video", "subject"}:
        level = _explicit_level
        logger(f"[Classification] Target level overridden by config: {level}")
    else:
        level = "subject" if str(split_method).lower() == "subject_level" else "video"
    logger(f"[Classification] Target level: {level}")

    seg_cfg = config.get("segmentation", {}) or {}
    seg_enabled = bool(seg_cfg.get("enabled", True))
    if "segmentation" in getattr(feature_extractor, "name", "").lower() and not seg_enabled:
        raise RuntimeError(
            "Segmentation-aware feature extractor selected but classification.segmentation.enabled is False."
        )

    label_path = config.get("label_file") or os.path.join(dataset_root, "ann.txt")
    labels = _load_subject_labels(label_path)
    logger(f"[Classification] Loaded {len(labels)} subject labels from {label_path}")

    # Collect training annotations and segmentation sequences
    train_video_paths: List[str] = []
    for idx in range(len(train_dataset)):
        item = train_dataset[idx]
        video_path = item.get("video_path")
        if video_path:
            train_video_paths.append(video_path)

    if feature_name in _DATASET_DEPTH_SCALE_FEATURES:
        depth_scale_video_paths = _collect_video_paths_for_depth_scale_precompute(
            train_video_paths,
            test_predictions,
        )
        depth_scale_lookup = precompute_depth_scale_lookup_for_videos(
            depth_scale_video_paths,
            logger=logger,
        )
        feature_params = dict(feature_cfg.get("params") or {})
        feature_params["depth_scale_lookup"] = depth_scale_lookup
        feature_params["depth_scale_lookup_strict"] = True
        feature_cfg = dict(feature_cfg)
        feature_cfg["params"] = feature_params
        feature_extractor = feature_cls(feature_params)
        logger(
            f"[Classification] {feature_name} dataset scale-lookup enabled "
            f"(entries={len(depth_scale_lookup)}, strict=True)"
        )

    if fast_cache_candidate and not _feature_cfg_has_required_cached_ckpts(feature_name, feature_cfg):
        logger(
            "[Classification] Fast cache metadata found, but cached feature extractor "
            "checkpoint(s) are missing; falling back to the standard cache path."
        )
        fast_cache_candidate = False

    if fast_cache_candidate:
        try:
            import shutil
            import traceback as _traceback_fast

            logger(
                "[Classification] Full cache hit: loading classifier + feature extractor state; "
                "skipping train feature extraction, LOO calibration, and classifier fit."
            )
            model_dir = os.path.join(results_dir, "classification")
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, "classifier.pkl")

            _loaded_fe_state_path = _try_load_feature_extractor_state(
                feature_extractor,
                {"feature_extractor_state_path": cached_feature_extractor_state_path},
                logger,
            )
            classifier.load(cached_classifier_path)
            if os.path.abspath(cached_classifier_path) != os.path.abspath(model_path):
                shutil.copy2(cached_classifier_path, model_path)

            source_model = config.get("source_model")
            if source_model is None and test_predictions:
                source_model = next(iter(test_predictions.keys()))
                logger(f"[Classification] source_model not specified, defaulting to {source_model}")
            if not source_model or source_model not in test_predictions:
                raise RuntimeError("Classification source_model not found in tracking predictions")

            if seg_enabled:
                total_test_frames = sum(len(preds) for preds in test_predictions[source_model].values())
                missing_masks = sum(
                    1
                    for _video, preds in test_predictions[source_model].items()
                    for pred in preds
                    if pred.segmentation is None
                )
                if missing_masks:
                    ratio = (float(missing_masks) / float(max(total_test_frames, 1))) * 100.0
                    logger(
                        f"[Classification] Warning: {missing_masks}/{total_test_frames} test frame(s) ({ratio:.1f}%) are missing "
                        "segmentation masks from the main pipeline. CTS/TS static features may be partial for those frames."
                    )

            test_features, test_owner, test_sources = _prepare_entity_features(
                feature_extractor,
                test_predictions[source_model],
                level,
                logger,
                dataset_root=dataset_root,
                fit_batch=False,
                feature_cache_identity=_feature_extraction_cache_identity(
                    feature_cfg,
                    _loaded_fe_state_path,
                ),
            )
            test_entities = _filter_entities(test_features, test_owner, labels, logger)
            if not test_entities:
                raise RuntimeError("No test entities with labels available for classification evaluation.")

            vectoriser = _build_vectoriser(feature_extractor, level)
            X_test = vectoriser.transform(test_features[e] for e in test_entities)
            y_test = np.asarray([labels[test_owner[e]] for e in test_entities], dtype=np.int64)
            cached_feature_engineering_state = (
                cached_artefacts_payload.get("feature_engineering_state")
                if isinstance(cached_artefacts_payload, dict)
                else None
            )
            cached_tsc_feature_engineering_state = (
                cached_artefacts_payload.get("tsc_feature_engineering_state")
                if isinstance(cached_artefacts_payload, dict)
                else None
            )
            if isinstance(cached_feature_engineering_state, dict):
                X_test = _apply_texture_age_residual_features(
                    X_test,
                    test_entities,
                    test_owner,
                    test_sources,
                    cached_feature_engineering_state,
                )
                vectoriser.keys = list(vectoriser.keys) + list(
                    cached_feature_engineering_state.get("appended_names") or []
                )
            elif bool(_texture_age_residual_cfg(config).get("enabled", False)):
                raise RuntimeError(
                    "Cached classifier is missing feature_engineering_state for texture_age_residual."
                )
            if isinstance(cached_tsc_feature_engineering_state, dict):
                X_test = _apply_tsc_texture_age_residual_features(
                    X_test,
                    test_entities,
                    test_owner,
                    test_sources,
                    cached_tsc_feature_engineering_state,
                )
            elif bool(_tsc_texture_age_residual_cfg(config).get("enabled", False)) and (
                _infer_tsc_texture_layout(config, X_test.shape[1])[2] is not None
            ):
                raise RuntimeError(
                    "Cached classifier is missing tsc_feature_engineering_state for tsc_texture_age_residual."
                )

            engine_fusion = None
            if fusion_cfg is not None and not fusion_learnable:
                engine_fusion = create_fusion_module(fusion_cfg)
                if engine_fusion is not None:
                    X_test = engine_fusion.transform(X_test)

            logger(
                f"[Classification] X_test shape={X_test.shape}, n_entities={len(test_entities)}, "
                f"n_feat_keys={len(list(vectoriser.keys))} (full cache)"
            )
            logger(f"[Classification] Evaluating cached classifier on {len(test_entities)} entities")

            y_pred_default = classifier.predict(X_test)
            try:
                prob_positive = _positive_class_probabilities(classifier, X_test).tolist()
            except Exception:
                prob_positive = [0.0 for _ in y_pred_default]

            def _cached_value(key: str, default: Any = None) -> Any:
                if isinstance(cached_summary_payload, dict) and key in cached_summary_payload:
                    return cached_summary_payload.get(key)
                if isinstance(cached_artefacts_payload, dict) and key in cached_artefacts_payload:
                    return cached_artefacts_payload.get(key)
                return default

            threshold_cfg = config.get("threshold", {}) or {}
            threshold_method = str(
                _cached_value("threshold_method", threshold_cfg.get("method", "youden"))
            ).lower()
            try:
                decision_threshold = float(
                    _cached_value(
                        "threshold_used",
                        threshold_cfg.get("value", 0.5) if threshold_method == "fixed" else 0.5,
                    )
                )
            except Exception:
                decision_threshold = 0.5
            if not np.isfinite(float(decision_threshold)):
                decision_threshold = 0.5

            rev_opt_enabled = bool(_cached_value("rev_opt_enabled", bool(config.get("rev_opt", False))))
            rev_opt_applied = bool(_cached_value("rev_opt_applied", False))
            rev_opt_scope = str(_cached_value("rev_opt_scope", "loo_validation_auc"))
            fr_enabled = bool(_cached_value("fr_enabled", bool(config.get("fr", False))))
            fr_applied = bool(_cached_value("fr_applied", False))
            youden_j_val = _cached_value("youden_j", None)
            n_loo_predictions = int(_cached_value("threshold_n_loo_predictions", 0) or 0)
            rev_opt_auc = _cached_value("rev_opt_validation_auc", None)

            if fr_applied and prob_positive:
                prob_positive = (1.0 - np.asarray(prob_positive, dtype=float)).tolist()
            elif rev_opt_applied and prob_positive:
                prob_positive = (1.0 - np.asarray(prob_positive, dtype=float)).tolist()

            if prob_positive and any(p > 0.0 for p in prob_positive):
                y_pred = np.where(
                    np.asarray(prob_positive) >= decision_threshold, 1, 0
                ).astype(np.int64)
                logger(
                    f"[Classification] Cached threshold applied: {decision_threshold:.4f} "
                    f"(method={threshold_method})"
                )
            else:
                y_pred = y_pred_default
                decision_threshold = 0.5
                logger("[Classification] Falling back to default predict() (no valid probabilities).")

            metrics = summarise_classification(y_test, y_pred, prob_positive)
            metrics["threshold_used"] = round(decision_threshold, 6)
            metrics["threshold_method"] = threshold_method
            metrics["rev_opt_enabled"] = bool(rev_opt_enabled)
            metrics["rev_opt_applied"] = bool(rev_opt_applied)
            metrics["rev_opt_scope"] = rev_opt_scope
            metrics["fr_enabled"] = bool(fr_enabled)
            metrics["fr_applied"] = bool(fr_applied)
            metrics["loaded_from_full_cache"] = True
            if rev_opt_auc is not None:
                try:
                    metrics["rev_opt_validation_auc"] = round(float(rev_opt_auc), 6)
                except Exception:
                    pass
            if youden_j_val is not None:
                try:
                    metrics["youden_j"] = round(float(youden_j_val), 6)
                except Exception:
                    pass
            if n_loo_predictions:
                metrics["threshold_n_loo_predictions"] = n_loo_predictions

            logger(
                "[Classification] Metrics: "
                + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float)))
            )

            with open(os.path.join(model_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)

            fi_file_basename: Optional[str] = None
            if isinstance(cached_artefacts_payload, dict):
                cached_fi_name = cached_artefacts_payload.get("feature_importance_file")
                if isinstance(cached_fi_name, str) and cached_classification_artefacts_path:
                    cached_fi_path = os.path.join(os.path.dirname(cached_classification_artefacts_path), cached_fi_name)
                    if os.path.exists(cached_fi_path):
                        fi_file_basename = "feature_importance.json"
                        shutil.copy2(cached_fi_path, os.path.join(model_dir, fi_file_basename))

            fe_state_path = _save_feature_extractor_state(feature_extractor, model_dir, logger)

            rev_opt_validation_auc_out = None
            if rev_opt_auc is not None:
                try:
                    rev_opt_validation_auc_out = round(float(rev_opt_auc), 6)
                except Exception:
                    rev_opt_validation_auc_out = None
            youden_j_out = None
            if youden_j_val is not None:
                try:
                    youden_j_out = round(float(youden_j_val), 6)
                except Exception:
                    youden_j_out = None

            artefacts = {
                "target_level": level,
                "train_entities": list((cached_artefacts_payload or {}).get("train_entities", [])),
                "train_entity_sources": (cached_artefacts_payload or {}).get("train_entity_sources", {}),
                "train_entity_subject_map": (cached_artefacts_payload or {}).get("train_entity_subject_map", {}),
                "test_entities": list(test_entities),
                "test_entity_sources": test_sources,
                "test_entity_subject_map": test_owner,
                "feature_keys": list(vectoriser.keys),
                "feature_engineering_state": cached_feature_engineering_state,
                "tsc_feature_engineering_state": cached_tsc_feature_engineering_state,
                "train_info": (cached_artefacts_payload or {}).get("train_info"),
                "threshold_method": threshold_method,
                "threshold_used": round(decision_threshold, 6),
                "youden_j": youden_j_out,
                "threshold_n_loo_predictions": n_loo_predictions,
                "rev_opt_enabled": bool(rev_opt_enabled),
                "rev_opt_applied": bool(rev_opt_applied),
                "rev_opt_scope": rev_opt_scope,
                "fr_enabled": bool(fr_enabled),
                "fr_applied": bool(fr_applied),
                "rev_opt_validation_auc": rev_opt_validation_auc_out,
                "feature_importance_file": fi_file_basename,
                "feature_extractor_state_file": os.path.basename(fe_state_path) if fe_state_path else None,
                "feature_extractor_state_source": _loaded_fe_state_path,
                "feature_extractor_config": _cacheable_feature_extractor_config(feature_cfg),
                "loaded_from_full_cache": True,
                "cached_classifier_path": cached_classifier_path,
            }
            with open(os.path.join(model_dir, "artefacts.json"), "w", encoding="utf-8") as f:
                json.dump(_json_safe_payload(artefacts), f, ensure_ascii=False, indent=2)

            rows = []
            for idx, entity in enumerate(test_entities):
                subject_id = test_owner.get(entity)
                source_paths = test_sources.get(entity, [])
                display_entity_id = entity.rsplit("/", 1)[-1] if "/" in entity else entity
                rows.append(
                    {
                        "entity_id": display_entity_id,
                        "subject_id": subject_id,
                        "source_videos": source_paths,
                        "label_true": int(y_test[idx]),
                        "label_pred": int(y_pred[idx]),
                        "prob_positive": float(prob_positive[idx]) if prob_positive else 0.0,
                    }
                )
            with open(os.path.join(model_dir, "predictions.json"), "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)

            return metrics
        except Exception as _fast_err:
            logger(
                "[Classification] Full cache path failed; falling back to standard path: "
                f"{_fast_err}\n{_traceback_fast.format_exc()}"
            )

    train_annotations = _load_annotations_for_videos(train_video_paths)

    # The classification stage does NOT train its own segmentation model.
    # Segmentation masks on test_predictions are produced by the main pipeline's
    # segmentation stage (e.g. MedNeXt) and should be used as-is.
    if not seg_enabled:
        logger("[Classification] Segmentation stage disabled via config; using existing trajectories only.")
    else:
        logger("[Classification] Segmentation masks from the main pipeline will be used for feature extraction (no internal seg model).")

    train_videos: Dict[str, List[FramePrediction]] = {}
    for video_path, annotation in train_annotations.items():
        samples = attach_ground_truth_segmentation_full_trajectory(
            annotation,
            dataset_root,
            video_path=video_path,
        )
        if samples:
            train_videos[video_path] = samples
    logger(
        f"[Classification] Prepared GT full-trajectory training samples for {len(train_videos)} train videos"
    )

    # ?? GT trajectory smoothing ??????????????????????????????????????????
    # Ground-truth bboxes are clean (no tracking noise), so we skip the
    # Hampel outlier-removal stage.  However, bidirectional Savitzky-Golay
    # smoothing is still mandatory to guarantee C2-continuous centroid
    # trajectories, which in turn yields physically plausible velocity and
    # acceleration features that are consistent with those produced for
    # detector-output test trajectories.
    try:
        from .trajectory_filter import filter_detections as _filter_detections_gt
        _gt_traj_cfg = dict((config.get("trajectory_filter", {}) or {}).get("traj_params", {}) or {})
        # GT mode uses lightweight S-G parameters to remove only annotation jitter ??
        # lower polyorder and smaller window preserve the biomechanical envelope more
        # faithfully than the standard inference-path parameters (sg_window=11, polyorder=2).
        # These defaults can be overridden via config["trajectory_filter"]["gt_traj_params"].
        _gt_traj_override = dict(
            (config.get("trajectory_filter", {}) or {}).get("gt_traj_params", {}) or {}
        )
        _GT_SG_WINDOW_DEFAULT = 7   # lighter than inference (11)
        _GT_SG_POLYORDER_DEFAULT = 1  # lighter than inference (2)
        _gt_traj_cfg.setdefault("sg_window", _GT_SG_WINDOW_DEFAULT)
        _gt_traj_cfg.setdefault("sg_polyorder", _GT_SG_POLYORDER_DEFAULT)
        # Allow explicit gt_traj_params in config to override even the above defaults
        _gt_traj_cfg.update(_gt_traj_override)
        _gt_bbox_strategy = str(
            (config.get("trajectory_filter", {}) or {}).get("bbox_strategy", "none")
        )
        _gt_bbox_params = dict(
            (config.get("trajectory_filter", {}) or {}).get("bbox_params", {}) or {}
        )
        _gt_filtered_videos: Dict[str, List[FramePrediction]] = {}
        _gt_smoothed_count = 0
        for _gt_vp, _gt_preds in train_videos.items():
            if len(_gt_preds) < 2:
                _gt_filtered_videos[_gt_vp] = _gt_preds
                continue
            _gt_fi = np.array([p.frame_index for p in _gt_preds], dtype=np.int64)
            _gt_bb = np.array([list(p.bbox) for p in _gt_preds], dtype=np.float64)
            _gt_cx = _gt_bb[:, 0] + _gt_bb[:, 2] / 2.0
            _gt_cy = _gt_bb[:, 1] + _gt_bb[:, 3] / 2.0
            _gt_w = _gt_bb[:, 2].copy()
            _gt_h = _gt_bb[:, 3].copy()
            _gt_sc = np.array(
                # GT predictions: default to 1.0 (ground-truth is fully reliable)
                [float(p.score if p.score is not None else 1.0) for p in _gt_preds],
                dtype=np.float64,
            )
            _gt_result = _filter_detections_gt(
                _gt_fi, _gt_cx, _gt_cy, _gt_w, _gt_h, _gt_sc,
                bbox_strategy=_gt_bbox_strategy,
                bbox_params=_gt_bbox_params,
                traj_params=_gt_traj_cfg,
                skip_hampel=True,  # GT mode: bypass Hampel, force S-G only
            )
            # Rebuild FramePrediction list with smoothed bboxes.
            # Use a dict lookup keyed by frame_index so we handle duplicates/reordering.
            _gt_fi_result = _gt_result["frame_indices"]
            _gt_fi_map = {int(fi): idx for idx, fi in enumerate(_gt_fi_result)}
            _gt_new_preds: list = []
            for _gi, _gp in enumerate(_gt_preds):
                _gk = _gt_fi_map.get(int(_gp.frame_index))
                if _gk is None:
                    # Frame was removed during filtering (e.g. dedup); keep original.
                    _gt_new_preds.append(_gp)
                    continue
                _ncx = float(_gt_result["cx"][_gk])
                _ncy = float(_gt_result["cy"][_gk])
                _nw = float(_gt_result["widths"][_gk])
                _nh = float(_gt_result["heights"][_gk])
                _nx = _ncx - _nw / 2.0
                _ny = _ncy - _nh / 2.0
                _gt_new_preds.append(FramePrediction(
                    frame_index=_gp.frame_index,
                    bbox=(_nx, _ny, _nw, _nh),
                    score=_gp.score,
                    segmentation=getattr(_gp, "segmentation", None),
                ))
            _gt_filtered_videos[_gt_vp] = _gt_new_preds
            _gt_smoothed_count += 1
        train_videos = _gt_filtered_videos
        logger(
            f"[Classification] GT trajectory smoothing applied (skip_hampel=True, S-G only) "
            f"to {_gt_smoothed_count} train videos"
        )
    except Exception as _gt_err:
        logger(f"[Classification] WARNING: GT trajectory smoothing failed ({_gt_err}); using raw GT bboxes")

    # Auto bootstrap for texture pretrain mode:
    # if the selected feature extractor uses texture backbone in pretrain mode
    # and no checkpoint is provided, run Stage-1 automatically (with cache).
    try:
        feature_cfg = _ensure_motion_pretrain_ckpt(
            classification_cfg=config,
            feature_cfg=feature_cfg,
            dataset_root=dataset_root,
            train_videos=train_videos,
            labels=labels,
            results_dir=results_dir,
            logger=logger,
        )
        feature_cfg = _ensure_texture_pretrain_ckpt(
            classification_cfg=config,
            feature_cfg=feature_cfg,
            dataset_root=dataset_root,
            train_videos=train_videos,
            labels=labels,
            results_dir=results_dir,
            logger=logger,
        )
        feature_cfg = _inject_runtime_preprocessing_into_feature_cfg(config, feature_cfg)
        feature_cfg = _inject_texture_roi_pad_ratio_default(feature_cfg)
        feature_extractor = feature_cls(feature_cfg.get("params"))
    except Exception as _auto_pretrain_err:
        raise RuntimeError(
            "Failed to auto-prepare pretrain checkpoint for feature extractor "
            f"'{feature_name}': {_auto_pretrain_err}"
        ) from _auto_pretrain_err

    _loaded_fe_state_path = _try_load_feature_extractor_state(feature_extractor, config, logger)
    feature_cache_identity = _feature_extraction_cache_identity(feature_cfg, _loaded_fe_state_path)

    train_features, train_owner, train_sources = _prepare_entity_features(
        feature_extractor,
        train_videos,
        level,
        logger,
        dataset_root=dataset_root,
        feature_cache_identity=feature_cache_identity,
    )
    train_entities = _filter_entities(train_features, train_owner, labels, logger)

    runtime_ctx = dict((config or {}).get("runtime_context") or {})
    heldout_subject_raw = runtime_ctx.get("loso_subject")
    heldout_subject = _normalise_subject_token(str(heldout_subject_raw)) if heldout_subject_raw is not None else None

    loso_test_subjects_raw = runtime_ctx.get("loso_test_subjects")
    loso_test_subjects: set[str] = set()
    if isinstance(loso_test_subjects_raw, (list, tuple, set)):
        for token in loso_test_subjects_raw:
            norm = _normalise_subject_token(str(token)) if token is not None else None
            if norm:
                loso_test_subjects.add(norm)
    elif loso_test_subjects_raw is not None:
        norm = _normalise_subject_token(str(loso_test_subjects_raw))
        if norm:
            loso_test_subjects.add(norm)
    if heldout_subject:
        loso_test_subjects.add(heldout_subject)

    if loso_test_subjects:
        train_entities, removed_n, overlap = _exclude_loso_subjects(
            train_entities,
            train_owner,
            sorted(loso_test_subjects),
        )
        if removed_n > 0:
            logger(
                f"[Classification] LOSO guard removed {removed_n} training entit(ies) "
                f"for held-out subject(s)={sorted(loso_test_subjects)}."
            )
        if overlap:
            raise RuntimeError(
                "LOSO leakage detected: train entities still include test subject(s): "
                + ", ".join(str(v) for v in overlap)
            )

    if not train_entities:
        raise RuntimeError(
            "No training entities with labels available for classification stage."
        )

    vectoriser = _build_vectoriser(feature_extractor, level)
    raw_feature_names = list(vectoriser.keys)
    X_train = vectoriser.transform(train_features[e] for e in train_entities)
    y_train = np.asarray([labels[train_owner[e]] for e in train_entities], dtype=np.int64)
    feature_engineering_state: Optional[Dict[str, Any]] = None
    tsc_feature_engineering_state: Optional[Dict[str, Any]] = None
    X_train, engineered_feature_names, feature_engineering_state = _fit_texture_age_residual_features(
        X_train,
        y_train,
        train_entities,
        train_owner,
        train_sources,
        list(vectoriser.keys),
        config,
        logger,
    )
    vectoriser.keys = engineered_feature_names
    X_train, tsc_feature_engineering_state = _fit_tsc_texture_age_residual_features(
        X_train,
        y_train,
        train_entities,
        train_owner,
        train_sources,
        config,
        logger,
    )

    engine_fusion = None
    if fusion_cfg is not None and not fusion_learnable:
        engine_fusion = create_fusion_module(fusion_cfg)
        if engine_fusion is not None:
            X_train = engine_fusion.fit_transform(X_train, y_train)

    logger(f"[Classification] X_train shape={X_train.shape}, n_entities={len(train_entities)}, n_feat_keys={len(list(vectoriser.keys))}")

    # ?? Threshold calibration via Youden's Index ?????????????????????????????
    threshold_cfg = config.get("threshold", {}) or {}
    threshold_method = str(threshold_cfg.get("method", "youden")).lower()
    rev_opt_enabled = bool(config.get("rev_opt", False))
    fr_enabled = bool(config.get("fr", False))
    rev_opt_loso_pooled_mode = bool(
        rev_opt_enabled and (not fr_enabled) and str(split_method).lower() == "loso"
    )
    if rev_opt_enabled:
        logger(
            "[Classification] rev_opt is deprecated and should not be used in new configs; "
            "it remains active for backward compatibility."
        )
    if fr_enabled:
        logger("[Classification] fr (forced reverse) is enabled.")
    if fr_enabled and rev_opt_enabled:
        logger("[Classification] fr overrides rev_opt auto-decision; rev_opt check will be skipped.")
    if rev_opt_loso_pooled_mode:
        logger(
            "[Classification] rev_opt decision deferred: LOSO mode now uses pooled test ROC AUC "
            "across folds (post-run) instead of per-fold LOO validation AUC."
        )

    decision_threshold: float = float(threshold_cfg.get("value", 0.5)) if threshold_method == "fixed" else 0.5
    youden_j_val: Optional[float] = None
    threshold_calib_metrics: Optional[Dict[str, float]] = None
    n_loo_predictions: int = 0  # number of out-of-sample predictions used for Youden calibration
    rev_opt_auc: Optional[float] = None
    rev_opt_applied = False
    fr_applied = False
    y_loo = np.array([], dtype=int)
    p_loo = np.array([], dtype=float)

    if threshold_method in {"youden", "min_specificity", "specificity"} or rev_opt_enabled or fr_enabled:
        # Use leave-one-subject-out on the training set to get out-of-sample
        # probabilities for every training entity.  This works robustly even
        # when only 2?? subjects per class are available (common in LOSO).
        try:
            from tracking.classification.classifiers_ext import set_progress_logger  # noqa: PLC0415
            set_progress_logger(None)
        except ImportError:
            pass
        y_loo, p_loo = _loo_calib_probabilities(
            train_entities, train_features, train_owner, labels,
            vectoriser, classifier_cls, classifier_cfg, logger,
        )
        try:
            from tracking.classification.classifiers_ext import set_progress_logger  # noqa: PLC0415
            set_progress_logger(logger)
        except ImportError:
            pass

        n_unique_labels = len(set(y_loo.tolist())) if len(y_loo) else 0
        if rev_opt_enabled and not fr_enabled and not rev_opt_loso_pooled_mode and n_unique_labels >= 2:
            rev_opt_auc = _binary_auc_score(y_loo, p_loo)
            if rev_opt_auc is not None and np.isfinite(float(rev_opt_auc)) and float(rev_opt_auc) < 0.5:
                p_loo = 1.0 - np.asarray(p_loo, dtype=float)
                rev_opt_applied = True
                logger(
                    f"[Classification] rev_opt (deprecated): validation AUROC={rev_opt_auc:.4f} < 0.5; "
                    "probabilities will be reversed."
                )
            elif rev_opt_auc is not None:
                logger(f"[Classification] rev_opt (deprecated): validation AUROC={rev_opt_auc:.4f}; no reversal.")
            else:
                logger("[Classification] rev_opt (deprecated) but validation AUROC is not computable; no reversal.")
        elif rev_opt_enabled and not fr_enabled and not rev_opt_loso_pooled_mode:
            logger(
                f"[Classification] rev_opt (deprecated) but LOO validation is degenerate "
                f"(n_loo={len(y_loo)}, unique_labels={n_unique_labels}); no reversal."
            )

        if fr_enabled and len(p_loo):
            p_loo = 1.0 - np.asarray(p_loo, dtype=float)
            fr_applied = True
            logger("[Classification] fr applied on LOO probabilities for threshold calibration.")
        elif fr_enabled:
            logger("[Classification] fr enabled but LOO probabilities are empty; skip LOO reversal.")

    if threshold_method == "youden":
        n_unique_labels = len(set(y_loo.tolist())) if len(y_loo) else 0
        if n_unique_labels >= 2:
            decision_threshold, youden_j_val = _find_youden_threshold(y_loo, p_loo)
            n_loo_predictions = int(len(y_loo))
            logger(
                f"[Classification] Youden (LOO) threshold = {decision_threshold:.4f} "
                f"(J = {youden_j_val:.4f}, n_loo_predictions = {len(y_loo)})"
            )
        else:
            logger(
                f"[Classification] Youden LOO calibration degenerate "
                f"(n_loo={len(y_loo)}, unique_labels={n_unique_labels}); using 0.5"
            )

    if threshold_method in {"min_specificity", "specificity"}:
        n_unique_labels = len(set(y_loo.tolist())) if len(y_loo) else 0
        target_specificity = float(
            threshold_cfg.get("target_specificity", threshold_cfg.get("min_specificity", 0.80))
        )
        if n_unique_labels >= 2:
            decision_threshold, threshold_calib_metrics = _find_min_specificity_threshold(
                y_loo,
                p_loo,
                target_specificity=target_specificity,
            )
            n_loo_predictions = int(len(y_loo))
            logger(
                f"[Classification] Min-specificity (LOO) threshold = {decision_threshold:.4f} "
                f"(target_specificity={target_specificity:.3f}, "
                f"calib_sensitivity={threshold_calib_metrics.get('sensitivity', 0.0):.4f}, "
                f"calib_specificity={threshold_calib_metrics.get('specificity', 0.0):.4f}, "
                f"n_loo_predictions={len(y_loo)})"
            )
        else:
            logger(
                f"[Classification] Min-specificity LOO calibration degenerate "
                f"(n_loo={len(y_loo)}, unique_labels={n_unique_labels}); using 0.5"
            )

    if threshold_method == "fixed":
        logger(f"[Classification] Using fixed threshold: {decision_threshold:.4f}")
    # ?????????????????????????????????????????????????????????????????????????

    model_dir = os.path.join(results_dir, "classification")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "classifier.pkl")
    train_info: Optional[Dict] = None

    if cached_classifier_path and os.path.exists(cached_classifier_path):
        logger(f"[Classification] Cache hit ??loading classifier from: {cached_classifier_path}")
        try:
            classifier.load(cached_classifier_path)
            if X_train.shape[0] > 0:
                try:
                    if hasattr(classifier, "predict_proba"):
                        classifier.predict_proba(X_train[:1])
                    else:
                        classifier.predict(X_train[:1])
                except Exception as _compat_err:
                    logger(f"[Classification] Cache incompatible with current feature dimension ({_compat_err}).")
                    logger("[Classification] Discarding stale cache and falling back to training...")
                    raise

            cached_backend = _validate_tabpfn_backend(None, loaded_from_cache=True)
            if cached_backend is not None:
                train_info = {
                    "backend": cached_backend,
                    "loaded_from_cache": True,
                }
            # Copy to current experiment's dir so artifacts are self-contained
            if os.path.abspath(cached_classifier_path) != os.path.abspath(model_path):
                import shutil
                shutil.copy2(cached_classifier_path, model_path)
        except Exception as _load_err:
            logger(f"[Classification] Cache load failed ({_load_err}); falling back to training.")
            logger(f"[Classification] Training classifier on {len(train_entities)} entities")
            try:
                from tracking.classification.classifiers_ext import set_progress_logger
                set_progress_logger(logger)
            except ImportError:
                pass
            train_info = classifier.fit(X_train, y_train)
            _validate_tabpfn_backend(train_info, loaded_from_cache=False)
            try:
                from tracking.classification.classifiers_ext import set_progress_logger
                set_progress_logger(None)
            except ImportError:
                pass
            try:
                classifier.save(model_path)
            except Exception:
                logger("[Classification] Warning: classifier save skipped (not implemented)")
    else:
        logger(f"[Classification] Training classifier on {len(train_entities)} entities")
        try:
            from tracking.classification.classifiers_ext import set_progress_logger
            set_progress_logger(logger)
        except ImportError:
            pass
        train_info = classifier.fit(X_train, y_train)
        _validate_tabpfn_backend(train_info, loaded_from_cache=False)
        try:
            from tracking.classification.classifiers_ext import set_progress_logger
            set_progress_logger(None)  # revert to print
        except ImportError:
            pass
        try:
            classifier.save(model_path)
        except Exception:
            logger("[Classification] Warning: classifier save skipped (not implemented)")

    # Determine model predictions for test subjects
    source_model = config.get("source_model")
    if source_model is None and test_predictions:
        source_model = next(iter(test_predictions.keys()))
        logger(f"[Classification] source_model not specified, defaulting to {source_model}")
    if not source_model or source_model not in test_predictions:
        raise RuntimeError("Classification source_model not found in tracking predictions")

    if seg_enabled:
        total_test_frames = sum(len(preds) for preds in test_predictions[source_model].values())
        missing_masks = sum(
            1 for _video, preds in test_predictions[source_model].items() for pred in preds if pred.segmentation is None
        )
        if missing_masks:
            ratio = (float(missing_masks) / float(max(total_test_frames, 1))) * 100.0
            logger(
                f"[Classification] Warning: {missing_masks}/{total_test_frames} test frame(s) ({ratio:.1f}%) are missing "
                "segmentation masks from the main pipeline. CTS/TS static features may be partial for those frames."
            )

    test_features, test_owner, test_sources = _prepare_entity_features(
        feature_extractor,
        test_predictions[source_model],
        level,
        logger,
        dataset_root=dataset_root,
        fit_batch=False,
        feature_cache_identity=feature_cache_identity,
    )
    test_entities = _filter_entities(test_features, test_owner, labels, logger)
    if not test_entities:
        raise RuntimeError(
            "No test entities with labels available for classification evaluation."
        )

    raw_test_vectoriser = FeatureVectoriser(raw_feature_names)
    X_test = raw_test_vectoriser.transform(test_features[e] for e in test_entities)
    y_test = np.asarray([labels[test_owner[e]] for e in test_entities], dtype=np.int64)
    X_test = _apply_texture_age_residual_features(
        X_test,
        test_entities,
        test_owner,
        test_sources,
        feature_engineering_state,
    )
    X_test = _apply_tsc_texture_age_residual_features(
        X_test,
        test_entities,
        test_owner,
        test_sources,
        tsc_feature_engineering_state,
    )

    if engine_fusion is not None:
        X_test = engine_fusion.transform(X_test)

    logger(f"[Classification] X_train shape: {X_train.shape}, X_test shape: {X_test.shape}, n_feat_keys: {len(list(vectoriser.keys))}")

    logger(f"[Classification] Evaluating classifier on {len(test_entities)} entities")
    y_pred_default = classifier.predict(X_test)
    prob_positive: List[float] = []
    try:
        prob_positive = _positive_class_probabilities(classifier, X_test).tolist()
    except Exception:
        prob_positive = [0.0 for _ in y_pred_default]
    if fr_enabled and prob_positive:
        prob_positive = (1.0 - np.asarray(prob_positive, dtype=float)).tolist()
        fr_applied = True
    elif rev_opt_applied and prob_positive:
        prob_positive = (1.0 - np.asarray(prob_positive, dtype=float)).tolist()

    # Apply the calibrated threshold (Youden or fixed) to prob_positive
    if prob_positive and any(p > 0.0 for p in prob_positive):
        y_pred = np.where(
            np.asarray(prob_positive) >= decision_threshold, 1, 0
        ).astype(np.int64)
        logger(
            f"[Classification] Threshold applied: {decision_threshold:.4f} "
            f"(method={threshold_method})"
        )
    else:
        # No valid probabilities ??fall back to default predict()
        y_pred = y_pred_default
        decision_threshold = 0.5
        logger("[Classification] Falling back to default predict() (no valid probabilities).")

    metrics = summarise_classification(y_test, y_pred, prob_positive)
    metrics["threshold_used"] = round(decision_threshold, 6)
    metrics["threshold_method"] = threshold_method
    if threshold_calib_metrics is not None:
        metrics["threshold_calib_sensitivity"] = round(float(threshold_calib_metrics.get("sensitivity", 0.0)), 6)
        metrics["threshold_calib_specificity"] = round(float(threshold_calib_metrics.get("specificity", 0.0)), 6)
        metrics["threshold_calib_accuracy"] = round(float(threshold_calib_metrics.get("accuracy", 0.0)), 6)
    metrics["rev_opt_enabled"] = bool(rev_opt_enabled)
    metrics["rev_opt_applied"] = bool(rev_opt_applied)
    metrics["rev_opt_scope"] = "loso_pooled_test_auc" if rev_opt_loso_pooled_mode else "loo_validation_auc"
    metrics["fr_enabled"] = bool(fr_enabled)
    metrics["fr_applied"] = bool(fr_applied)
    if rev_opt_auc is not None:
        metrics["rev_opt_validation_auc"] = round(float(rev_opt_auc), 6)
    if youden_j_val is not None:
        metrics["youden_j"] = round(youden_j_val, 6)
    if n_loo_predictions:
        metrics["threshold_n_loo_predictions"] = n_loo_predictions
    logger(
        "[Classification] Metrics: "
        + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float)))
    )

    with open(os.path.join(model_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    fi_feature_names = _resolve_feature_names(list(vectoriser.keys), X_test.shape[1])
    fi_cfg = config.get("feature_importance")
    fi_file_basename: Optional[str] = None
    fi_job_basename: Optional[str] = None
    fi_deferred = _feature_importance_defer_enabled(fi_cfg)
    if fi_deferred and not os.path.exists(model_path):
        logger(
            "[Classification] Deferred feature importance requested, but classifier checkpoint is unavailable; "
            "computing feature importance inline instead."
        )
        fi_deferred = False
    if fi_deferred:
        fi_job_basename = "feature_importance_job.pkl"
        fi_output_path = os.path.join(model_dir, "feature_importance.json")
        _save_feature_importance_job(
            path=os.path.join(model_dir, fi_job_basename),
            classifier_name=classifier_name,
            classifier_params=clf_params,
            classifier_path=model_path,
            train_info=train_info,
            X_eval=X_test,
            y_eval=y_test,
            X_background=X_train,
            feature_names=fi_feature_names,
            config=fi_cfg,
            output_path=fi_output_path,
        )
        logger(
            "[Classification] Deferred feature importance job saved; "
            f"post-run workers will compute: {fi_output_path}"
        )
    else:
        feature_importance_payload = _collect_feature_importance_payload(
            classifier=classifier,
            train_info=train_info,
            X_eval=X_test,
            y_eval=y_test,
            X_background=X_train,
            feature_names=fi_feature_names,
            config=fi_cfg,
            logger=logger,
        )
        if feature_importance_payload is not None:
            fi_file_basename = "feature_importance.json"
            fi_path = os.path.join(model_dir, fi_file_basename)
            with open(fi_path, "w", encoding="utf-8") as f:
                json.dump(feature_importance_payload, f, ensure_ascii=False, indent=2)
            logger(f"[Classification] Saved feature importance: {fi_path}")

    fe_state_path = _save_feature_extractor_state(feature_extractor, model_dir, logger)

    artefacts = {
        "target_level": level,
        "train_entities": list(train_entities),
        "train_entity_sources": train_sources,
        "train_entity_subject_map": train_owner,
        "test_entities": list(test_entities),
        "test_entity_sources": test_sources,
        "test_entity_subject_map": test_owner,
        "feature_keys": list(vectoriser.keys),
        "feature_engineering_state": feature_engineering_state,
        "tsc_feature_engineering_state": tsc_feature_engineering_state,
        "train_info": train_info,
        "threshold_method": threshold_method,
        "threshold_used": round(decision_threshold, 6),
        "youden_j": round(youden_j_val, 6) if youden_j_val is not None else None,
        "threshold_n_loo_predictions": n_loo_predictions,
        "threshold_calib_metrics": threshold_calib_metrics,
        "rev_opt_enabled": bool(rev_opt_enabled),
        "rev_opt_applied": bool(rev_opt_applied),
        "rev_opt_scope": "loso_pooled_test_auc" if rev_opt_loso_pooled_mode else "loo_validation_auc",
        "fr_enabled": bool(fr_enabled),
        "fr_applied": bool(fr_applied),
        "rev_opt_validation_auc": round(float(rev_opt_auc), 6) if rev_opt_auc is not None else None,
        "feature_importance_file": fi_file_basename,
        "feature_importance_deferred": bool(fi_deferred),
        "feature_importance_job_file": fi_job_basename,
        "feature_extractor_state_file": os.path.basename(fe_state_path) if fe_state_path else None,
        "feature_extractor_state_source": _loaded_fe_state_path,
        "feature_extractor_config": _cacheable_feature_extractor_config(feature_cfg),
        "loaded_from_full_cache": False,
    }
    with open(os.path.join(model_dir, "artefacts.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe_payload(artefacts), f, ensure_ascii=False, indent=2)

    rows = []
    for idx, entity in enumerate(test_entities):
        subject_id = test_owner.get(entity)
        source_paths = test_sources.get(entity, [])
        # Strip the subject/ prefix added for uniqueness in video-level mode so
        # that entity_id in the output is just the video stem (e.g. "Grasp"),
        # which the web viewer's canonical-modality mapping expects.
        display_entity_id = entity.rsplit("/", 1)[-1] if "/" in entity else entity
        rows.append(
            {
                "entity_id": display_entity_id,
                "subject_id": subject_id,
                "source_videos": source_paths,
                "label_true": int(y_test[idx]),
                "label_pred": int(y_pred[idx]),
                "prob_positive": float(prob_positive[idx]) if prob_positive else 0.0,
            }
        )
    with open(os.path.join(model_dir, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    return metrics


