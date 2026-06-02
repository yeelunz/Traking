from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import register_feature_extractor
from ..interfaces import TrajectoryFeatureExtractor
from .v3pro import (
    _apply_preprocs_frame_like_segmentation,
    _build_runtime_preprocs_from_cfg,
    _resolve_texture_roi_bbox,
)
from .v3lite import N_TS_STEPS_LITE, _extract_ts_channels_lite
from ..texture_backbone import TextureBackboneWrapper

logger = logging.getLogger(__name__)

N_TS_CHANNELS_V3PRO = 12
N_TEX_CHANNELS_V3PRO = 3


def _pca_fit_transform(
    X: np.ndarray, target_dim: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = X.shape
    if d <= target_dim:
        pad_w = target_dim - d
        reduced = np.hstack([X, np.zeros((n, pad_w))]) if pad_w > 0 else X.copy()
        return reduced, np.zeros(d), np.eye(target_dim, d)

    mean = X.mean(axis=0)
    Xc = X - mean
    actual = min(target_dim, n, d)
    try:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        comps = Vt[:actual]
        reduced = Xc @ comps.T
    except np.linalg.LinAlgError:
        comps = np.eye(target_dim, d)
        reduced = Xc[:, :target_dim]

    if reduced.shape[1] < target_dim:
        pad = np.zeros((n, target_dim - reduced.shape[1]))
        reduced = np.hstack([reduced, pad])
    return reduced, mean, comps


def _pca_transform(
    X: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
    target_dim: int,
) -> np.ndarray:
    n = X.shape[0]
    Xc = X - mean
    try:
        reduced = Xc @ components.T
    except (ValueError, np.linalg.LinAlgError):
        reduced = Xc[:, :target_dim]
    if reduced.shape[1] < target_dim:
        pad = np.zeros((n, target_dim - reduced.shape[1]))
        reduced = np.hstack([reduced, pad])
    return reduced


def _crop_roi_rgb(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
    image_size: int,
    pad_ratio: float,
    roi_preprocs: Optional[Sequence[Any]] = None,
) -> Optional[np.ndarray]:
    if frame_bgr is None or frame_bgr.size == 0 or len(bbox) != 4:
        return None

    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if w <= 1.0 or h <= 1.0:
        return None

    pad_ratio = max(0.0, float(pad_ratio))
    pad_w = w * pad_ratio
    pad_h = h * pad_ratio

    x1 = int(max(0, min(w_img - 1, round(x - pad_w))))
    y1 = int(max(0, min(h_img - 1, round(y - pad_h))))
    x2 = int(max(x1 + 1, min(w_img, round(x + w + pad_w))))
    y2 = int(max(y1 + 1, min(h_img, round(y + h + pad_h))))
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    if roi_preprocs:
        roi = _apply_preprocs_frame_like_segmentation(roi, roi_preprocs)

    resized = cv2.resize(roi, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


@register_feature_extractor("tsc_v3_pro")
class TimeSeriesV3ProFeatureExtractor(TrajectoryFeatureExtractor):
    """TSC v3-pro extractor.

    Keeps v3-lite motion/static channels (0-8) and replaces texture channels
    with ConvNeXt pretrained features (two-stage pretrain) projected to 3 channels.
    """

    name = "TimeSeriesV3ProFeatures"
    DEFAULT_CONFIG: Dict[str, Any] = {
        "frame_w": 640.0,
        "frame_h": 480.0,
        "interp_method": "pchip",
        "n_steps": N_TS_STEPS_LITE,
        "texture_mode": "pretrain",  # pretrain | freeze | learnable(fallback)
        "texture_backbone": "convnext_tiny",
        "texture_dim": 32,
        "texture_pretrain_ckpt": None,
        "texture_image_size": 96,
        "roi_pad_ratio": 0.2,
        "texture_batch_size": 64,
        "texture_device": "auto",
        "texture_inference_cache_enabled": True,
        "texture_inference_cache_dir": "ckpt/texture_inference_cache",
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        cfg = {**self.DEFAULT_CONFIG, **(params or {})}
        self._frame_w = float(cfg.get("frame_w", 640.0))
        self._frame_h = float(cfg.get("frame_h", 480.0))
        self._interp_method = str(cfg.get("interp_method", "pchip"))
        self._n_steps = int(cfg.get("n_steps", N_TS_STEPS_LITE))

        self._texture_mode = str(cfg.get("texture_mode", "pretrain")).lower()
        if self._texture_mode not in {"freeze", "learnable", "pretrain"}:
            logger.warning("Unknown texture_mode=%s, fallback to freeze", self._texture_mode)
            self._texture_mode = "freeze"

        self._texture_backbone = str(cfg.get("texture_backbone", "convnext_tiny"))
        self._texture_dim = int(cfg.get("texture_dim", 32))
        if self._texture_mode != "freeze" and self._texture_dim != N_TEX_CHANNELS_V3PRO:
            logger.warning(
                "tsc_v3_pro %s mode uses projected texture channels=%d; overriding texture_dim from %d to %d.",
                self._texture_mode,
                N_TEX_CHANNELS_V3PRO,
                self._texture_dim,
                N_TEX_CHANNELS_V3PRO,
            )
            self._texture_dim = N_TEX_CHANNELS_V3PRO
        self._texture_pretrain_ckpt = cfg.get("texture_pretrain_ckpt")
        self._texture_image_size = int(cfg.get("texture_image_size", 96))
        self._roi_pad_ratio = float(cfg.get("roi_pad_ratio", 0.2))
        self._texture_batch_size = int(cfg.get("texture_batch_size", 64))
        self._texture_device = str(cfg.get("texture_device", "auto"))
        self._texture_inference_cache_enabled = bool(cfg.get("texture_inference_cache_enabled", True))
        self._texture_inference_cache_dir = Path(str(cfg.get("texture_inference_cache_dir", "ckpt/texture_inference_cache")))
        _runtime_pp = dict(cfg.get("_runtime_texture_preprocessing") or {})
        self._runtime_global_preprocs, self._runtime_roi_preprocs = _build_runtime_preprocs_from_cfg(_runtime_pp)

        self._n_channels = N_TS_CHANNELS_V3PRO
        self._flat_len = self._n_channels * self._n_steps
        self._video_keys = [f"tsv3p_{i:04d}" for i in range(self._flat_len)]
        self._subject_keys = self._video_keys

        self._pca_mean: Optional[np.ndarray] = None
        self._pca_components: Optional[np.ndarray] = None
        self._channel_mean: Optional[np.ndarray] = None
        self._channel_std: Optional[np.ndarray] = None
        self._texture_wrapper = None

    def _texture_ts_cache_path(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
        n_steps: int,
    ) -> Optional[Path]:
        if not self._texture_inference_cache_enabled or not video_path:
            return None
        try:
            video_abs = os.path.abspath(str(video_path))
            vstat = os.stat(video_abs)
            ckpt = str(self._texture_pretrain_ckpt or "")
            ckpt_abs = os.path.abspath(ckpt) if ckpt else ""
            cstat = os.stat(ckpt_abs) if ckpt_abs and os.path.exists(ckpt_abs) else None
            sample_payload: List[Dict[str, Any]] = []
            for idx, sample in enumerate(samples or []):
                seg = getattr(sample, "segmentation", None)
                roi_bbox = getattr(seg, "roi_bbox", None) if seg is not None else None
                sample_payload.append(
                    {
                        "frame_index": int(getattr(sample, "frame_index", idx)),
                        "bbox": [
                            round(float(v), 4)
                            for v in (getattr(sample, "bbox", None) or (0, 0, 0, 0))
                        ],
                        "roi_bbox": (
                            [round(float(v), 4) for v in roi_bbox]
                            if roi_bbox is not None and len(roi_bbox) == 4
                            else None
                        ),
                    }
                )
            payload = {
                "schema": "tsc_texture_ts_v1",
                "video": video_abs,
                "video_size": int(vstat.st_size),
                "video_mtime_ns": int(vstat.st_mtime_ns),
                "ckpt": ckpt_abs,
                "ckpt_size": int(cstat.st_size) if cstat is not None else None,
                "ckpt_mtime_ns": int(cstat.st_mtime_ns) if cstat is not None else None,
                "mode": str(self._texture_mode),
                "backbone": str(self._texture_backbone),
                "texture_dim": int(self._texture_dim),
                "texture_embedding_dim": int(getattr(self, "_texture_embedding_dim", self._texture_dim)),
                "image_size": int(self._texture_image_size),
                "roi_pad_ratio": float(self._roi_pad_ratio),
                "n_steps": int(n_steps),
                "runtime_preprocs": {
                    "global": [getattr(p, "name", p.__class__.__name__) for p in self._runtime_global_preprocs],
                    "roi": [getattr(p, "name", p.__class__.__name__) for p in self._runtime_roi_preprocs],
                },
                "samples": sample_payload,
            }
            packed = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
            key = hashlib.sha256(packed.encode("utf-8")).hexdigest()
            return self._texture_inference_cache_dir / f"tsc_{key}.npz"
        except Exception:  # noqa: BLE001
            return None

    def feature_order(self, level: str = "video") -> Sequence[str]:
        return self._video_keys

    def _ensure_texture_wrapper(self):
        if self._texture_wrapper is not None:
            return self._texture_wrapper
        self._texture_wrapper = TextureBackboneWrapper(
            mode=self._texture_mode,
            backbone_name=self._texture_backbone,
            texture_dim=int(getattr(self, "_texture_embedding_dim", self._texture_dim)),
            image_size=self._texture_image_size,
            pretrain_ckpt=self._texture_pretrain_ckpt,
            pretrained_imagenet=True,
        )
        if self._texture_device == "auto":
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev = self._texture_device
        self._texture_wrapper.to(dev)
        self._texture_wrapper.eval()
        return self._texture_wrapper

    def _extract_texture_ts(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
        n_steps: int,
    ) -> np.ndarray:
        out = np.zeros((n_steps, self._texture_dim), dtype=np.float32)
        if not samples or not video_path:
            return out

        cache_path = self._texture_ts_cache_path(samples, video_path, n_steps)
        if cache_path is not None and cache_path.exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                arr = np.asarray(cached["texture_ts"], dtype=np.float32)
                if arr.shape == out.shape:
                    return arr.copy()
            except Exception:  # noqa: BLE001
                pass

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return out

        known = np.array([int(s.frame_index) for s in samples], dtype=np.int64)
        order = np.argsort(known)
        known = known[order]
        samples_sorted = [samples[i] for i in order]

        T = int(known[-1]) + 1 if len(known) > 0 else 1
        target_frames = np.round(np.linspace(0, max(0, T - 1), n_steps)).astype(int)

        rois: List[np.ndarray] = []
        valid_indices: List[int] = []
        try:
            for i, target in enumerate(target_frames):
                pos = int(np.searchsorted(known, target))
                pos = min(pos, len(known) - 1)
                if pos > 0:
                    left_dist = abs(int(known[pos - 1]) - int(target))
                    right_dist = abs(int(known[pos]) - int(target))
                    ref = samples_sorted[pos - 1] if left_dist <= right_dist else samples_sorted[pos]
                else:
                    ref = samples_sorted[0]

                cap.set(cv2.CAP_PROP_POS_FRAMES, int(target))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                frame_for_crop = frame
                if self._runtime_global_preprocs:
                    frame_for_crop = _apply_preprocs_frame_like_segmentation(
                        frame_for_crop,
                        self._runtime_global_preprocs,
                    )

                crop_bbox, crop_pad_ratio = _resolve_texture_roi_bbox(ref, self._roi_pad_ratio)
                roi = _crop_roi_rgb(
                    frame_for_crop,
                    crop_bbox,
                    image_size=self._texture_image_size,
                    pad_ratio=crop_pad_ratio,
                    roi_preprocs=self._runtime_roi_preprocs,
                )
                if roi is None:
                    continue
                rois.append(roi)
                valid_indices.append(i)
        finally:
            cap.release()

        if not rois:
            return out

        wrapper = self._ensure_texture_wrapper()
        import torch

        device = next(wrapper.parameters()).device
        texture_embedding_dim = int(getattr(self, "_texture_embedding_dim", self._texture_dim))
        bs = max(1, self._texture_batch_size)
        for start in range(0, len(rois), bs):
            end = min(start + bs, len(rois))
            batch = np.stack(rois[start:end], axis=0)
            xb = torch.tensor(batch, dtype=torch.float32, device=device)
            with torch.no_grad():
                if self._texture_mode == "freeze":
                    x_norm = (xb - wrapper.img_mean) / (wrapper.img_std + 1e-8)
                    emb = wrapper._forward_backbone(x_norm).detach().cpu().numpy().astype(np.float32)
                else:
                    emb = wrapper(xb).detach().cpu().numpy().astype(np.float32)
                prob = None
                prob_fn = getattr(wrapper, "positive_probabilities", None)
                if callable(prob_fn):
                    prob_t = prob_fn(xb)
                    if prob_t is not None:
                        prob = prob_t.detach().cpu().numpy().astype(np.float32)
            for j, row in enumerate(range(start, end)):
                n_emb = min(texture_embedding_dim, emb.shape[1], out.shape[1])
                out[valid_indices[row], :n_emb] = emb[j, :n_emb]
                if prob is not None and out.shape[1] > texture_embedding_dim:
                    out[valid_indices[row], texture_embedding_dim] = float(prob[j])
        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path,
                    texture_ts=out.astype(np.float32, copy=False),
                    n_steps=np.asarray([int(n_steps)], dtype=np.int32),
                    texture_dim=np.asarray([int(self._texture_dim)], dtype=np.int32),
                    batch_size=np.asarray([int(self._texture_batch_size)], dtype=np.int32),
                )
            except Exception:  # noqa: BLE001
                pass
        return out

    def extract_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str] = None,
    ) -> Dict[str, float]:
        # base 12-ch from v3lite without texture input (texture channels become zero)
        ts_base = _extract_ts_channels_lite(
            samples,
            video_path=None,
            frame_w=self._frame_w,
            frame_h=self._frame_h,
            interp_method=self._interp_method,
            n_steps=self._n_steps,
        )

        # texture embedding timeline to be reduced in finalize_batch
        tex_raw = self._extract_texture_ts(samples, video_path, self._n_steps)

        flat = ts_base.flatten(order="C")
        feat: Dict[str, float] = OrderedDict()
        for i, v in enumerate(flat):
            feat[f"tsv3p_{i:04d}"] = float(v)
        feat["_ts_n_vars"] = float(self._n_channels)
        feat["_ts_n_timesteps"] = float(self._n_steps)
        if self._texture_mode == "freeze":
            feat["_raw_convnext_ts"] = tex_raw
        else:
            feat["_proj_convnext_ts"] = tex_raw
        return feat

    def aggregate_subject(
        self, video_features: Sequence[Dict[str, float]]
    ) -> Dict[str, float]:
        clean = [{k: v for k, v in vf.items() if not k.startswith("_")} for vf in video_features]
        if not clean:
            return OrderedDict((k, 0.0) for k in self._subject_keys)
        mat = np.array([[vf.get(k, 0.0) for k in self._video_keys] for vf in clean], dtype=np.float64)
        mean_vec = mat.mean(axis=0)
        return OrderedDict((k, float(v)) for k, v in zip(self._video_keys, mean_vec))

    def finalize_batch(
        self,
        features_list: Sequence[Dict[str, float]],
        *,
        fit: bool = True,
    ) -> Sequence[Dict[str, float]]:
        if not features_list:
            return []

        result = list(features_list)
        if self._texture_mode == "freeze":
            raw_mats: List[np.ndarray] = []
            indices: List[int] = []
            for i, feat in enumerate(features_list):
                rm = feat.get("_raw_convnext_ts")
                if rm is not None:
                    raw_mats.append(np.asarray(rm, dtype=np.float64))
                    indices.append(i)

            if raw_mats:
                all_frames = np.vstack(raw_mats)  # (sum_steps, raw_backbone_dim)
                target = N_TEX_CHANNELS_V3PRO

                if fit:
                    reduced_all, self._pca_mean, self._pca_components = _pca_fit_transform(all_frames, target)
                else:
                    if self._pca_mean is None or self._pca_components is None:
                        raise RuntimeError(
                            "PCA state is not available. finalize_batch(fit=True) must run on training set first."
                        )
                    reduced_all = _pca_transform(all_frames, self._pca_mean, self._pca_components, target)

                offset = 0
                for idx, row_idx in enumerate(indices):
                    n_frames = raw_mats[idx].shape[0]
                    reduced_video = reduced_all[offset : offset + n_frames]
                    offset += n_frames

                    feat = dict(result[row_idx])
                    vec = np.array([feat.get(k, 0.0) for k in self._video_keys], dtype=np.float32)
                    ts = vec.reshape(self._n_channels, self._n_steps)

                    n_fill = min(self._n_steps, reduced_video.shape[0])
                    ts[9, :n_fill] = reduced_video[:n_fill, 0].astype(np.float32)
                    ts[10, :n_fill] = reduced_video[:n_fill, 1].astype(np.float32)
                    ts[11, :n_fill] = reduced_video[:n_fill, 2].astype(np.float32)

                    flat = ts.flatten(order="C")
                    cleaned: Dict[str, float] = OrderedDict()
                    for j, k in enumerate(self._video_keys):
                        cleaned[k] = float(flat[j])
                    result[row_idx] = cleaned
        else:
            for i, feat in enumerate(features_list):
                proj = feat.get("_proj_convnext_ts")
                if proj is None:
                    continue
                proj_arr = np.asarray(proj, dtype=np.float32)
                if proj_arr.ndim != 2:
                    continue
                n_fill = min(self._n_steps, proj_arr.shape[0])
                vec = np.array([feat.get(k, 0.0) for k in self._video_keys], dtype=np.float32)
                ts = vec.reshape(self._n_channels, self._n_steps)
                ts[9, :n_fill] = proj_arr[:n_fill, 0].astype(np.float32)
                ts[10, :n_fill] = proj_arr[:n_fill, 1].astype(np.float32)
                ts[11, :n_fill] = proj_arr[:n_fill, 2].astype(np.float32)
                flat = ts.flatten(order="C")
                cleaned: Dict[str, float] = OrderedDict()
                for j, k in enumerate(self._video_keys):
                    cleaned[k] = float(flat[j])
                result[i] = cleaned

        mats = np.zeros((len(result), self._n_channels, self._n_steps), dtype=np.float64)
        for i, feat in enumerate(result):
            vec = np.array([feat.get(k, 0.0) for k in self._video_keys], dtype=np.float64)
            mats[i] = vec.reshape(self._n_channels, self._n_steps)

        if fit:
            self._channel_mean = mats.mean(axis=(0, 2))
            self._channel_std = mats.std(axis=(0, 2))
            self._channel_std = np.where(self._channel_std < 1e-9, 1.0, self._channel_std)
            # Bypass z-score for deep network texture features
            self._channel_mean[9:12] = 0.0
            self._channel_std[9:12] = 1.0
        else:
            if self._channel_mean is None or self._channel_std is None:
                raise RuntimeError(
                    "Global channel scaler is not fitted. finalize_batch(fit=True) must run on training first."
                )

        mean = self._channel_mean.reshape(1, self._n_channels, 1)
        std = self._channel_std.reshape(1, self._n_channels, 1)
        mats = (mats - mean) / std
        np.nan_to_num(mats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        out: List[Dict[str, float]] = []
        for i in range(len(result)):
            flat = mats[i].reshape(-1)
            cleaned: Dict[str, float] = OrderedDict()
            for j, k in enumerate(self._video_keys):
                cleaned[k] = float(flat[j])
            out.append(cleaned)
        return out

    def get_state(self) -> Dict[str, Any]:
        return {
            "texture_mode": self._texture_mode,
            "pca_mean": self._pca_mean,
            "pca_components": self._pca_components,
            "channel_mean": self._channel_mean,
            "channel_std": self._channel_std,
            "n_channels": self._n_channels,
            "n_steps": self._n_steps,
            "video_keys": list(self._video_keys),
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("tsc_v3_pro state must be a dict")
        self._pca_mean = state.get("pca_mean")
        self._pca_components = state.get("pca_components")
        self._channel_mean = state.get("channel_mean")
        self._channel_std = state.get("channel_std")
