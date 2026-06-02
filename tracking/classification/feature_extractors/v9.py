"""TabV9 feature extractor family."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import register_feature_extractor
from .v4 import _circularity_v4, _safe_std_v4
from .v5 import MotionStaticV5FeatureExtractor
from .v6 import (
    lookup_depth_scale_from_table,
    resolve_depth_scale_for_video,
    scale_predictions_to_cm,
)


TAB_V9_GEOMETRY_KEYS: List[str] = [
    "csa_mean",
    "csa_std",
    "circularity_mean",
    "circularity_std",
    "aspect_ratio_mean",
    "aspect_ratio_std",
]

TAB_V9_TEXTURE_KEYS: List[str] = [f"cnn_features_{i:02d}" for i in range(8)]

_TAB_V9_MOTION_PROJ_DIM: int = 4
TAB_V9_MOTION_KEYS: List[str] = [
    "moment_motion_mean_00",
    "moment_motion_mean_01",
    "moment_motion_mean_02",
    "moment_motion_mean_03",
    "moment_motion_std_00",
    "moment_motion_std_01",
    "moment_motion_std_02",
    "moment_motion_std_03",
]

TAB_V9_TOTAL_DIM: int = len(TAB_V9_GEOMETRY_KEYS) + len(TAB_V9_TEXTURE_KEYS) + len(TAB_V9_MOTION_KEYS)


def _compute_geometry_tab_v9(
    samples: Sequence[FramePrediction],
    confidence_percentile: float = 0.30,
) -> Dict[str, float]:
    """Compute confidence-filtered geometry stats for TabV9."""
    zeros = OrderedDict((k, 0.0) for k in TAB_V9_GEOMETRY_KEYS)
    if not samples:
        return zeros

    usable = [
        s
        for s in samples
        if s.segmentation and s.segmentation.stats and getattr(s.segmentation.stats, "area_px", 0.0) > 0
    ]
    if not usable:
        return zeros

    percentile = float(confidence_percentile)
    if not (0 < percentile <= 1.0):
        raise ValueError(f"confidence_percentile must be in (0, 1], got {percentile}")

    sample_with_conf = [
        (s, float(s.confidence) if s.confidence is not None else 1.0)
        for s in usable
    ]
    sample_with_conf.sort(key=lambda x: x[1], reverse=True)

    top_k = max(1, int(np.ceil(float(len(sample_with_conf)) * percentile)))
    high_conf_samples = [s for s, _ in sample_with_conf[:top_k]]

    feat: Dict[str, float] = OrderedDict()

    areas = np.array([s.segmentation.stats.area_px for s in high_conf_samples], dtype=np.float64)
    circs = np.array(
        [
            _circularity_v4(
                s.segmentation.stats.area_px,
                s.segmentation.stats.perimeter_px,
            )
            for s in high_conf_samples
        ],
        dtype=np.float64,
    )
    aspects = np.array(
        [
            float(s.bbox[2]) / (float(s.bbox[3]) + 1e-9)
            for s in high_conf_samples
        ],
        dtype=np.float64,
    )

    if areas.size:
        feat["csa_mean"] = float(areas.mean())
        feat["csa_std"] = _safe_std_v4(areas)
    else:
        feat["csa_mean"] = 0.0
        feat["csa_std"] = 0.0

    if circs.size:
        feat["circularity_mean"] = float(circs.mean())
        feat["circularity_std"] = _safe_std_v4(circs)
    else:
        feat["circularity_mean"] = 0.0
        feat["circularity_std"] = 0.0

    if aspects.size:
        feat["aspect_ratio_mean"] = float(aspects.mean())
        feat["aspect_ratio_std"] = _safe_std_v4(aspects)
    else:
        feat["aspect_ratio_mean"] = 0.0
        feat["aspect_ratio_std"] = 0.0

    for key in TAB_V9_GEOMETRY_KEYS:
        value = float(feat.get(key, 0.0))
        feat[key] = value if np.isfinite(value) else 0.0
    return feat


class _MotionStaticV9Base(MotionStaticV5FeatureExtractor):
    """TabV9 base class: 6D geometry + 8D texture + 8D motion = 22D."""

    INCLUDE_GEOMETRY: bool = True
    INCLUDE_TEXTURE: bool = True
    INCLUDE_MOTION: bool = True

    CONFIDENCE_PERCENTILE: float = 0.30

    DEFAULT_CONFIG: Dict[str, Any] = {
        **MotionStaticV5FeatureExtractor.DEFAULT_CONFIG,
        "moment_pca_dim": _TAB_V9_MOTION_PROJ_DIM,
        "confidence_percentile": 0.30,
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params=params)

        raw_cfg = dict(params or {})

        raw_lookup = raw_cfg.get("depth_scale_lookup")
        self._depth_scale_lookup: Dict[str, Any] = dict(raw_lookup) if isinstance(raw_lookup, dict) else {}
        self._depth_scale_lookup_strict = bool(
            raw_cfg.get("depth_scale_lookup_strict", bool(self._depth_scale_lookup))
        )

        self._confidence_percentile: float = float(raw_cfg.get("confidence_percentile", self.CONFIDENCE_PERCENTILE))

        self._moment_pca_dim = _TAB_V9_MOTION_PROJ_DIM
        self._motion_keys = list(TAB_V9_MOTION_KEYS) if self.INCLUDE_MOTION else []
        self._static_keys = list(TAB_V9_GEOMETRY_KEYS) if self.INCLUDE_GEOMETRY else []

        self._texture_dim = len(TAB_V9_TEXTURE_KEYS) if self.INCLUDE_TEXTURE else 0
        self._texture_keys = list(TAB_V9_TEXTURE_KEYS[: self._texture_dim])

        self._non_deep_dim = len(self._motion_keys) + len(self._static_keys)
        self._video_keys = self._motion_keys + self._static_keys + self._texture_keys
        self._subject_keys = list(self._video_keys)

        self._public_video_keys = self._static_keys + self._texture_keys + self._motion_keys
        self._public_subject_keys = list(self._public_video_keys)

    def _scaled_samples_for_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
    ) -> List[FramePrediction]:
        depth_scale = self._resolve_depth_scale(video_path)
        return scale_predictions_to_cm(samples, depth_scale)

    def _resolve_depth_scale(self, video_path: Optional[str]) -> Any:
        depth_scale = lookup_depth_scale_from_table(video_path, self._depth_scale_lookup)
        if depth_scale is None and not self._depth_scale_lookup_strict:
            depth_scale = resolve_depth_scale_for_video(video_path)
        return depth_scale

    def feature_order(self, level: str = "video") -> Sequence[str]:
        return self._public_subject_keys if str(level).lower() == "subject" else self._public_video_keys

    def _extract_moment_motion_vector_v9(
        self,
        samples: Sequence[FramePrediction],
        *,
        displacement_scale: float = 1.0,
    ) -> Dict[str, Any]:
        proj_dim = _TAB_V9_MOTION_PROJ_DIM
        zeros = np.zeros((len(TAB_V9_MOTION_KEYS),), dtype=np.float32)
        if not samples:
            return {"motion": zeros}

        try:
            import torch
        except ImportError:
            return {"motion": zeros}

        model = self._ensure_moment_pipeline()
        try:
            dev = next(model.parameters()).device
        except Exception:
            dev = torch.device("cpu")

        from .v5 import _trajectory_to_moment_input_v5

        motion_input = _trajectory_to_moment_input_v5(
            samples,
            target_steps=self._moment_input_steps,
            displacement_scale=displacement_scale,
        )
        x_enc = torch.tensor(motion_input[None, ...], dtype=torch.float32, device=dev)
        input_mask = torch.ones((1, self._moment_input_steps), dtype=torch.float32, device=dev)

        with torch.no_grad():
            output = model(x_enc=x_enc, input_mask=input_mask, reduction="none")

        emb = output.embeddings
        if hasattr(emb, "detach"):
            emb_np = emb.detach().cpu().numpy().astype(np.float64)
        else:
            emb_np = np.asarray(emb, dtype=np.float64)

        if emb_np.ndim == 4:
            emb_2d = emb_np[0].mean(axis=0)
        elif emb_np.ndim == 3:
            emb_2d = emb_np[0]
        elif emb_np.ndim == 2:
            emb_2d = emb_np
        else:
            emb_2d = emb_np.reshape(1, -1)

        if self._motion_mode != "freeze":
            wrapper = self._ensure_motion_wrapper(emb_2d.shape[1])
            try:
                dev = next(wrapper.parameters()).device
            except Exception:
                dev = torch.device("cpu")
            x_proj = torch.tensor(emb_2d, dtype=torch.float32, device=dev)
            with torch.no_grad():
                proj = wrapper(x_proj).detach().cpu().numpy().astype(np.float64)
            self._motion_projection_state_dict = {
                k: v.detach().cpu() for k, v in wrapper.proj.state_dict().items()
            }
            mean_vec = proj.mean(axis=0)
            std_vec = proj.std(axis=0)
            std_vec = np.where(np.abs(std_vec) < 1e-9, 0.0, std_vec)
            motion = np.concatenate([mean_vec, std_vec]).astype(np.float32)
            return {
                "motion": motion,
                "_raw_moment_ts_embedding": emb_2d,
            }

        return {
            "motion": zeros,
            "_raw_moment_ts_embedding": emb_2d,
        }

    def extract_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str] = None,
    ) -> Dict[str, float]:
        depth_scale = self._resolve_depth_scale(video_path)
        scaled_samples = scale_predictions_to_cm(samples, depth_scale)
        displacement_scale = float(depth_scale.cm_per_px) if depth_scale is not None else 1.0

        geometry = (
            _compute_geometry_tab_v9(scaled_samples, confidence_percentile=self._confidence_percentile)
            if self._static_keys
            else {}
        )

        motion_info = (
            self._extract_moment_motion_vector_v9(samples, displacement_scale=displacement_scale)
            if self._motion_keys
            else {"motion": np.zeros((0,), dtype=np.float32)}
        )
        tex_info = (
            self._extract_texture_vector(samples, video_path)
            if self._texture_keys
            else {"tex": np.zeros((0,), dtype=np.float32)}
        )

        motion_vec = np.asarray(motion_info.get("motion"), dtype=np.float32)
        tex_vec = np.asarray(tex_info.get("tex"), dtype=np.float32)

        out: Dict[str, float] = OrderedDict()
        for key in self._static_keys:
            out[key] = float(geometry.get(key, 0.0))
        for i, key in enumerate(self._texture_keys):
            out[key] = float(tex_vec[i]) if i < tex_vec.size else 0.0
        for i, key in enumerate(self._motion_keys):
            out[key] = float(motion_vec[i]) if i < motion_vec.size else 0.0

        raw_ts = motion_info.get("_raw_moment_ts_embedding")
        if raw_ts is not None:
            out["_raw_moment_ts_embedding"] = np.asarray(raw_ts, dtype=np.float64)

        raw_batch = tex_info.get("_raw_texture_backbone_batch")
        if raw_batch is not None:
            out["_raw_texture_backbone_batch"] = np.asarray(raw_batch, dtype=np.float64)
            out["_raw_texture_weights"] = np.asarray(
                tex_info.get("_raw_texture_weights", np.zeros((0,), dtype=np.float64)),
                dtype=np.float64,
            )

        return out

    def _extract_texture_vector(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
    ) -> Dict[str, Any]:
        zeros = np.zeros((self._texture_dim,), dtype=np.float32)

        if not samples or not video_path:
            return {"tex": zeros}

        confidences = np.array(
            [float(s.confidence) if s.confidence is not None else 1.0 for s in samples],
            dtype=np.float64,
        )

        top_k = max(1, int(np.ceil(float(len(samples)) * self._confidence_percentile)))
        sample_with_conf = [
            (i, float(samples[i].confidence) if samples[i].confidence is not None else 1.0)
            for i in range(len(samples))
        ]
        sample_with_conf.sort(key=lambda x: x[1], reverse=True)
        picked_indices = sorted([idx for idx, _ in sample_with_conf[:top_k]])
        picked_samples = [samples[i] for i in picked_indices]
        picked_confidences = np.array([confidences[i] for i in picked_indices], dtype=np.float64)

        roi_batch, _ = self._extract_roi_rgb_batch_for_custom_samples(picked_samples, video_path)
        if roi_batch.shape[0] == 0:
            return {"tex": zeros}

        if self._torch is None:
            return {"tex": zeros}

        wrapper = self._ensure_texture_wrapper()
        try:
            dev = next(wrapper.parameters()).device
        except Exception:
            dev = self._torch.device("cpu")

        xb = self._torch.tensor(roi_batch, dtype=self._torch.float32, device=dev)

        if self._texture_mode == "freeze":
            with self._torch.no_grad():
                x_norm = (xb - wrapper.img_mean) / (wrapper.img_std + 1e-8)
                raw = wrapper._forward_backbone(x_norm).detach().cpu().numpy().astype(np.float64)

            return {
                "tex": zeros,
                "_raw_texture_backbone_batch": raw,
                "_raw_texture_weights": picked_confidences,
            }

        with self._torch.no_grad():
            feat = wrapper(xb).detach().cpu().numpy().astype(np.float64)
        feat = feat.reshape(feat.shape[0], -1)

        pooled = self._aggregate_features_with_confidence(feat, picked_confidences)
        out = np.zeros((self._texture_dim,), dtype=np.float32)
        out[: min(self._texture_dim, pooled.shape[0])] = pooled[: min(self._texture_dim, pooled.shape[0])]
        return {
            "tex": out,
            "_raw_texture_backbone_batch": feat,
            "_raw_texture_weights": picked_confidences,
        }

    def _extract_roi_rgb_batch_for_custom_samples(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
    ) -> tuple:
        import cv2

        empty_x = np.zeros((0, 3, self._texture_image_size, self._texture_image_size), dtype=np.float32)
        empty_w = np.zeros((0,), dtype=np.float64)

        if not samples or not video_path:
            return empty_x, empty_w

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return empty_x, empty_w

        patches: List[np.ndarray] = []
        try:
            for s in samples:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(s.frame_index))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                frame_for_crop = frame
                if self._runtime_global_preprocs:
                    from .v3pro import _apply_preprocs_frame_like_segmentation

                    frame_for_crop = _apply_preprocs_frame_like_segmentation(
                        frame_for_crop, self._runtime_global_preprocs
                    )

                from .v3pro import _crop_roi_with_padding, _resolve_texture_roi_bbox

                crop_bbox, crop_pad_ratio = _resolve_texture_roi_bbox(s, self._roi_pad_ratio)
                roi = _crop_roi_with_padding(frame_for_crop, crop_bbox, crop_pad_ratio)
                if roi is None:
                    continue

                if self._runtime_roi_preprocs:
                    from .v3pro import _apply_preprocs_frame_like_segmentation

                    roi = _apply_preprocs_frame_like_segmentation(roi, self._runtime_roi_preprocs)

                resized = cv2.resize(
                    roi,
                    (self._texture_image_size, self._texture_image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32)
                patches.append(chw)
        finally:
            cap.release()

        if not patches:
            return empty_x, empty_w
        return np.stack(patches, axis=0), np.zeros((len(patches),), dtype=np.float64)

    @staticmethod
    def _aggregate_features_with_confidence(feat: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        if feat.ndim != 2 or feat.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)

        confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)
        if confidences.shape[0] == feat.shape[0]:
            denom = float(confidences.sum())
            if denom > 1e-9:
                w = confidences / denom
                return (feat * w[:, None]).sum(axis=0)
        return feat.mean(axis=0)

    @property
    def _torch(self):
        try:
            import torch

            return torch
        except Exception:
            return None

    def _ensure_texture_wrapper(self):
        return super()._ensure_texture_wrapper()

    def finalize_batch(
        self,
        features_list: Sequence[Dict[str, float]],
        *,
        fit: bool = True,
    ) -> Sequence[Dict[str, float]]:
        if not features_list:
            return []

        proj_dim = _TAB_V9_MOTION_PROJ_DIM

        if self._motion_mode == "freeze" and self._motion_keys:
            ts_rows: List[np.ndarray] = []
            for feat in features_list:
                raw_ts = feat.get("_raw_moment_ts_embedding")
                if raw_ts is not None:
                    arr = np.asarray(raw_ts, dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0:
                        ts_rows.append(arr)
            if ts_rows:
                X_all = np.vstack(ts_rows)
                if fit:
                    _, self._motion_pca_mean, self._motion_pca_components = self._pca_fit_transform(
                        X_all, proj_dim
                    )
                    self._moment_raw_dim = int(X_all.shape[1])
                elif self._motion_pca_mean is None or self._motion_pca_components is None:
                    raise RuntimeError(
                        "tab_v9 MOMENT PCA state not fitted. finalize_batch(fit=True) must run first."
                    )

        if self._texture_mode == "freeze" and self._texture_keys:
            fit_rows: List[np.ndarray] = []
            for feat in features_list:
                raw_batch = feat.get("_raw_texture_backbone_batch")
                if raw_batch is not None:
                    arr2d = np.asarray(raw_batch, dtype=np.float64)
                    if arr2d.ndim == 1:
                        arr2d = arr2d.reshape(1, -1)
                    elif arr2d.ndim > 2:
                        arr2d = arr2d.reshape(arr2d.shape[0], -1)
                    if arr2d.shape[0] > 0 and arr2d.shape[1] > 0:
                        fit_rows.append(arr2d)
            if fit_rows:
                X_tex = np.vstack(fit_rows)
                if fit:
                    _, self._tex_pca_mean, self._tex_pca_components = self._pca_fit_transform(
                        X_tex, self._texture_dim
                    )
                elif self._tex_pca_mean is None or self._tex_pca_components is None:
                    raise RuntimeError("tab_v9 freeze mode requires fitted texture PCA state.")

        result: List[Dict[str, float]] = []
        for feat in features_list:
            out = OrderedDict()

            if self._motion_keys:
                motion_vec = np.zeros((len(TAB_V9_MOTION_KEYS),), dtype=np.float64)
                if self._motion_mode == "freeze":
                    raw_ts = feat.get("_raw_moment_ts_embedding")
                    if raw_ts is not None and self._motion_pca_mean is not None:
                        arr = np.asarray(raw_ts, dtype=np.float64)
                        if arr.ndim == 2 and arr.shape[0] > 0:
                            reduced = self._pca_transform(
                                arr,
                                self._motion_pca_mean,
                                self._motion_pca_components,
                                proj_dim,
                            )
                            mean_v = reduced.mean(axis=0)
                            std_v = reduced.std(axis=0)
                            std_v = np.where(np.abs(std_v) < 1e-9, 0.0, std_v)
                            motion_vec = np.concatenate([mean_v, std_v])
                else:
                    motion_vec = np.array([feat.get(k, 0.0) for k in self._motion_keys], dtype=np.float64)
                for i, k in enumerate(self._motion_keys):
                    out[k] = float(motion_vec[i]) if i < motion_vec.shape[0] else 0.0

            for k in self._static_keys:
                out[k] = float(feat.get(k, 0.0))

            if self._texture_keys:
                if self._texture_mode != "freeze":
                    for k in self._texture_keys:
                        out[k] = float(feat.get(k, 0.0))
                else:
                    tex_vec = np.zeros((self._texture_dim,), dtype=np.float64)
                    raw_batch = feat.get("_raw_texture_backbone_batch")
                    weights = feat.get("_raw_texture_weights")
                    if raw_batch is not None and self._tex_pca_mean is not None:
                        arr2d = np.asarray(raw_batch, dtype=np.float64)
                        if arr2d.ndim == 1:
                            arr2d = arr2d.reshape(1, -1)
                        elif arr2d.ndim > 2:
                            arr2d = arr2d.reshape(arr2d.shape[0], -1)
                        if arr2d.shape[0] > 0 and arr2d.shape[1] > 0:
                            roi_reduced = self._pca_transform(
                                arr2d,
                                self._tex_pca_mean,
                                self._tex_pca_components,
                                self._texture_dim,
                            )
                            w = np.asarray(
                                weights if weights is not None else np.ones((roi_reduced.shape[0],), dtype=np.float64),
                                dtype=np.float64,
                            )
                            denom = float(w.sum())
                            if denom > 1e-9:
                                tex_vec = (roi_reduced * w[:, None] / denom).sum(axis=0)
                            else:
                                tex_vec = roi_reduced.mean(axis=0)
                    for i, k in enumerate(self._texture_keys):
                        out[k] = float(tex_vec[i]) if i < tex_vec.shape[0] else 0.0

            result.append(out)

        n_feat = len(self._video_keys)
        mat = np.zeros((len(result), n_feat), dtype=np.float64)
        for i, feat in enumerate(result):
            for j, k in enumerate(self._video_keys):
                mat[i, j] = float(feat.get(k, 0.0))

        if fit:
            self._feat_mean = mat.mean(axis=0)
            self._feat_std = mat.std(axis=0)
            self._feat_std = np.where(self._feat_std < 1e-9, 1.0, self._feat_std)
        else:
            if self._feat_mean is None or self._feat_std is None:
                raise RuntimeError("tab_v9 z-score not fitted.")

        mat = (mat - self._feat_mean) / self._feat_std
        np.nan_to_num(mat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        final: List[Dict[str, float]] = []
        for i in range(len(result)):
            row = OrderedDict()
            for j, k in enumerate(self._video_keys):
                result[i][k] = float(mat[i, j])
            for k in self._public_video_keys:
                row[k] = float(result[i].get(k, 0.0))
            final.append(row)
        return final

    def aggregate_subject(self, video_features: Sequence[Dict[str, float]]) -> Dict[str, float]:
        subject = super().aggregate_subject(video_features)
        out: Dict[str, float] = OrderedDict()
        for key in self._public_subject_keys:
            out[key] = float(subject.get(key, 0.0))
        return out


@register_feature_extractor("tab_v9")
class MotionStaticV9FeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9Features"


@register_feature_extractor("tab_v9_GD")
@register_feature_extractor("tab_v9_gd")
class MotionStaticV9GDFeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9GDFeatures"
    INCLUDE_MOTION = False


@register_feature_extractor("tab_v9_GM")
@register_feature_extractor("tab_v9_gm")
class MotionStaticV9GMFeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9GMFeatures"
    INCLUDE_TEXTURE = False


@register_feature_extractor("tab_v9_DM")
@register_feature_extractor("tab_v9_dm")
class MotionStaticV9DMFeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9DMFeatures"
    INCLUDE_GEOMETRY = False


@register_feature_extractor("tab_v9_G")
@register_feature_extractor("tab_v9_g")
class MotionStaticV9GFeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9GFeatures"
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


@register_feature_extractor("tab_v9_D")
@register_feature_extractor("tab_v9_d")
class MotionStaticV9DFeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9DFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


@register_feature_extractor("tab_v9_M")
@register_feature_extractor("tab_v9_m")
class MotionStaticV9MFeatureExtractor(_MotionStaticV9Base):
    name = "MotionStaticV9MFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False


__all__ = [
    "TAB_V9_GEOMETRY_KEYS",
    "TAB_V9_TEXTURE_KEYS",
    "TAB_V9_MOTION_KEYS",
    "TAB_V9_TOTAL_DIM",
    "MotionStaticV9FeatureExtractor",
    "MotionStaticV9GDFeatureExtractor",
    "MotionStaticV9GMFeatureExtractor",
    "MotionStaticV9DMFeatureExtractor",
    "MotionStaticV9GFeatureExtractor",
    "MotionStaticV9DFeatureExtractor",
    "MotionStaticV9MFeatureExtractor",
]
