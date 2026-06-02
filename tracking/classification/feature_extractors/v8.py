"""
TabV8 Feature Extractor

核心改進相比 TabV7：
1. 移除 aspect_ratio_mean/std 和 circularity_mean/std
2. 幾何特徵改為：篩選前 30% 高置信幀，然後做簡單平均（所有樣本等權）
3. 深度特徵改為：篩選前 30% 高置信幀，然後做置信加權平均
4. Geometry 維度從 8D → 4D，總體 24D → 20D
5. Motion 改為：投影到 4D 後，對 time 取 mean(4D) + std(4D) = 8D

設計理由：
- 移除的字段判別能力有限，且易受低品質檢測影響
- Motion 投影到 4D 再取 mean/std，比直接投影到 8D 再 global pool 保留更多時間統計資訊
- 結構更簡潔，模型更易訓練
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...core.interfaces import FramePrediction
from ...core.registry import register_feature_extractor
from .v4 import _safe_std_v4
from .v5 import MotionStaticV5FeatureExtractor, TextureBackboneWrapper, _resolve_moment_device_v5, torch
from .v6 import (
    lookup_depth_scale_from_table,
    resolve_depth_scale_for_video,
    scale_predictions_to_cm,
)


TAB_V8_GEOMETRY_KEYS: List[str] = [
    "csa_mean",
    "csa_std",
]

TAB_V8_TEXTURE_EMBED_DIM: int = 8
TAB_V8_TEXTURE_EVIDENCE_KEY: str = "cnn_disease_soft_ratio"
TAB_V8_TEXTURE_KEYS: List[str] = [
    *[f"cnn_features_{i:02d}" for i in range(TAB_V8_TEXTURE_EMBED_DIM)],
    TAB_V8_TEXTURE_EVIDENCE_KEY,
]

# Motion: 4D projection → mean(4D) + std(4D) = 8D
_TAB_V8_MOTION_PROJ_DIM: int = 4
TAB_V8_MOTION_KEYS: List[str] = [
    "moment_motion_mean_00", "moment_motion_mean_01",
    "moment_motion_mean_02", "moment_motion_mean_03",
    "moment_motion_std_00", "moment_motion_std_01",
    "moment_motion_std_02", "moment_motion_std_03",
]

TAB_V8_TOTAL_DIM: int = len(TAB_V8_GEOMETRY_KEYS) + len(TAB_V8_TEXTURE_KEYS) + len(TAB_V8_MOTION_KEYS)


def _compute_geometry_tab_v8(
    samples: Sequence[FramePrediction],
    confidence_percentile: float = 0.30,
) -> Dict[str, float]:
    """
    計算幾何特徵：篩選前 30% 高置信幀，然後對這些幀做簡單平均（不加權）。

    邏輯流程：
    1. 篩選有有效 segmentation.stats 且 area > 0 的樣本（usable samples）
    2. 提取 confidence 値（None → 1.0）
    3. 計算前 confidence_percentile% 的樣本子集
       - top_k = max(1, ceil(len(usable) * percentile))
       - threshold = sorted(confidences)[len - top_k]
    4. 篩選出 confidence >= threshold 的樣本（高置信幀）
    5. 對這些高置信幀計算簡單平均（所有樣本等權，無加權）

    邊界情況：
    - 無樣本：返回全 0 向量
    - confidence 全 None：視為全 1.0，等同全影片計算
    - usable frames < 3：top_k = max(1, ...)，保證至少 1 個樣本

    Args:
        samples: FramePrediction 列表（原始，未縮放）
        confidence_percentile: 頂部百分比 (default 0.30 = 前 30%)

    Returns:
        OrderedDict with keys: csa_mean, csa_std
    """
    zeros = OrderedDict((k, 0.0) for k in TAB_V8_GEOMETRY_KEYS)
    if not samples:
        return zeros

    # Step 1: 過濾有 segmentation 且面積有效的樣本
    usable = [
        s
        for s in samples
        if s.segmentation and s.segmentation.stats and getattr(s.segmentation.stats, "area_px", 0.0) > 0
    ]

    if not usable:
        return zeros

    # Step 2: 提取 confidence 値，None → 1.0
    confidences = np.array(
        [float(s.confidence) if s.confidence is not None else 1.0 for s in usable],
        dtype=np.float64,
    )

    # Step 3: 計算前 confidence_percentile% 的子集
    percentile = float(confidence_percentile)
    if not (0 < percentile <= 1.0):
        raise ValueError(f"confidence_percentile must be in (0, 1], got {percentile}")

    top_k_exact = float(len(usable)) * percentile
    top_k = max(1, int(np.ceil(top_k_exact)))

    sorted_conf_desc = np.sort(confidences)[::-1]
    if top_k > len(sorted_conf_desc):
        threshold = float(sorted_conf_desc[-1])
    else:
        threshold = float(sorted_conf_desc[top_k - 1])

    # Step 4: 篩選出高置信幀，並確保恰好選出 top_k 個
    high_conf_samples = [s for s in usable if (s.confidence is None or float(s.confidence) >= threshold)]

    # 若篩選結果超過或不足 top_k，利用降序排列確保恰好 top_k 個
    if len(high_conf_samples) != top_k:
        sample_with_conf = [(s, float(s.confidence) if s.confidence is not None else 1.0) for s in usable]
        sample_with_conf.sort(key=lambda x: x[1], reverse=True)
        high_conf_samples = [s for s, _ in sample_with_conf[:top_k]]

    # Step 5: 對高置信幀計算簡單平均（無加權）
    feat: Dict[str, float] = OrderedDict()

    areas = np.array([s.segmentation.stats.area_px for s in high_conf_samples], dtype=np.float64)

    if areas.size:
        feat["csa_mean"] = float(areas.mean())
        feat["csa_std"] = _safe_std_v4(areas)
    else:
        feat["csa_mean"] = 0.0
        feat["csa_std"] = 0.0

    # Step 6: 清理 NaN/Inf
    for key in TAB_V8_GEOMETRY_KEYS:
        value = float(feat.get(key, 0.0))
        feat[key] = value if np.isfinite(value) else 0.0

    return feat


class _MotionStaticV8Base(MotionStaticV5FeatureExtractor):
    """
    TabV8 基類。

    架構：
    - Geometry: 2D (CSA only)
    - Texture:  8D (CNN features)
    - Motion:   8D (MOMENT embeddings)
    - Total:    18D

    核心改進：
    1. 幾何特徵：篩選前 30% 高置信幀，對這些幀做簡單平均（所有樣本等權）
    2. 深度特徵：篩選前 30% 高置信幀，對這些幀做置信加權平均
    3. 移除 aspect_ratio / circularity（各 2D）
    4. 保持 Texture/Motion 與 V7 一致

    可配置參數 (in params dict):
    - confidence_percentile: float (default 0.30)
      幾何和深度特徵用於篩選高品質幀的百分比
    - depth_scale_lookup: Dict[str, DepthScaleEstimate]
      影片 → 深度縮放倍數的查詢表
    - depth_scale_lookup_strict: bool (default from lookup table)
      若為 True，找不到時報錯；False 嘗試自動估計
    """

    INCLUDE_GEOMETRY: bool = True
    INCLUDE_TEXTURE: bool = True
    INCLUDE_MOTION: bool = True

    # 預設信心度百分比：1.0 表示使用所有幀 (100%)
    CONFIDENCE_PERCENTILE: float = 1.0

    DEFAULT_CONFIG: Dict[str, Any] = {
        **MotionStaticV5FeatureExtractor.DEFAULT_CONFIG,
        "moment_pca_dim": _TAB_V8_MOTION_PROJ_DIM,
        "confidence_percentile": 1.0,
    }

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params=params)

        raw_cfg = dict(params or {})

        # 深度縮放配置（從 V7 繼承）
        raw_lookup = raw_cfg.get("depth_scale_lookup")
        self._depth_scale_lookup: Dict[str, Any] = dict(raw_lookup) if isinstance(raw_lookup, dict) else {}
        self._depth_scale_lookup_strict = bool(
            raw_cfg.get("depth_scale_lookup_strict", bool(self._depth_scale_lookup))
        )

        # V8 特定：信心度百分比
        self._confidence_percentile: float = float(raw_cfg.get("confidence_percentile", self.CONFIDENCE_PERCENTILE))
        self._texture_batch_size: int = max(1, int(raw_cfg.get("texture_batch_size", 16)))
        self._texture_evidence_all_frames: bool = bool(raw_cfg.get("texture_evidence_all_frames", False))
        self._texture_inference_cache_enabled: bool = bool(raw_cfg.get("texture_inference_cache_enabled", True))
        self._texture_inference_cache_dir = Path(
            str(raw_cfg.get("texture_inference_cache_dir", "ckpt/texture_inference_cache"))
        )

        # Motion: 投影到 4D，然後 mean+std = 8D
        self._moment_pca_dim = _TAB_V8_MOTION_PROJ_DIM
        self._motion_keys = list(TAB_V8_MOTION_KEYS) if self.INCLUDE_MOTION else []
        self._static_keys = list(TAB_V8_GEOMETRY_KEYS) if self.INCLUDE_GEOMETRY else []

        self._texture_embedding_dim = TAB_V8_TEXTURE_EMBED_DIM if self.INCLUDE_TEXTURE else 0
        self._texture_dim = len(TAB_V8_TEXTURE_KEYS) if self.INCLUDE_TEXTURE else 0
        self._texture_keys = list(TAB_V8_TEXTURE_KEYS[: self._texture_dim])

        self._non_deep_dim = len(self._motion_keys) + len(self._static_keys)
        self._video_keys = self._motion_keys + self._static_keys + self._texture_keys
        self._subject_keys = list(self._video_keys)

        # 公開 API（與 V7 保持一致）
        self._public_video_keys = self._static_keys + self._texture_keys + self._motion_keys
        self._public_subject_keys = list(self._public_video_keys)

    def _scaled_samples_for_video(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
    ) -> List[FramePrediction]:
        """將樣本從 pixel 轉換為 cm 單位（基於深度縮放）。"""
        depth_scale = self._resolve_depth_scale(video_path)
        return scale_predictions_to_cm(samples, depth_scale)

    def _resolve_depth_scale(self, video_path: Optional[str]) -> Any:
        """解析深度縮放：優先查詢表，失敗則自動估計。"""
        depth_scale = lookup_depth_scale_from_table(video_path, self._depth_scale_lookup)
        if depth_scale is None and not self._depth_scale_lookup_strict:
            depth_scale = resolve_depth_scale_for_video(video_path)
        return depth_scale

    def feature_order(self, level: str = "video") -> Sequence[str]:
        """[Geometry, Texture, Motion] 順序"""
        return self._public_subject_keys if str(level).lower() == "subject" else self._public_video_keys

    def _extract_moment_motion_vector_v8(
        self,
        samples: Sequence[FramePrediction],
        *,
        displacement_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """V8 override: 保留 MOMENT 的時間維度 (T, D)，不做 global pool。"""
        proj_dim = _TAB_V8_MOTION_PROJ_DIM
        zeros = np.zeros((len(TAB_V8_MOTION_KEYS),), dtype=np.float32)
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

        # 保留時間維度: (1, T, D) → (T, D)
        if emb_np.ndim == 4:
            emb_2d = emb_np[0].mean(axis=0)  # (patches, T, D) → (T, D)
        elif emb_np.ndim == 3:
            emb_2d = emb_np[0]  # (1, T, D) → (T, D)
        elif emb_np.ndim == 2:
            emb_2d = emb_np  # already (T, D)
        else:
            emb_2d = emb_np.reshape(1, -1)  # fallback

        # pretrain mode: 使用 learned projection per timestep
        if self._motion_mode != "freeze":
            wrapper = self._ensure_motion_wrapper(emb_2d.shape[1])
            try:
                dev = next(wrapper.parameters()).device
            except Exception:
                dev = torch.device("cpu")
            x_proj = torch.tensor(emb_2d, dtype=torch.float32, device=dev)
            with torch.no_grad():
                proj = wrapper(x_proj).detach().cpu().numpy().astype(np.float64)  # (T, 4)
            self._motion_projection_state_dict = {
                k: v.detach().cpu() for k, v in wrapper.proj.state_dict().items()
            }
            # mean + std over time
            mean_vec = proj.mean(axis=0)  # (4,)
            std_vec = proj.std(axis=0)    # (4,)
            std_vec = np.where(np.abs(std_vec) < 1e-9, 0.0, std_vec)
            motion = np.concatenate([mean_vec, std_vec]).astype(np.float32)  # (8,)
            return {
                "motion": motion,
                "_raw_moment_ts_embedding": emb_2d,
            }

        # freeze mode: 保存 (T, D) 給 finalize_batch 做 PCA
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
            _compute_geometry_tab_v8(scaled_samples, confidence_percentile=self._confidence_percentile)
            if self._static_keys
            else {}
        )

        motion_info = (
            self._extract_moment_motion_vector_v8(samples, displacement_scale=displacement_scale)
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

        # 儲存 time-series embedding 給 finalize_batch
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
        """
        提取 Texture 向量，使用前 30% 高置信幀 + confidence 加權聚合。

        步驟：
        1. 篩選前 30% 高置信幀（與幾何特徵一致）
        2. 對這些幀提取 ROI 和 CNN 嵌入
        3. 使用 confidence 作為權重進行加權聚合

        Returns:
            {"tex": np.ndarray, "_raw_texture_backbone_batch": ..., "_raw_texture_weights": ...}
        """
        zeros = np.zeros((self._texture_dim,), dtype=np.float32)

        if not samples or not video_path:
            return {"tex": zeros}

        # Step 1: 篩選前 30% 高置信幀，與幾何特徵邏輯一致
        usable = list(range(len(samples)))
        if not usable:
            return {"tex": zeros}

        # 提取 confidence 值，None → 1.0
        confidences = np.array(
            [float(s.confidence) if s.confidence is not None else 1.0 for s in samples],
            dtype=np.float64,
        )

        # 計算 top_k
        top_k_exact = float(len(usable)) * self._confidence_percentile
        top_k = max(1, int(np.ceil(top_k_exact)))

        # 篩選前 top_k 個高置信幀，按降序排列
        sample_with_conf = [
            (i, float(samples[i].confidence) if samples[i].confidence is not None else 1.0)
            for i in range(len(samples))
        ]
        sample_with_conf.sort(key=lambda x: x[1], reverse=True)
        picked_indices = sorted([idx for idx, _ in sample_with_conf[:top_k]])
        picked_samples = [samples[i] for i in picked_indices]
        picked_confidences = np.array([confidences[i] for i in picked_indices], dtype=np.float64)

        # Step 2: 提取 ROI 和 CNN 嵌入
        roi_batch, roi_weights_from_score = self._extract_roi_rgb_batch_for_custom_samples(
            picked_samples, video_path
        )

        if roi_batch.shape[0] == 0:
            return {"tex": zeros}

        if self._torch is None:
            return {"tex": zeros}

        wrapper = self._ensure_texture_wrapper()
        try:
            dev = next(wrapper.parameters()).device
        except Exception:  # noqa: BLE001
            dev = self._torch.device("cpu")

        if self._texture_evidence_all_frames:
            evidence = self._texture_soft_evidence_for_samples(
                wrapper,
                samples,
                confidences,
                video_path,
            )
            xb = None
        else:
            xb = self._torch.tensor(roi_batch, dtype=self._torch.float32, device=dev)
            evidence = self._texture_soft_evidence(wrapper, xb, picked_confidences)

        if self._texture_mode == "freeze":
            if xb is None:
                xb = self._torch.tensor(roi_batch, dtype=self._torch.float32, device=dev)
            with self._torch.no_grad():
                x_norm = (xb - wrapper.img_mean) / (wrapper.img_std + 1e-8)
                raw = wrapper._forward_backbone(x_norm).detach().cpu().numpy().astype(np.float64)

            # Step 3: 使用 confidence 作為權重進行加權聚合
            confidences_for_agg = picked_confidences / picked_confidences.sum()
            feat_aggregated = (raw * confidences_for_agg[:, None]).sum(axis=0)

            return {
                "tex": zeros,
                "_raw_texture_backbone_batch": raw,
                "_raw_texture_weights": picked_confidences,
                "_raw_texture_evidence": evidence,
            }

        feat = self._texture_embeddings_batched(wrapper, roi_batch).astype(np.float64)
        feat = feat.reshape(feat.shape[0], -1)

        # Step 3: 使用 confidence 加權聚合（而不是 score 加權）
        pooled = self._aggregate_features_with_confidence(feat, picked_confidences)
        out = np.zeros((self._texture_dim,), dtype=np.float32)
        embed_dim = int(getattr(self, "_texture_embedding_dim", self._texture_dim))
        n_embed = min(embed_dim, pooled.shape[0], out.shape[0])
        out[:n_embed] = pooled[:n_embed]
        if out.shape[0] > embed_dim:
            out[embed_dim] = float(evidence)
        return {
            "tex": out,
            "_raw_texture_backbone_batch": feat,
            "_raw_texture_weights": picked_confidences,
            "_raw_texture_evidence": evidence,
        }

    def _extract_roi_rgb_batch_for_custom_samples(
        self,
        samples: Sequence[FramePrediction],
        video_path: Optional[str],
    ) -> tuple:
        """提取指定樣本列表的 ROI（簡化版，只取存在的幀）。"""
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

                # 應用全局預處理
                frame_for_crop = frame
                if self._runtime_global_preprocs:
                    from .v3pro import _apply_preprocs_frame_like_segmentation

                    frame_for_crop = _apply_preprocs_frame_like_segmentation(
                        frame_for_crop, self._runtime_global_preprocs
                    )

                # 裁剪 ROI
                from .v3pro import _crop_roi_with_padding, _resolve_texture_roi_bbox

                crop_bbox, crop_pad_ratio = _resolve_texture_roi_bbox(s, self._roi_pad_ratio)
                roi = _crop_roi_with_padding(frame_for_crop, crop_bbox, crop_pad_ratio)
                if roi is None:
                    continue

                # 應用 ROI 預處理
                if self._runtime_roi_preprocs:
                    from .v3pro import _apply_preprocs_frame_like_segmentation

                    roi = _apply_preprocs_frame_like_segmentation(roi, self._runtime_roi_preprocs)

                # 調整大小並轉換為 CHW
                resized = cv2.resize(roi, (self._texture_image_size, self._texture_image_size), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32)
                patches.append(chw)
        finally:
            cap.release()

        if not patches:
            return empty_x, empty_w
        return np.stack(patches, axis=0), np.zeros((len(patches),), dtype=np.float64)

    def _texture_embeddings_batched(self, wrapper: Any, roi_batch: np.ndarray) -> np.ndarray:
        if roi_batch.shape[0] == 0 or self._torch is None:
            return np.zeros((0, int(getattr(self, "_texture_embedding_dim", self._texture_dim))), dtype=np.float32)
        try:
            dev = next(wrapper.parameters()).device
        except Exception:  # noqa: BLE001
            dev = self._torch.device("cpu")
        chunks: List[np.ndarray] = []
        bs = max(1, int(getattr(self, "_texture_batch_size", 16)))
        with self._torch.no_grad():
            for start in range(0, int(roi_batch.shape[0]), bs):
                xb = self._torch.tensor(
                    roi_batch[start:start + bs],
                    dtype=self._torch.float32,
                    device=dev,
                )
                emb = wrapper(xb).detach().cpu().numpy().astype(np.float32)
                chunks.append(emb.reshape(emb.shape[0], -1))
                del xb
                try:
                    if hasattr(self._torch, "cuda") and self._torch.cuda.is_available():
                        self._torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
        if not chunks:
            return np.zeros((0, int(getattr(self, "_texture_embedding_dim", self._texture_dim))), dtype=np.float32)
        return np.vstack(chunks)

    def _texture_soft_probabilities_batched(self, wrapper: Any, roi_batch: np.ndarray) -> Optional[np.ndarray]:
        prob_fn = getattr(wrapper, "positive_probabilities", None)
        if not callable(prob_fn) or roi_batch.shape[0] == 0 or self._torch is None:
            return None
        try:
            dev = next(wrapper.parameters()).device
        except Exception:  # noqa: BLE001
            dev = self._torch.device("cpu")
        chunks: List[np.ndarray] = []
        bs = max(1, int(getattr(self, "_texture_batch_size", 16)))
        with self._torch.no_grad():
            for start in range(0, int(roi_batch.shape[0]), bs):
                xb = self._torch.tensor(
                    roi_batch[start:start + bs],
                    dtype=self._torch.float32,
                    device=dev,
                )
                prob_t = prob_fn(xb)
                if prob_t is None:
                    return None
                chunks.append(prob_t.detach().cpu().numpy().astype(np.float64).reshape(-1))
                del xb
                try:
                    if hasattr(self._torch, "cuda") and self._torch.cuda.is_available():
                        self._torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
        if not chunks:
            return None
        return np.concatenate(chunks, axis=0)

    def _texture_soft_evidence_cache_path(
        self,
        samples: Sequence[FramePrediction],
        weights: np.ndarray,
        video_path: Optional[str],
    ) -> Optional[Path]:
        if not self._texture_inference_cache_enabled or not video_path:
            return None
        try:
            video_abs = os.path.abspath(str(video_path))
            vstat = os.stat(video_abs)
            ckpt = str(self._texture_pretrain_ckpt or "")
            ckpt_abs = os.path.abspath(ckpt) if ckpt else ""
            cstat = os.stat(ckpt_abs) if ckpt_abs and os.path.exists(ckpt_abs) else None
            sample_payload = []
            for idx, sample in enumerate(samples):
                seg = getattr(sample, "segmentation", None)
                roi_bbox = getattr(seg, "roi_bbox", None) if seg is not None else None
                sample_payload.append(
                    {
                        "frame_index": int(getattr(sample, "frame_index", idx)),
                        "bbox": [round(float(v), 4) for v in (getattr(sample, "bbox", None) or (0, 0, 0, 0))],
                        "roi_bbox": (
                            [round(float(v), 4) for v in roi_bbox]
                            if roi_bbox is not None and len(roi_bbox) == 4
                            else None
                        ),
                        "weight": round(float(weights[idx]), 6) if idx < len(weights) else None,
                    }
                )
            payload = {
                "schema": "tabx_texture_soft_evidence_v1",
                "video": video_abs,
                "video_size": int(vstat.st_size),
                "video_mtime_ns": int(vstat.st_mtime_ns),
                "ckpt": ckpt_abs,
                "ckpt_size": int(cstat.st_size) if cstat is not None else None,
                "ckpt_mtime_ns": int(cstat.st_mtime_ns) if cstat is not None else None,
                "backbone": str(self._texture_backbone),
                "image_size": int(self._texture_image_size),
                "roi_pad_ratio": float(self._roi_pad_ratio),
                "runtime_preprocs": {
                    "global": [getattr(p, "name", p.__class__.__name__) for p in self._runtime_global_preprocs],
                    "roi": [getattr(p, "name", p.__class__.__name__) for p in self._runtime_roi_preprocs],
                },
                "samples": sample_payload,
            }
            packed = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
            key = hashlib.sha256(packed.encode("utf-8")).hexdigest()
            return self._texture_inference_cache_dir / f"{key}.json"
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _aggregate_probabilities_with_confidence(prob: np.ndarray, weights: np.ndarray) -> float:
        prob = np.asarray(prob, dtype=np.float64).reshape(-1)
        if prob.size == 0:
            return 0.0
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] == prob.shape[0]:
            denom = float(w.sum())
            if denom > 1e-9:
                return float(np.sum(prob * (w / denom)))
        return float(prob.mean())

    def _texture_soft_evidence_for_samples(
        self,
        wrapper: Any,
        samples: Sequence[FramePrediction],
        weights: np.ndarray,
        video_path: Optional[str],
    ) -> float:
        cache_path = self._texture_soft_evidence_cache_path(samples, weights, video_path)
        if cache_path is not None and cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                return float(payload.get("evidence", 0.0))
            except Exception:  # noqa: BLE001
                pass

        roi_batch, _ = self._extract_roi_rgb_batch_for_custom_samples(samples, video_path)
        if roi_batch.shape[0] == 0:
            evidence = 0.0
        else:
            prob = self._texture_soft_probabilities_batched(wrapper, roi_batch)
            evidence = 0.0 if prob is None else self._aggregate_probabilities_with_confidence(prob, weights)

        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps(
                        {
                            "evidence": float(evidence),
                            "n_samples": int(len(samples)),
                            "batch_size": int(getattr(self, "_texture_batch_size", 16)),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:  # noqa: BLE001
                pass
        return float(evidence)

    @staticmethod
    def _aggregate_features_with_confidence(feat: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        """使用 confidence 作為權重進行加權聚合。"""
        if feat.ndim != 2 or feat.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)

        confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)
        if confidences.shape[0] == feat.shape[0]:
            denom = float(confidences.sum())
            if denom > 1e-9:
                w = confidences / denom
                return (feat * w[:, None]).sum(axis=0)

        # 如果 confidence 計數不符，回退到簡單平均
        return feat.mean(axis=0)

    @staticmethod
    def _texture_soft_evidence(wrapper: Any, xb: Any, weights: np.ndarray) -> float:
        prob_fn = getattr(wrapper, "positive_probabilities", None)
        if not callable(prob_fn):
            return 0.0
        torch_mod = getattr(xb, "new_empty", None)
        if torch_mod is not None:
            try:
                import torch as _torch

                with _torch.no_grad():
                    prob_t = prob_fn(xb)
            except Exception:
                prob_t = prob_fn(xb)
        else:
            prob_t = prob_fn(xb)
        if prob_t is None:
            return 0.0
        prob = prob_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if prob.size == 0:
            return 0.0
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] == prob.shape[0]:
            denom = float(w.sum())
            if denom > 1e-9:
                return float(np.sum(prob * (w / denom)))
        return float(prob.mean())

    @property
    def _torch(self):
        """懶加載 torch 模塊。"""
        try:
            import torch

            return torch
        except Exception:  # noqa: BLE001
            return None

    def _ensure_texture_wrapper(self):
        if self._texture_wrapper is not None:
            return self._texture_wrapper
        wrapper = TextureBackboneWrapper(
            mode=self._texture_mode,
            backbone_name=self._texture_backbone,
            texture_dim=int(getattr(self, "_texture_embedding_dim", self._texture_dim)),
            image_size=self._texture_image_size,
            pretrain_ckpt=self._texture_pretrain_ckpt,
            pretrained_imagenet=self._pretrained_backbone,
        )
        if torch is not None:
            dev = _resolve_moment_device_v5(self._texture_device)
            wrapper = wrapper.to(dev)
            wrapper.eval()
        self._texture_wrapper = wrapper
        return wrapper

    def finalize_batch(
        self,
        features_list: Sequence[Dict[str, float]],
        *,
        fit: bool = True,
    ) -> Sequence[Dict[str, float]]:
        """V8 finalize: motion 用 4D PCA + mean/std，texture/geometry 走父類。"""
        if not features_list:
            return []

        proj_dim = _TAB_V8_MOTION_PROJ_DIM  # 4

        # ── Motion: freeze mode PCA fit on (T, D) embeddings ──
        if self._motion_mode == "freeze" and self._motion_keys:
            ts_rows: List[np.ndarray] = []
            for feat in features_list:
                raw_ts = feat.get("_raw_moment_ts_embedding")
                if raw_ts is not None:
                    arr = np.asarray(raw_ts, dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0:
                        ts_rows.append(arr)
            if ts_rows:
                X_all = np.vstack(ts_rows)  # (sum_T, D)
                if fit:
                    _, self._motion_pca_mean, self._motion_pca_components = self._pca_fit_transform(
                        X_all, proj_dim,
                    )
                    self._moment_raw_dim = int(X_all.shape[1])
                elif self._motion_pca_mean is None or self._motion_pca_components is None:
                    raise RuntimeError(
                        "tab_v8 MOMENT PCA state not fitted. finalize_batch(fit=True) must run first."
                    )

        # ── Texture: delegate to parent for PCA fit ──
        # We need to handle texture PCA ourselves since we can't call super() cleanly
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
                        X_tex, int(getattr(self, "_texture_embedding_dim", self._texture_dim)),
                    )
                elif self._tex_pca_mean is None or self._tex_pca_components is None:
                    raise RuntimeError(
                        "tab_v8 freeze mode requires fitted texture PCA state."
                    )

        # ── Per-sample: compute motion mean/std + texture pooling ──
        result: List[Dict[str, float]] = []
        for feat in features_list:
            out = OrderedDict()

            # Motion: PCA → mean+std
            if self._motion_keys:
                motion_vec = np.zeros((len(TAB_V8_MOTION_KEYS),), dtype=np.float64)
                if self._motion_mode == "freeze":
                    raw_ts = feat.get("_raw_moment_ts_embedding")
                    if raw_ts is not None and self._motion_pca_mean is not None:
                        arr = np.asarray(raw_ts, dtype=np.float64)
                        if arr.ndim == 2 and arr.shape[0] > 0:
                            reduced = self._pca_transform(
                                arr, self._motion_pca_mean,
                                self._motion_pca_components, proj_dim,
                            )  # (T, 4)
                            mean_v = reduced.mean(axis=0)  # (4,)
                            std_v = reduced.std(axis=0)    # (4,)
                            std_v = np.where(np.abs(std_v) < 1e-9, 0.0, std_v)
                            motion_vec = np.concatenate([mean_v, std_v])
                else:
                    motion_vec = np.array(
                        [feat.get(k, 0.0) for k in self._motion_keys], dtype=np.float64
                    )
                for i, k in enumerate(self._motion_keys):
                    out[k] = float(motion_vec[i]) if i < motion_vec.shape[0] else 0.0

            # Geometry
            for k in self._static_keys:
                out[k] = float(feat.get(k, 0.0))

            # Texture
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
                                arr2d, self._tex_pca_mean,
                                self._tex_pca_components, int(getattr(self, "_texture_embedding_dim", self._texture_dim)),
                            )
                            w = np.asarray(
                                weights if weights is not None
                                else np.ones((roi_reduced.shape[0],), dtype=np.float64),
                                dtype=np.float64,
                            )
                            denom = float(w.sum())
                            if denom > 1e-9:
                                pooled_tex = (roi_reduced * w[:, None] / denom).sum(axis=0)
                            else:
                                pooled_tex = roi_reduced.mean(axis=0)
                            n_embed = min(tex_vec.shape[0], pooled_tex.shape[0])
                            tex_vec[:n_embed] = pooled_tex[:n_embed]
                    embed_dim = int(getattr(self, "_texture_embedding_dim", self._texture_dim))
                    if self._texture_dim > embed_dim:
                        tex_vec[embed_dim] = float(feat.get("_raw_texture_evidence", 0.0))
                    for i, k in enumerate(self._texture_keys):
                        out[k] = float(tex_vec[i]) if i < tex_vec.shape[0] else 0.0

            result.append(out)

        # ── Global Z-score ──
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
                raise RuntimeError("tab_v8 z-score not fitted.")

        mat = (mat - self._feat_mean) / self._feat_std
        np.nan_to_num(mat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Reorder to public key order [Geometry, Texture, Motion] ──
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
        """聚合多個影片特徵為受試者特徵（mean/std）。"""
        subject = super().aggregate_subject(video_features)
        out: Dict[str, float] = OrderedDict()
        for key in self._public_subject_keys:
            out[key] = float(subject.get(key, 0.0))
        return out


# ============================================================================
# 註冊所有 TabV8 變群組
# ============================================================================


@register_feature_extractor("tab_v8")
class MotionStaticV8FeatureExtractor(_MotionStaticV8Base):
    """完整版：Geometry (2D) + Texture (8D) + Motion (8D) = 18D"""

    name = "MotionStaticV8Features"


@register_feature_extractor("tab_v8_GD")
@register_feature_extractor("tab_v8_gd")
class MotionStaticV8GDFeatureExtractor(_MotionStaticV8Base):
    """Geometry + Texture 無 Motion：2D + 8D = 10D"""

    name = "MotionStaticV8GDFeatures"
    INCLUDE_MOTION = False


@register_feature_extractor("tab_v8_GM")
@register_feature_extractor("tab_v8_gm")
class MotionStaticV8GMFeatureExtractor(_MotionStaticV8Base):
    """Geometry + Motion 無 Texture：2D + 8D = 10D"""

    name = "MotionStaticV8GMFeatures"
    INCLUDE_TEXTURE = False


@register_feature_extractor("tab_v8_DM")
@register_feature_extractor("tab_v8_dm")
class MotionStaticV8DMFeatureExtractor(_MotionStaticV8Base):
    """Texture + Motion 無 Geometry：8D + 8D = 16D"""

    name = "MotionStaticV8DMFeatures"
    INCLUDE_GEOMETRY = False


@register_feature_extractor("tab_v8_G")
@register_feature_extractor("tab_v8_g")
class MotionStaticV8GFeatureExtractor(_MotionStaticV8Base):
    """僅 Geometry：2D"""

    name = "MotionStaticV8GFeatures"
    INCLUDE_TEXTURE = False
    INCLUDE_MOTION = False


@register_feature_extractor("tab_v8_D")
@register_feature_extractor("tab_v8_d")
class MotionStaticV8DFeatureExtractor(_MotionStaticV8Base):
    """僅 Texture：8D"""

    name = "MotionStaticV8DFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_MOTION = False


@register_feature_extractor("tab_v8_M")
@register_feature_extractor("tab_v8_m")
class MotionStaticV8MFeatureExtractor(_MotionStaticV8Base):
    """僅 Motion：8D"""

    name = "MotionStaticV8MFeatures"
    INCLUDE_GEOMETRY = False
    INCLUDE_TEXTURE = False


__all__ = [
    "TAB_V8_GEOMETRY_KEYS",
    "TAB_V8_TEXTURE_EMBED_DIM",
    "TAB_V8_TEXTURE_EVIDENCE_KEY",
    "TAB_V8_TEXTURE_KEYS",
    "TAB_V8_MOTION_KEYS",
    "TAB_V8_TOTAL_DIM",
    "MotionStaticV8FeatureExtractor",
    "MotionStaticV8GDFeatureExtractor",
    "MotionStaticV8GMFeatureExtractor",
    "MotionStaticV8DMFeatureExtractor",
    "MotionStaticV8GFeatureExtractor",
    "MotionStaticV8DFeatureExtractor",
    "MotionStaticV8MFeatureExtractor",
]
