from __future__ import annotations

from tracking.preproc import clahe  # noqa: F401
from tracking.classification.engine import (
    _VIDEO_FEATURE_CACHE,
    _build_texture_pretrain_auto_root,
    _build_runtime_preprocs,
    _ensure_texture_pretrain_ckpt,
    _feature_extraction_cache_identity,
    _infer_texture_embedding_dim,
    _prepare_entity_features,
    _inject_texture_roi_pad_ratio_default,
    _inject_runtime_preprocessing_into_feature_cfg,
    _exclude_loso_subjects,
    _subject_from_video_path,
)
from tracking.core.interfaces import FramePrediction
from tracking.classification.feature_extractors.v3pro import _build_runtime_preprocs_from_cfg
from tracking.core.registry import FEATURE_EXTRACTOR_REGISTRY
import tracking.classification.feature_extractors_ext  # noqa: F401
import tracking.classification.feature_extractors_v4  # noqa: F401
import tracking.classification.feature_extractors_v5  # noqa: F401


def test_subject_from_video_path_normalises_directory_prefix(tmp_path):
    root = tmp_path / "dataset"
    video = root / "001_subjectA" / "Grasp.avi"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.touch()

    subj = _subject_from_video_path(str(video), str(root))
    assert subj == "001"


def test_runtime_preproc_routing_hybrid_scheme():
    cfg = {
        "runtime_preprocessing": {
            "scheme": "C",
            "preproc_steps": [
                {"name": "CLAHE", "params": {"clip_limit": 2.0}},
            ],
        }
    }

    global_preprocs, roi_preprocs = _build_runtime_preprocs(cfg)
    assert len(global_preprocs) == 0
    assert len(roi_preprocs) == 1


def test_runtime_preproc_builder_is_aligned_between_training_and_feature_extractors():
    steps = [{"name": "CLAHE", "params": {"clip_limit": 2.0}}]
    expected = {
        "A": (1, 0),
        "B": (0, 1),
        "C": (0, 1),
    }

    for scheme, target_counts in expected.items():
        runtime_cfg = {"scheme": scheme, "preproc_steps": steps}
        train_global, train_roi = _build_runtime_preprocs({"runtime_preprocessing": runtime_cfg})
        feat_global, feat_roi = _build_runtime_preprocs_from_cfg(runtime_cfg)

        assert (len(train_global), len(train_roi)) == target_counts
        assert (len(feat_global), len(feat_roi)) == target_counts


def test_runtime_preproc_injected_into_legacy_texture_extractor():
    cfg = {
        "runtime_preprocessing": {
            "scheme": "C",
            "preproc_steps": [
                {"name": "CLAHE", "params": {"clip_limit": 2.0}},
            ],
        }
    }
    feature_cfg = {"name": "tab_v2", "params": {}}

    injected = _inject_runtime_preprocessing_into_feature_cfg(cfg, feature_cfg)
    ext_cls = FEATURE_EXTRACTOR_REGISTRY["tab_v2"]
    ext = ext_cls(injected["params"])

    assert len(ext._runtime_global_preprocs) == 0
    assert len(ext._runtime_roi_preprocs) == 1


def test_runtime_preproc_injected_into_tab_v4_texture_extractor():
    cfg = {
        "runtime_preprocessing": {
            "scheme": "C",
            "preproc_steps": [
                {"name": "CLAHE", "params": {"clip_limit": 2.0}},
            ],
        }
    }
    feature_cfg = {"name": "tab_v4", "params": {}}

    injected = _inject_runtime_preprocessing_into_feature_cfg(cfg, feature_cfg)
    ext_cls = FEATURE_EXTRACTOR_REGISTRY["tab_v4"]
    ext = ext_cls(injected["params"])

    assert len(ext._runtime_global_preprocs) == 0
    assert len(ext._runtime_roi_preprocs) == 1


def test_runtime_preproc_injected_into_tab_v5_texture_extractor():
    cfg = {
        "runtime_preprocessing": {
            "scheme": "C",
            "preproc_steps": [
                {"name": "CLAHE", "params": {"clip_limit": 2.0}},
            ],
        }
    }
    feature_cfg = {"name": "tab_v5", "params": {}}

    injected = _inject_runtime_preprocessing_into_feature_cfg(cfg, feature_cfg)
    ext_cls = FEATURE_EXTRACTOR_REGISTRY["tab_v5"]
    ext = ext_cls(injected["params"])

    assert len(ext._runtime_global_preprocs) == 0
    assert len(ext._runtime_roi_preprocs) == 1


def test_runtime_preproc_injected_into_tab_v5_lite_texture_extractor():
    cfg = {
        "runtime_preprocessing": {
            "scheme": "C",
            "preproc_steps": [
                {"name": "CLAHE", "params": {"clip_limit": 2.0}},
            ],
        }
    }
    feature_cfg = {"name": "tab_v5_lite", "params": {}}

    injected = _inject_runtime_preprocessing_into_feature_cfg(cfg, feature_cfg)
    ext_cls = FEATURE_EXTRACTOR_REGISTRY["tab_v5_lite"]
    ext = ext_cls(injected["params"])

    assert len(ext._runtime_global_preprocs) == 0
    assert len(ext._runtime_roi_preprocs) == 1


def test_texture_pretrain_auto_root_is_stable_for_same_texture_head(tmp_path):
    train_videos = {
        str(tmp_path / "dataset" / "001" / "Grasp.avi"): [],
        str(tmp_path / "dataset" / "002" / "Rest.avi"): [],
    }
    runtime_cfg = {
        "scheme": "C",
        "preproc_steps": [{"name": "CLAHE", "params": {"clip_limit": 2.0}}],
    }

    root_a = _build_texture_pretrain_auto_root(
        cache_dir=tmp_path / "cache",
        dataset_root=str(tmp_path / "dataset"),
        train_videos=train_videos,
        feature_name="tab_v8",
        backbone="convnext_tiny",
        embedding_dim=8,
        input_size=96,
        max_frames_per_video=16,
        val_ratio=0.2,
        roi_pad_ratio=0.15,
        seed=42,
        runtime_preprocessing=runtime_cfg,
    )
    root_b = _build_texture_pretrain_auto_root(
        cache_dir=tmp_path / "cache",
        dataset_root=str(tmp_path / "dataset"),
        train_videos=train_videos,
        feature_name="tab_v8",
        backbone="convnext_tiny",
        embedding_dim=8,
        input_size=96,
        max_frames_per_video=16,
        val_ratio=0.2,
        roi_pad_ratio=0.15,
        seed=42,
        runtime_preprocessing=runtime_cfg,
    )

    assert root_a == root_b

    root_c = _build_texture_pretrain_auto_root(
        cache_dir=tmp_path / "cache",
        dataset_root=str(tmp_path / "dataset"),
        train_videos=train_videos,
        feature_name="tab_x",
        backbone="convnext_tiny",
        embedding_dim=3,
        input_size=96,
        max_frames_per_video=16,
        val_ratio=0.2,
        roi_pad_ratio=0.15,
        seed=42,
        runtime_preprocessing=runtime_cfg,
    )

    assert root_a != root_c


def test_texture_pretrain_auto_root_changes_when_runtime_preproc_changes(tmp_path):
    train_videos = {
        str(tmp_path / "dataset" / "001" / "Grasp.avi"): [],
    }
    root_a = _build_texture_pretrain_auto_root(
        cache_dir=tmp_path / "cache",
        dataset_root=str(tmp_path / "dataset"),
        train_videos=train_videos,
        feature_name="tab_v8",
        backbone="convnext_tiny",
        embedding_dim=8,
        input_size=96,
        max_frames_per_video=16,
        val_ratio=0.2,
        roi_pad_ratio=0.15,
        seed=42,
        runtime_preprocessing={"scheme": "A", "preproc_steps": []},
    )
    root_b = _build_texture_pretrain_auto_root(
        cache_dir=tmp_path / "cache",
        dataset_root=str(tmp_path / "dataset"),
        train_videos=train_videos,
        feature_name="tab_v8",
        backbone="convnext_tiny",
        embedding_dim=8,
        input_size=96,
        max_frames_per_video=16,
        val_ratio=0.2,
        roi_pad_ratio=0.15,
        seed=42,
        runtime_preprocessing={
            "scheme": "C",
            "preproc_steps": [{"name": "CLAHE", "params": {"clip_limit": 2.0}}],
        },
    )

    assert root_a != root_b


def test_texture_pretrain_embedding_dim_does_not_override_tabx_fixed_texture_dim():
    assert _infer_texture_embedding_dim("tab_x", {}, {"embedding_dim": 3}) == 5
    assert _infer_texture_embedding_dim("tab_v8", {}, {"embedding_dim": 3}) == 8
    assert _infer_texture_embedding_dim("tsc_v5", {}, {"embedding_dim": 8}) == 3


def test_texture_pretrain_uses_feature_roi_pad_ratio_first(tmp_path, monkeypatch):
    feature_cfg = {
        "name": "tab_v4",
        "params": {
            "texture_mode": "pretrain",
            "texture_backbone": "convnext_tiny",
            "roi_pad_ratio": 0.33,
            "texture_pretrain_ckpt": str(tmp_path / "missing.pth"),
        },
    }
    classification_cfg = {
        "runtime_preprocessing": {"scheme": "A", "preproc_steps": []},
        "texture_pretrain": {
            "cache_dir": str(tmp_path / "cache"),
            "roi_pad_ratio": 0.15,
            "cache_enabled": True,
        },
    }
    train_videos = {str(tmp_path / "dataset" / "001" / "Grasp.avi"): []}
    labels = {"001": 1}

    captured = {}

    import tracking.classification.engine as engine_mod
    def _fake_auto_root(**kwargs):
        captured["roi_pad_ratio"] = kwargs["roi_pad_ratio"]
        raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(engine_mod, "_build_texture_pretrain_auto_root", _fake_auto_root)

    try:
        updated = _ensure_texture_pretrain_ckpt(
            classification_cfg=classification_cfg,
            feature_cfg=feature_cfg,
            dataset_root=str(tmp_path / "dataset"),
            train_videos=train_videos,
            labels=labels,
            results_dir=str(tmp_path / "results"),
            logger=lambda _msg: None,
        )
    except RuntimeError as exc:
        assert str(exc) == "stop-after-capture"
        updated = None

    assert updated is None
    assert captured["roi_pad_ratio"] == 0.33


def test_texture_roi_pad_default_for_pipeline_inference_pretrained_true():
    feature_cfg = {
        "name": "tab_v4",
        "params": {
            "texture_mode": "freeze",
            "pretrained_backbone": True,
        },
    }

    updated = _inject_texture_roi_pad_ratio_default(feature_cfg)

    assert updated["params"]["roi_pad_ratio"] == 0.2


def test_texture_roi_pad_default_for_pipeline_inference_pretrained_false():
    feature_cfg = {
        "name": "tab_v4",
        "params": {
            "texture_mode": "freeze",
            "pretrained_backbone": False,
        },
    }

    updated = _inject_texture_roi_pad_ratio_default(feature_cfg)

    assert updated["params"]["roi_pad_ratio"] == 0.0


def test_texture_roi_pad_default_does_not_override_explicit_value():
    feature_cfg = {
        "name": "tab_v5",
        "params": {
            "texture_mode": "freeze",
            "pretrained_backbone": False,
            "roi_pad_ratio": 0.22,
        },
    }

    updated = _inject_texture_roi_pad_ratio_default(feature_cfg)

    assert updated["params"]["roi_pad_ratio"] == 0.22


def test_exclude_loso_subjects_removes_blocked_subjects():
    entities = ["001/A", "002/B", "003/C"]
    owner = {"001/A": "001", "002/B": "002", "003/C": "003"}

    kept, removed, overlap = _exclude_loso_subjects(entities, owner, ["002"])

    assert kept == ["001/A", "003/C"]
    assert removed == 1
    assert overlap == []


def test_prepare_entity_features_reuses_in_memory_raw_video_cache(tmp_path):
    _VIDEO_FEATURE_CACHE.clear()

    class DummyExtractor:
        def __init__(self):
            self.calls = 0

        def extract_video(self, samples, video_path=None):
            self.calls += 1
            return {"n": float(len(samples)), "call": float(self.calls)}

        def aggregate_subject(self, video_features):
            return dict(video_features[0])

        def feature_order(self, level="video"):
            return ["n", "call"]

    video = tmp_path / "control101_left_68yo_female.avi"
    video.write_bytes(b"fake video")
    samples = [FramePrediction(0, (1.0, 2.0, 3.0, 4.0), confidence=0.9)]
    videos = {str(video): samples}
    logs = []

    first = DummyExtractor()
    train_features, _, _ = _prepare_entity_features(
        first,
        videos,
        "video",
        logs.append,
        dataset_root=str(tmp_path),
        feature_cache_identity="same-experiment-feature-config",
    )

    second = DummyExtractor()
    cached_features, _, _ = _prepare_entity_features(
        second,
        videos,
        "video",
        logs.append,
        dataset_root=str(tmp_path),
        feature_cache_identity="same-experiment-feature-config",
    )

    assert first.calls == 1
    assert second.calls == 0
    assert cached_features == train_features
    assert any("reused cached raw features" in msg for msg in logs)


def test_tabx_ablation_reuses_superset_raw_video_cache(tmp_path):
    _VIDEO_FEATURE_CACHE.clear()

    class FullTabXLike:
        _static_keys = ["csa_mean"]
        _texture_keys = ["cnn_features_00"]
        _motion_keys = ["displacement_x_mean"]

        def __init__(self):
            self.calls = 0

        def extract_video(self, samples, video_path=None):
            self.calls += 1
            return {
                "csa_mean": 1.0,
                "cnn_features_00": 2.0,
                "displacement_x_mean": 3.0,
            }

        def finalize_batch(self, features, fit=True):
            return features

        def aggregate_subject(self, video_features):
            return dict(video_features[0])

        def feature_order(self, level="video"):
            return ["csa_mean", "cnn_features_00", "displacement_x_mean"]

    class GDTabXLike:
        _static_keys = ["csa_mean"]
        _texture_keys = ["cnn_features_00"]
        _motion_keys = []

        def __init__(self):
            self.calls = 0

        def extract_video(self, samples, video_path=None):
            self.calls += 1
            return {"csa_mean": 10.0, "cnn_features_00": 20.0}

        def finalize_batch(self, features, fit=True):
            return features

        def aggregate_subject(self, video_features):
            return dict(video_features[0])

        def feature_order(self, level="video"):
            return ["csa_mean", "cnn_features_00"]

    video = tmp_path / "F001_70y.avi"
    video.write_bytes(b"fake video")
    samples = [FramePrediction(0, (1.0, 2.0, 3.0, 4.0), confidence=0.9)]
    videos = {str(video): samples}
    logs = []

    full_identity = _feature_extraction_cache_identity({"name": "tab_x", "params": {"texture_mode": "freeze"}})
    gd_identity = _feature_extraction_cache_identity({"name": "tab_x_gd", "params": {"texture_mode": "freeze"}})
    assert full_identity == gd_identity

    full = FullTabXLike()
    _prepare_entity_features(
        full,
        videos,
        "video",
        logs.append,
        dataset_root=str(tmp_path),
        feature_cache_identity=full_identity,
    )

    gd = GDTabXLike()
    gd_features, _, _ = _prepare_entity_features(
        gd,
        videos,
        "video",
        logs.append,
        dataset_root=str(tmp_path),
        feature_cache_identity=gd_identity,
    )

    assert full.calls == 1
    assert gd.calls == 0
    assert list(gd_features.values())[0]["cnn_features_00"] == 2.0
    assert any("reused cached raw features" in msg for msg in logs)


def test_tabx_superset_does_not_reuse_incomplete_ablation_cache(tmp_path):
    _VIDEO_FEATURE_CACHE.clear()

    class GDTabXLike:
        _static_keys = ["csa_mean"]
        _texture_keys = ["cnn_features_00"]
        _motion_keys = []

        def extract_video(self, samples, video_path=None):
            return {"csa_mean": 1.0, "cnn_features_00": 2.0}

        def feature_order(self, level="video"):
            return ["csa_mean", "cnn_features_00"]

    class FullTabXLike:
        _static_keys = ["csa_mean"]
        _texture_keys = ["cnn_features_00"]
        _motion_keys = ["displacement_x_mean"]

        def __init__(self):
            self.calls = 0

        def extract_video(self, samples, video_path=None):
            self.calls += 1
            return {
                "csa_mean": 1.0,
                "cnn_features_00": 2.0,
                "displacement_x_mean": 3.0,
            }

        def feature_order(self, level="video"):
            return ["csa_mean", "cnn_features_00", "displacement_x_mean"]

    video = tmp_path / "F001_70y.avi"
    video.write_bytes(b"fake video")
    samples = [FramePrediction(0, (1.0, 2.0, 3.0, 4.0), confidence=0.9)]
    videos = {str(video): samples}
    logs = []
    identity = _feature_extraction_cache_identity({"name": "tab_x_gd", "params": {"texture_mode": "freeze"}})

    _prepare_entity_features(GDTabXLike(), videos, "video", logs.append, dataset_root=str(tmp_path), feature_cache_identity=identity)

    full = FullTabXLike()
    _prepare_entity_features(full, videos, "video", logs.append, dataset_root=str(tmp_path), feature_cache_identity=identity)

    assert full.calls == 1
