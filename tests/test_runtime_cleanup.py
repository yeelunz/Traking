from __future__ import annotations

from tracking.classification.feature_extractors import v5
from tracking.orchestrator.runner import PipelineRunner
from tracking.segmentation.workflow import SegmentationWorkflow
from tracking.utils import init_bbox


class _DummyModule:
    def __init__(self) -> None:
        self.eval_called = False
        self.to_calls = []

    def eval(self) -> None:
        self.eval_called = True

    def to(self, device):  # noqa: ANN001
        self.to_calls.append(device)
        return self


class _DummyOwner:
    def __init__(self) -> None:
        self.model = _DummyModule()


class _DummyReleaser:
    def __init__(self) -> None:
        self.released = False

    def release_resources(self) -> None:
        self.released = True


def test_clear_moment_pipeline_cache_empties_global_cache() -> None:
    old_cache = dict(v5._MOMENT_PIPELINE_CACHE)
    try:
        v5._MOMENT_PIPELINE_CACHE.clear()
        v5._MOMENT_PIPELINE_CACHE[("dummy", "cuda")] = _DummyModule()
        released = v5.clear_moment_pipeline_cache()
        assert released == 1
        assert v5._MOMENT_PIPELINE_CACHE == {}
    finally:
        v5._MOMENT_PIPELINE_CACHE.clear()
        v5._MOMENT_PIPELINE_CACHE.update(old_cache)


def test_clear_yolo_model_cache_empties_global_cache() -> None:
    old_cache = dict(init_bbox._YOLO_MODEL_CACHE)
    try:
        init_bbox._YOLO_MODEL_CACHE.clear()
        init_bbox._YOLO_MODEL_CACHE["dummy.pt"] = _DummyModule()
        released = init_bbox.clear_yolo_model_cache()
        assert released == 1
        assert init_bbox._YOLO_MODEL_CACHE == {}
    finally:
        init_bbox._YOLO_MODEL_CACHE.clear()
        init_bbox._YOLO_MODEL_CACHE.update(old_cache)


def test_segmentation_workflow_release_resources_drops_model() -> None:
    workflow = SegmentationWorkflow.__new__(SegmentationWorkflow)
    dummy_model = _DummyModule()
    workflow.model = dummy_model
    workflow.preprocs = [object()]
    workflow.roi_preprocs = [object()]

    workflow.release_resources()

    assert workflow.model is None
    assert workflow.preprocs == []
    assert workflow.roi_preprocs == []
    assert dummy_model.eval_called is True
    assert dummy_model.to_calls[-1] == "cpu"


def test_pipeline_runner_cleanup_releases_objects_and_collections(tmp_path) -> None:
    runner = PipelineRunner(
        {
            "dataset": {"root": str(tmp_path)},
            "output": {"results_root": str(tmp_path / "results")},
        }
    )
    owner = _DummyOwner()
    releaser = _DummyReleaser()
    payload_dict = {"a": [1, 2, 3]}
    payload_list = [1, 2, 3]

    stats = runner._cleanup_experiment_runtime(
        objects=[owner, releaser],
        collections=[payload_dict, payload_list],
        clear_global_caches=False,
    )

    assert owner.model is None
    assert releaser.released is True
    assert payload_dict == {}
    assert payload_list == []
    assert stats["released_objects"] >= 2
    assert stats["cleared_collections"] == 2
