import numpy as np
import pytest

from tracking.core.registry import CLASSIFIER_REGISTRY
import tracking.classification.classifiers  # noqa: F401  - trigger registration
from tracking.classification.engine import (
    _compute_shap_feature_importance,
    _compute_permutation_feature_importance,
    _normalise_feature_importance_methods,
    _tree_shap_inputs,
)


@pytest.fixture()
def toy_dataset():
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.5, 0.2],
            [0.2, 0.8],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 0, 1, 1, 1, 0], dtype=np.int64)
    return X, y


def _build_classifier(name: str, params=None):
    cls = CLASSIFIER_REGISTRY.get(name)
    assert cls is not None, f"Classifier '{name}' not registered"
    return cls(params or {})


def test_decision_tree_classifier(toy_dataset):
    X, y = toy_dataset
    clf = _build_classifier(
        "decision_tree",
        {"max_depth": 5, "criterion": "gini", "class_weight": None},
    )
    summary = clf.fit(X, y)
    assert "feature_importances" in summary
    preds = clf.predict(X)
    assert preds.shape == y.shape
    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], len(np.unique(y)))


def test_tree_importance_aligned_to_original_dimension():
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.2, 0.2, 0.0],
            [0.8, 0.8, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    clf = _build_classifier(
        "random_forest",
        {
            "n_estimators": 50,
            "random_state": 42,
            "class_weight": None,
            "tabular_preprocess": {
                "enabled": True,
                "imputer": "median",
                "corr_threshold": 0.98,
                "corr_min_features_keep": 1,
            },
        },
    )
    summary = clf.fit(X, y)
    importances = summary.get("feature_importances", [])
    assert isinstance(importances, list)
    assert len(importances) == X.shape[1]
    meta = summary.get("feature_importances_meta", {})
    assert meta.get("aligned_to_input") is True


def test_svm_classifier(toy_dataset):
    X, y = toy_dataset
    clf = _build_classifier(
        "svm",
        {"kernel": "rbf", "gamma": "scale", "probability": True, "class_weight": None},
    )
    summary = clf.fit(X, y)
    assert "support_vectors" in summary
    preds = clf.predict(X)
    assert preds.shape == y.shape
    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], len(np.unique(y)))


def test_feature_importance_method_config_can_select_shap_only():
    assert _normalise_feature_importance_methods({"method": "shap"}) == ["shap"]
    assert _normalise_feature_importance_methods({"methods": ["model", "shap"]}) == [
        "model_reported",
        "shap",
    ]


def test_tree_shap_fast_path_uses_tree_model_space(toy_dataset):
    X, y = toy_dataset
    clf = _build_classifier(
        "random_forest",
        {
            "n_estimators": 10,
            "random_state": 42,
            "class_weight": None,
            "tabular_preprocess": {"enabled": False},
        },
    )
    clf.fit(X, y)

    tree_inputs = _tree_shap_inputs(clf, X, X, ["a", "b"])

    assert tree_inputs is not None
    assert tree_inputs["feature_space"] == "input"
    assert tree_inputs["feature_names"] == ["a", "b"]
    assert tree_inputs["feature_indices"] == [0, 1]


def test_batched_permutation_feature_importance(toy_dataset):
    X, y = toy_dataset
    clf = _build_classifier(
        "decision_tree",
        {"max_depth": 3, "class_weight": None, "random_state": 42},
    )
    clf.fit(X, y)

    payload = _compute_permutation_feature_importance(
        clf,
        X,
        y,
        ["a", "b"],
        max_features=2,
        max_samples=6,
        random_state=42,
        batch_size=2,
    )

    assert payload is not None
    assert payload["method"] == "permutation_accuracy_drop_batched"
    assert payload["batch_size"] == 2
    assert payload["n_features_evaluated"] == 2


def test_auto_fast_feature_importance_uses_batched_ablation_for_non_tree(toy_dataset):
    X, y = toy_dataset
    clf = _build_classifier(
        "svm",
        {"kernel": "rbf", "gamma": "scale", "probability": True, "class_weight": None},
    )
    clf.fit(X, y)

    payload = _compute_shap_feature_importance(
        clf,
        X,
        y,
        ["a", "b"],
        X_background=X,
        max_features=2,
        max_samples=6,
        background_samples=6,
        algorithm="auto_fast",
        batch_size=2,
    )

    assert payload is not None
    assert payload["method"] == "batched_ablation_mean_abs_delta"
    assert payload["explainer"] == "BatchedAblation"
    assert payload["batch_size"] == 2
    assert "helpful_delta" in payload["importances"][0]


