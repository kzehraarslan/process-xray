"""Small preprocessing, categorical and neural training regressions; no local data."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")
import torch

from src.models.tabular_neural_v3 import (
    TabularEncoder, EntityEmbeddingMLP, CompactFTTransformer, fit_network, predict, seed_everything,
)
from src.models.benchmark_architectures_v3 import (
    xgb_vocabulary, xgb_frame, fit_xgb, metrics, restore_encoder, COMMON_NN,
)


def frame():
    return pd.DataFrame({"category": pd.Categorical(["", "a", "b", "a", "", "b"], categories=["", "a", "b", "future"]),
                         "ctxV3_amount_1": [-100., 0., 1., 10., 100., 10000.],
                         "number": [0., 1., 0., 1., np.nan, 2.]})


def test_encoder_uses_observed_fit_values_and_preserves_empty_null_unknown():
    X = frame()
    original = X.copy(deep=True)
    encoder = TabularEncoder(["category"]).fit(X)
    assert "future" not in encoder.vocabularies["category"]
    assert encoder.vocabularies["category"][""] >= 2
    evaluation = X.astype({"category": object}).iloc[:3].copy()
    evaluation["category"] = ["future", None, ""]
    evaluation["ctxV3_amount_1"] = [-1e100, 0., 1e100]
    means = encoder.means.copy()
    cats, nums = encoder.transform(evaluation)
    assert cats[:, 0].tolist() == [0, 1, encoder.vocabularies["category"][""]]
    assert torch.isfinite(nums).all() and nums.abs().max() <= 10
    np.testing.assert_array_equal(means, encoder.means)
    pd.testing.assert_frame_equal(X, original)
    with pytest.raises(ValueError, match="schema"):
        encoder.transform(evaluation[list(evaluation)[::-1]])


@pytest.mark.parametrize("architecture", [EntityEmbeddingMLP, CompactFTTransformer])
def test_both_networks_train_the_explicit_unknown_embedding(architecture):
    seed_everything()
    model = architecture([5, 4], 3)
    cats = torch.zeros((8, 2), dtype=torch.int64)
    nums = torch.randn(8, 3)
    logits = model(cats, nums)
    assert logits.shape == (8,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert model.embeddings[0].weight.grad[0].abs().sum() > 0


def test_temporal_early_stopping_restores_best_epoch_without_validation_vocab():
    X = frame()
    evaluation = X.astype({"category": object}).copy()
    evaluation["category"] = "new-actor"
    config = dict(COMMON_NN, architecture="entity", imbalance="sqrt", max_epochs=5,
                  patience=2, min_delta=2., batch_size=3)
    y = np.array([0, 1, 0, 1, 0, 1])
    model, encoder, info = fit_network(X, y, config, ["category"], evaluation=(evaluation, y))
    assert info["early_stopped"] and info["best_epoch"] == 1 and info["epochs_completed"] == 3
    assert "new-actor" not in encoder.vocabularies["category"]
    assert np.isfinite(predict(model, encoder.transform(evaluation))).all()
    model2, encoder2, info2 = fit_network(X, y, config, ["category"], evaluation=(evaluation, y))
    np.testing.assert_array_equal(predict(model, encoder.transform(evaluation)), predict(model2, encoder2.transform(evaluation)))


def test_fixed_epoch_refit_has_no_evaluation_and_transformer_is_finite():
    X, y = frame(), np.array([0, 1, 0, 1, 0, 1])
    config = dict(COMMON_NN, architecture="transformer", imbalance="sqrt", batch_size=3)
    model, encoder, info = fit_network(X, y, config, ["category"], fixed_epochs=2)
    assert info["epochs_completed"] == 2 and not info["early_stopped"]
    assert all("evaluation_ap" not in row for row in info["history"])
    assert np.isfinite(predict(model, encoder.transform(X))).all()


def test_encoder_state_round_trip_preserves_training_only_maps_and_scaling():
    X = frame()
    encoder = TabularEncoder(["category"]).fit(X)
    restored = restore_encoder(json.loads(json.dumps(encoder.state())))
    for a, b in zip(encoder.transform(X), restored.transform(X)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_xgboost_native_categories_preserve_empty_and_route_unseen_to_missing(tmp_path):
    X = frame()
    cats = ["category"]
    vocabulary = xgb_vocabulary(X, cats)
    assert "future" not in vocabulary["category"] and "" in vocabulary["category"]
    B = X.astype({"category": object}).copy()
    B.loc[0, "category"] = "future"
    B.loc[1, "category"] = None
    transformed = xgb_frame(B, vocabulary)
    assert transformed.category.isna().iloc[:2].all()
    assert list(transformed.category.cat.categories) == vocabulary["category"]
    config = dict(max_depth=2, n_estimators=3, learning_rate=.1, reg_lambda=10., min_child_weight=1., imbalance="none")
    model, vocabulary, info = fit_xgb(X, np.array([0, 1, 0, 1, 0, 1]), config, cats)
    scores = model.predict_proba(xgb_frame(B, vocabulary))[:, 1]
    assert np.isfinite(scores).all() and info["parameters"]["enable_categorical"]
    output = tmp_path/"native.ubj"
    model.save_model(output)
    import xgboost
    restored = xgboost.XGBClassifier()
    restored.load_model(output)
    np.testing.assert_array_equal(scores, restored.predict_proba(xgb_frame(B, vocabulary))[:, 1])


def test_f1_threshold_is_fixed_and_ap_uses_sklearn_definition():
    y, scores = np.array([0, 1, 0, 1]), np.array([.1, .5, .4, .9])
    result = metrics(y, scores)
    assert result["f1_at_0_5"] == 1.
    assert result["average_precision"] == 1.
