"""Small MLP checks independent of the local V2 dataset and artifacts."""
import numpy as np
import pandas as pd
import pytest
from sklearn.utils.class_weight import compute_sample_weight

from src.models.train_mlp_v2 import ARCHITECTURES, build_mlp, fit_experiment, run


@pytest.mark.parametrize("architecture", ARCHITECTURES.values())
def test_mlp_training_only_preprocessing_and_weighted_fit(architecture):
    train = pd.DataFrame({"featA_elapsed_seconds": np.arange(20, dtype=float),
                          "featA_flow_type": ["known"] * 20})
    labels = pd.Series([0] * 16 + [1] * 4)
    validation = pd.DataFrame({"featA_elapsed_seconds": [1000., 2000.],
                               "featA_flow_type": ["unseen", "unseen"]})
    pipeline = build_mlp(train, architecture, max_iter=2)
    classifier = pipeline.named_steps["classifier"]
    assert classifier.hidden_layer_sizes == architecture
    assert classifier.early_stopping is False
    assert classifier.random_state == 42
    weights = compute_sample_weight("balanced", labels)
    assert weights[labels == 0].sum() == pytest.approx(weights[labels == 1].sum())
    with pytest.warns(UserWarning, match="converg"):
        pipeline.fit(train, labels, classifier__sample_weight=weights)
    numeric = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
    assert numeric.named_steps["scaler"].mean_[0] == pytest.approx(9.5)
    assert pipeline.predict_proba(validation).shape == (2, 2)
    result = fit_experiment(train, labels, validation, pd.Series([0, 1]), architecture, max_iter=2)
    assert result["converged"] is False
    assert result["iterations"] == 2
    assert result["training_weight_by_class"]["1"] > result["training_weight_by_class"]["0"]
    assert 0 <= result["validation_metrics"]["pr_auc"] <= 1


def test_existing_result_is_never_overwritten(tmp_path):
    output = tmp_path / "results.json"
    output.write_text("preserve")
    with pytest.raises(FileExistsError):
        run(output)
    assert output.read_text() == "preserve"
