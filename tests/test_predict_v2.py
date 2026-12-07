
"""Tests for the validated Process X-Ray V2 inference interface."""

import pytest

from src.models import predict_v2


class FakeModel:
    """A minimal model implementing the V2 inference contract."""

    def __init__(self):
        # Deliberately use a non-alphabetical order to test ordering.
        self.feature_names_in_ = list(
            reversed(sorted(predict_v2.ALL_FEATURES))
        )
        self.classes_ = [0, 1]
        self.probabilities = [[0.6, 0.4]]
        self.received_frame = None

    def predict_proba(self, frame):
        self.received_frame = frame.copy()
        return self.probabilities


@pytest.fixture
def valid_features():
    """Construct a complete 23-feature input."""

    features = {
        name: "example"
        for name in predict_v2.CATEGORICAL_FEATURES
    }

    features.update({
        name: 10.0
        for name in predict_v2.FLOAT_FEATURES
    })

    features.update({
        name: 0
        for name in predict_v2.INTEGER_FEATURES
    })

    features["featA_pred_hour"] = 12
    features["featA_pred_dayofweek"] = 2
    features["featB_has_repeat"] = 1

    assert len(features) == 23
    return features


@pytest.fixture
def mock_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(
        predict_v2,
        "load_model",
        lambda _: model,
    )
    return model


def test_predict_risk_returns_expected_output(
    mock_model,
    valid_features,
):
    result = predict_v2.predict_risk(valid_features)

    assert result["risk_score"] == pytest.approx(0.4)
    assert result["prediction_horizon_days"] == 60
    assert result["model_version"] == "v2_random_forest"
    assert result["score_calibrated"] is False


def test_predict_risk_preserves_feature_order(
    mock_model,
    valid_features,
):
    predict_v2.predict_risk(valid_features)

    assert list(mock_model.received_frame.columns) == (
        mock_model.feature_names_in_
    )

    assert (
        mock_model.received_frame.iloc[0]["featA_pred_hour"]
        == 12
    )


def test_predict_risk_ignores_extra_features(
    mock_model,
    valid_features,
):
    valid_features["unused_field"] = "ignored"

    predict_v2.predict_risk(valid_features)

    assert "unused_field" not in (
        mock_model.received_frame.columns
    )


def test_predict_risk_preserves_empty_spend_area(
    mock_model,
    valid_features,
):
    valid_features["featA_spend_area"] = ""

    result = predict_v2.predict_risk(valid_features)

    assert result["risk_score"] == pytest.approx(0.4)
    assert mock_model.received_frame.iloc[0]["featA_spend_area"] == ""
    assert valid_features["featA_spend_area"] == ""


@pytest.mark.parametrize("value", [" ", "\t\n", None, 0, False, float("nan")])
def test_predict_risk_rejects_invalid_spend_area(
    mock_model,
    valid_features,
    value,
):
    valid_features["featA_spend_area"] = value

    with pytest.raises(ValueError, match="featA_spend_area must be"):
        predict_v2.predict_risk(valid_features)


@pytest.mark.parametrize(
    "feature",
    sorted(predict_v2.CATEGORICAL_FEATURES - {"featA_spend_area"}),
)
@pytest.mark.parametrize("value", ["", " \t"])
def test_predict_risk_rejects_blank_unrelated_categories(
    mock_model,
    valid_features,
    feature,
    value,
):
    valid_features[feature] = value

    with pytest.raises(ValueError, match=f"{feature} must be a non-empty string"):
        predict_v2.predict_risk(valid_features)


def test_predict_risk_rejects_missing_features(
    mock_model,
    valid_features,
):
    del valid_features["featA_elapsed_seconds"]

    with pytest.raises(
        ValueError,
        match="Missing required features: featA_elapsed_seconds",
    ):
        predict_v2.predict_risk(valid_features)


def test_predict_risk_rejects_non_mapping(mock_model):
    with pytest.raises(
        TypeError,
        match="Features must be provided as a mapping",
    ):
        predict_v2.predict_risk([1, 2, 3])


def test_predict_risk_rejects_wrong_model_schema(
    mock_model,
    valid_features,
):
    mock_model.feature_names_in_ = (
        mock_model.feature_names_in_[:-1]
    )

    with pytest.raises(
        ValueError,
        match="Model feature schema does not match",
    ):
        predict_v2.predict_risk(valid_features)


@pytest.mark.parametrize(
    "feature,value,error",
    [
        (
            "featA_flow_type",
            "",
            "must be a non-empty string",
        ),
        (
            "featB_last2_transition",
            None,
            "must be a non-empty string",
        ),
        (
            "featA_pred_hour",
            "12",
            "must be an integer",
        ),
        (
            "featA_pred_hour",
            24,
            "must be between 0 and 23",
        ),
        (
            "featA_pred_dayofweek",
            7,
            "must be between 0 and 6",
        ),
        (
            "featB_has_repeat",
            2,
            "must be 0 or 1",
        ),
        (
            "featB_cnt_record_goods_receipt",
            True,
            "must be an integer",
        ),
        (
            "featA_elapsed_seconds",
            float("nan"),
            "must be finite",
        ),
        (
            "featB_mean_step_seconds",
            float("inf"),
            "must be finite",
        ),
        (
            "featB_max_step_seconds",
            "3.0",
            "must be numeric",
        ),
    ],
)
def test_predict_risk_rejects_invalid_features(
    mock_model,
    valid_features,
    feature,
    value,
    error,
):
    valid_features[feature] = value

    with pytest.raises(ValueError, match=error):
        predict_v2.predict_risk(valid_features)


def test_predict_risk_uses_positive_class_index(
    mock_model,
    valid_features,
):
    mock_model.classes_ = [1, 0]
    mock_model.probabilities = [[0.75, 0.25]]

    result = predict_v2.predict_risk(valid_features)

    assert result["risk_score"] == pytest.approx(0.75)


def test_predict_risk_rejects_invalid_model_score(
    mock_model,
    valid_features,
):
    mock_model.probabilities = [[0.4, float("nan")]]

    with pytest.raises(
        ValueError,
        match="Model returned an invalid risk score",
    ):
        predict_v2.predict_risk(valid_features)


def test_load_model_rejects_missing_artifact(tmp_path):
    missing_path = tmp_path / "missing_model.joblib"

    with pytest.raises(
        FileNotFoundError,
        match="Model file not found",
    ):
        predict_v2.load_model(missing_path)
