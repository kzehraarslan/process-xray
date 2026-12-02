
"""Unit tests for the V2 inference interface."""

import pytest

from src.models import predict_v2


class FakeModel:
    """Minimal model for testing the inference contract."""

    feature_names_in_ = [
        "featA_first_activity",
        "featA_elapsed_seconds",
    ]
    classes_ = [0, 1]

    def predict_proba(self, frame):
        self.received_frame = frame.copy()
        return [[0.6, 0.4]]


def test_predict_risk_returns_expected_output(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(predict_v2, "load_model", lambda _: model)

    features = {
        "featA_elapsed_seconds": 120.0,
        "featA_first_activity": "Create Purchase Requisition Item",
        "unused_feature": "ignored",
    }

    result = predict_v2.predict_risk(features)

    assert result["risk_score"] == pytest.approx(0.4)
    assert result["prediction_horizon_days"] == 60
    assert result["model_version"] == "v2_random_forest"
    assert result["score_calibrated"] is False

    assert list(model.received_frame.columns) == (
        model.feature_names_in_
    )
    assert model.received_frame.iloc[0][
        "featA_elapsed_seconds"
    ] == 120.0


def test_predict_risk_rejects_missing_features(monkeypatch):
    monkeypatch.setattr(
        predict_v2, "load_model", lambda _: FakeModel()
    )

    with pytest.raises(
        ValueError,
        match="Missing required features: featA_elapsed_seconds",
    ):
        predict_v2.predict_risk({
            "featA_first_activity": "Create Purchase Order Item"
        })


def test_predict_risk_uses_positive_class_index(monkeypatch):
    model = FakeModel()
    model.classes_ = [1, 0]

    def reversed_probabilities(frame):
        return [[0.75, 0.25]]

    model.predict_proba = reversed_probabilities

    monkeypatch.setattr(predict_v2, "load_model", lambda _: model)

    result = predict_v2.predict_risk({
        "featA_first_activity": "Create Purchase Order Item",
        "featA_elapsed_seconds": 30.0,
    })

    assert result["risk_score"] == pytest.approx(0.75)


def test_load_model_rejects_missing_artifact(tmp_path):
    missing_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        predict_v2.load_model(missing_path)
