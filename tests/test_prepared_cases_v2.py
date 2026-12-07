"""Prepared-case adapter tests using small, self-contained V2 fixtures."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models import predict_v2
from src.models.prepared_cases_v2 import PreparedCaseAdapter
from src.models.train_baseline import build_preprocessor


class RecordingModel:
    def __init__(self):
        self.feature_names_in_ = list(reversed(sorted(predict_v2.ALL_FEATURES)))
        self.classes_ = [0, 1]
        self.received_frame = None

    def predict_proba(self, frame):
        self.received_frame = frame.copy()
        return np.array([[0.7, 0.3]])


@pytest.fixture
def prepared_table():
    features = {name: "example" for name in predict_v2.CATEGORICAL_FEATURES}
    features.update({name: 15.25 for name in predict_v2.FLOAT_FEATURES})
    features.update({name: 0 for name in predict_v2.INTEGER_FEATURES})
    features.update({
        "featA_pred_hour": 12,
        "featA_pred_dayofweek": 2,
        "featB_unique_activity_count": 2,
    })
    table = pd.DataFrame([
        {
            **features,
            "case_id": "case-001",
            "prediction_time": pd.Timestamp("2018-10-01 12:30", tz="UTC"),
            "label_future_event": 1,
            "group_id": "case-001",
            "featB_extra_unused": 99,
        },
        {
            **features,
            "featA_spend_area": "",
            "case_id": "case-002",
            "prediction_time": pd.Timestamp("2018-10-02 12:30", tz="UTC"),
            "label_future_event": 0,
            "group_id": "case-002",
            "featB_extra_unused": 100,
        },
    ])
    # Reproduce the real table's categorical storage without imposing its order.
    for name in predict_v2.CATEGORICAL_FEATURES - {"featB_last2_transition"}:
        table[name] = table[name].astype("category")
    return table[sorted(table.columns)]


@pytest.fixture
def dataset_path(tmp_path, prepared_table):
    path = tmp_path / "prepared.parquet"
    prepared_table.to_parquet(path, index=False)
    return path


@pytest.fixture
def recording_model(monkeypatch):
    model = RecordingModel()
    monkeypatch.setattr(predict_v2, "load_model", lambda _: model)
    return model


def test_predicts_selected_case_with_original_metadata_and_exact_features(
    tmp_path, dataset_path, prepared_table, recording_model, monkeypatch,
):
    received = {}
    original_predict = predict_v2.predict_risk

    def record_predict(features, model_path):
        received["features"] = features.copy()
        received["model_path"] = model_path
        return original_predict(features, model_path=model_path)

    monkeypatch.setattr(predict_v2, "predict_risk", record_predict)
    model_path = tmp_path / "custom-model.joblib"
    adapter = PreparedCaseAdapter(dataset_path=dataset_path, model_path=model_path)

    result = adapter.predict_case("case-001")

    assert result == {
        "case_id": "case-001",
        "prediction_time": prepared_table.loc[0, "prediction_time"],
        "risk_score": pytest.approx(0.3),
        "prediction_horizon_days": 60,
        "model_version": "v2_random_forest",
        "score_calibrated": False,
    }
    assert isinstance(result["prediction_time"], pd.Timestamp)
    assert str(result["prediction_time"].tz) == "UTC"
    assert adapter.case_ids == ("case-001", "case-002")
    assert adapter.feature_names == tuple(recording_model.feature_names_in_)
    assert tuple(received["features"]) == adapter.feature_names
    assert received["features"] == prepared_table.loc[
        0, list(adapter.feature_names)
    ].to_dict()
    assert received["model_path"] == model_path.resolve()
    assert list(recording_model.received_frame) == list(adapter.feature_names)


def test_empty_spend_area_is_preserved_in_model_input(dataset_path, recording_model):
    adapter = PreparedCaseAdapter(dataset_path=dataset_path)

    result = adapter.predict_case("case-002")

    assert result["case_id"] == "case-002"
    assert result["score_calibrated"] is False
    assert recording_model.received_frame.loc[0, "featA_spend_area"] == ""


def test_missing_dataset_has_clear_error(tmp_path, recording_model):
    with pytest.raises(FileNotFoundError, match="missing.parquet"):
        PreparedCaseAdapter(dataset_path=tmp_path / "missing.parquet")


def test_missing_model_has_clear_error(dataset_path, tmp_path):
    with pytest.raises(FileNotFoundError, match="missing-model.joblib"):
        PreparedCaseAdapter(
            dataset_path=dataset_path,
            model_path=tmp_path / "missing-model.joblib",
        )


def test_missing_feature_has_clear_error(dataset_path, prepared_table, recording_model):
    prepared_table.drop(columns="featB_cnt_srm:_complete").to_parquet(
        dataset_path, index=False,
    )

    with pytest.raises(ValueError, match="featB_cnt_srm:_complete"):
        PreparedCaseAdapter(dataset_path=dataset_path)


@pytest.mark.parametrize("column", ["case_id", "prediction_time"])
def test_missing_metadata_has_clear_error(
    column, dataset_path, prepared_table, recording_model,
):
    prepared_table.drop(columns=column).to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match=column):
        PreparedCaseAdapter(dataset_path=dataset_path)


@pytest.mark.parametrize("schema_error", ["missing", "unexpected", "duplicate"])
def test_model_must_expose_exact_v2_schema(
    schema_error, dataset_path, recording_model,
):
    if schema_error == "missing":
        recording_model.feature_names_in_.pop()
    elif schema_error == "unexpected":
        recording_model.feature_names_in_[-1] = "featA_unexpected"
    else:
        recording_model.feature_names_in_.append(
            recording_model.feature_names_in_[0]
        )

    with pytest.raises(ValueError, match="(?i)(schema|V2 contract)"):
        PreparedCaseAdapter(dataset_path=dataset_path)


def test_duplicate_columns_are_rejected(
    dataset_path, prepared_table, recording_model, monkeypatch,
):
    duplicated = pd.concat([prepared_table, prepared_table[["case_id"]]], axis=1)
    monkeypatch.setattr(pd, "read_parquet", lambda _: duplicated)

    with pytest.raises(ValueError, match="(?i)duplicate.*column"):
        PreparedCaseAdapter(dataset_path=dataset_path)


def test_duplicate_case_ids_are_rejected(
    dataset_path, prepared_table, recording_model,
):
    prepared_table["case_id"] = ["case-001", "case-001"]
    prepared_table.to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match="(?i)duplicate.*case"):
        PreparedCaseAdapter(dataset_path=dataset_path)


@pytest.mark.parametrize("invalid_id", [None, "", " \t", 42])
def test_missing_blank_or_nonstring_case_ids_are_rejected(
    invalid_id, dataset_path, prepared_table, recording_model,
):
    # Homogeneous integers remain valid Parquet data, but are not V2 case IDs.
    prepared_table["case_id"] = (
        [42, 43] if invalid_id == 42 else [invalid_id, "case-002"]
    )
    prepared_table.to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match="(?i)case"):
        PreparedCaseAdapter(dataset_path=dataset_path)


def test_missing_prediction_timestamp_is_rejected(
    dataset_path, prepared_table, recording_model,
):
    prepared_table.loc[0, "prediction_time"] = pd.NaT
    prepared_table.to_parquet(dataset_path, index=False)

    with pytest.raises(ValueError, match="prediction_time"):
        PreparedCaseAdapter(dataset_path=dataset_path)


def test_unknown_case_id_has_clear_error(dataset_path, recording_model):
    adapter = PreparedCaseAdapter(dataset_path=dataset_path)

    with pytest.raises(KeyError, match="absent-case"):
        adapter.predict_case("absent-case")


@pytest.mark.parametrize("case_id", [None, "", " \t", 42])
def test_invalid_requested_case_id_is_rejected(case_id, dataset_path, recording_model):
    adapter = PreparedCaseAdapter(dataset_path=dataset_path)

    with pytest.raises(ValueError, match="(?i)case"):
        adapter.predict_case(case_id)


def test_empty_category_score_matches_fitted_pipeline(tmp_path, prepared_table):
    """A tiny fitted fixture checks parity without any project model artifact."""
    feature_names = sorted(predict_v2.ALL_FEATURES, reverse=True)
    base = prepared_table.loc[0, feature_names].to_dict()
    training_frame = pd.DataFrame([
        {**base, "featA_spend_area": spend_area}
        for spend_area in ["", "", "", "Hardware", "Hardware", "Hardware"]
    ], columns=feature_names)
    model = Pipeline([
        ("preprocessor", build_preprocessor(training_frame)),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    model.fit(training_frame, [0, 0, 0, 1, 1, 1])
    model_path = tmp_path / "tiny-fitted-pipeline.joblib"
    joblib.dump(model, model_path)
    dataset_path = tmp_path / "tiny-prepared.parquet"
    prepared_table.to_parquet(dataset_path, index=False)

    adapter = PreparedCaseAdapter(dataset_path=dataset_path, model_path=model_path)
    result = adapter.predict_case("case-002")

    direct_frame = prepared_table.loc[[1], feature_names]
    positive_index = list(model.classes_).index(1)
    direct_score = model.predict_proba(direct_frame)[0, positive_index]
    changed_frame = direct_frame.astype({"featA_spend_area": object}).copy()
    changed_frame["featA_spend_area"] = "UNKNOWN"
    changed_score = model.predict_proba(changed_frame)[0, positive_index]
    assert result["risk_score"] == pytest.approx(direct_score, abs=1e-12)
    assert result["risk_score"] != pytest.approx(changed_score)
    assert result["case_id"] == "case-002"
    assert result["prediction_time"] == prepared_table.loc[1, "prediction_time"]
    assert result["score_calibrated"] is False
    predict_v2.load_model.cache_clear()
