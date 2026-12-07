"""Batch inference contracts checked with tiny, self-contained prepared tables."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models import predict_v2
from src.models.prepared_cases_v2 import PreparedCaseAdapter
from src.models.train_baseline import build_preprocessor


RESULT_COLUMNS = [
    "case_id", "prediction_time", "risk_score", "prediction_horizon_days",
    "model_version", "score_calibrated",
]


class CountingModel:
    def __init__(self):
        self.feature_names_in_ = list(reversed(sorted(predict_v2.ALL_FEATURES)))
        self.classes_ = [0, 1]
        self.frames = []
        self.output = None

    def predict_proba(self, frame):
        self.frames.append(frame.copy())
        if self.output is not None:
            return self.output
        scores = frame["featA_elapsed_seconds"].to_numpy() / 100
        return np.column_stack([
            scores if label == 1 else 1 - scores for label in self.classes_
        ])


@pytest.fixture
def table():
    features = {name: "example" for name in predict_v2.CATEGORICAL_FEATURES}
    features.update({name: 15.25 for name in predict_v2.FLOAT_FEATURES})
    features.update({name: 0 for name in predict_v2.INTEGER_FEATURES})
    features.update({
        "featA_pred_hour": 12,
        "featA_pred_dayofweek": 2,
        "featB_unique_activity_count": 2,
    })
    rows = [
        {
            **features,
            "case_id": case_id,
            "prediction_time": pd.Timestamp(date, tz="UTC"),
            "featA_spend_area": spend_area,
            "featA_elapsed_seconds": elapsed,
            "label_future_event": label,
            "display_note": "display only",
            "featB_unused_extra": 99,
        }
        for case_id, date, spend_area, elapsed, label in [
            ("case-A", "2018-10-01 12:00", "Hardware", 10.0, 1),
            ("case-B", "2018-10-02 12:00", "", 20.0, 0),
            ("case-C", "2018-10-03 12:00", "Hardware", 30.0, 1),
        ]
    ]
    frame = pd.DataFrame(rows, index=[8, 3, 20])
    for name in predict_v2.CATEGORICAL_FEATURES - {"featB_last2_transition"}:
        frame[name] = frame[name].astype("category")
    return frame[sorted(frame.columns)]


@pytest.fixture
def counting_model(monkeypatch):
    model = CountingModel()
    loads = []

    def load(path):
        loads.append(path)
        return model

    monkeypatch.setattr(predict_v2, "load_model", load)
    return model, loads


def test_batch_uses_one_prediction_and_exact_original_feature_frame(
    table, counting_model, monkeypatch, tmp_path,
):
    model, loads = counting_model

    def reject_individual_loop(*args, **kwargs):
        raise AssertionError("Batch scoring must not loop over predict_risk")

    monkeypatch.setattr(predict_v2, "predict_risk", reject_individual_loop)
    model_path = tmp_path / "custom-model.joblib"
    original = table.copy(deep=True)
    adapter = PreparedCaseAdapter.from_frame(table, model_path=model_path)

    result = adapter.predict_cases()

    assert loads == [model_path.resolve()]
    assert len(model.frames) == 1
    pd.testing.assert_frame_equal(
        model.frames[0].reset_index(drop=True),
        original.loc[:, model.feature_names_in_].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(table, original)
    assert model.frames[0].iloc[1]["featA_spend_area"] == ""
    assert list(result) == RESULT_COLUMNS
    assert isinstance(result.index, pd.RangeIndex)
    pd.testing.assert_frame_equal(
        result[["case_id", "prediction_time"]],
        table[["case_id", "prediction_time"]].reset_index(drop=True),
    )
    assert result.risk_score.tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert result.prediction_horizon_days.tolist() == [60, 60, 60]
    assert result.model_version.tolist() == ["v2_random_forest"] * 3
    assert not result.score_calibrated.any()

    # Reusing the adapter must not reload the artifact.
    second = adapter.predict_cases(["case-C", "case-B"])
    assert len(loads) == 1
    assert len(model.frames) == 2
    assert second.case_id.tolist() == ["case-C", "case-B"]
    assert second.risk_score.tolist() == pytest.approx([0.3, 0.2])


def test_batch_also_accepts_existing_parquet_path(table, counting_model, tmp_path):
    dataset_path = tmp_path / "prepared.parquet"
    table.to_parquet(dataset_path, index=False)
    adapter = PreparedCaseAdapter(dataset_path=dataset_path)

    result = adapter.predict_cases(["case-B", "case-A"])

    assert result.case_id.tolist() == ["case-B", "case-A"]
    assert result.risk_score.tolist() == pytest.approx([0.2, 0.1])


def test_frame_factory_owns_a_snapshot(table, counting_model):
    adapter = PreparedCaseAdapter.from_frame(table)
    table.loc[8, "featA_elapsed_seconds"] = 95.0

    assert adapter.predict_cases(["case-A"]).risk_score.iloc[0] == pytest.approx(0.1)


def test_batch_uses_positive_class_position(table, counting_model):
    model, _ = counting_model
    model.classes_ = [1, 0]

    result = PreparedCaseAdapter.from_frame(table).predict_cases()

    assert result.risk_score.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_empty_selection_returns_typed_table_without_prediction(table, counting_model):
    model, _ = counting_model
    result = PreparedCaseAdapter.from_frame(table).predict_cases([])

    assert list(result) == RESULT_COLUMNS
    assert result.empty
    assert pd.api.types.is_float_dtype(result.risk_score.dtype)
    assert pd.api.types.is_integer_dtype(result.prediction_horizon_days.dtype)
    assert pd.api.types.is_bool_dtype(result.score_calibrated.dtype)
    assert result.prediction_time.dtype == table.prediction_time.dtype
    assert model.frames == []


@pytest.mark.parametrize("case_ids", ["case-A", b"case-A", 42])
def test_invalid_batch_selection_container_is_rejected(table, counting_model, case_ids):
    model, _ = counting_model
    adapter = PreparedCaseAdapter.from_frame(table)

    with pytest.raises(TypeError, match="(?i)case"):
        adapter.predict_cases(case_ids)

    assert model.frames == []


@pytest.mark.parametrize("case_ids", [["case-A", None], ["case-A", 42], [" \t"]])
def test_invalid_batch_case_id_is_rejected(table, counting_model, case_ids):
    model, _ = counting_model
    adapter = PreparedCaseAdapter.from_frame(table)

    with pytest.raises(ValueError, match="(?i)case"):
        adapter.predict_cases(case_ids)

    assert model.frames == []


def test_duplicate_requested_ids_are_rejected_before_prediction(table, counting_model):
    model, _ = counting_model
    adapter = PreparedCaseAdapter.from_frame(table)

    with pytest.raises(ValueError, match="(?i)duplicate.*case"):
        adapter.predict_cases(["case-B", "case-B"])

    assert model.frames == []


def test_unknown_requested_id_is_rejected_before_prediction(table, counting_model):
    model, _ = counting_model
    adapter = PreparedCaseAdapter.from_frame(table)

    with pytest.raises(KeyError, match="absent-case"):
        adapter.predict_cases(["case-A", "absent-case"])

    assert model.frames == []


def test_frame_factory_rejects_duplicate_ids(table, counting_model):
    table.loc[3, "case_id"] = "case-A"

    with pytest.raises(ValueError, match="(?i)duplicate.*case"):
        PreparedCaseAdapter.from_frame(table)


@pytest.mark.parametrize("column", ["case_id", "prediction_time", "featB_cnt_srm:_created"])
def test_frame_factory_checks_required_schema(table, counting_model, column):
    with pytest.raises(ValueError, match=column):
        PreparedCaseAdapter.from_frame(table.drop(columns=column))


@pytest.mark.parametrize(
    "feature,value",
    [
        ("featA_spend_area", " \t"),
        ("featA_flow_type", ""),
        ("featA_pred_hour", 24),
        ("featA_pred_hour", 12.0),
        ("featB_repeat_count", "1"),
        ("featB_has_repeat", True),
        ("featB_mean_step_seconds", float("nan")),
        ("featB_max_step_seconds", float("inf")),
    ],
)
def test_invalid_model_input_names_case_and_feature_without_partial_scoring(
    table, counting_model, feature, value,
):
    model, _ = counting_model
    table[feature] = table[feature].astype(object)
    table.loc[3, feature] = value
    adapter = PreparedCaseAdapter.from_frame(table)

    with pytest.raises(ValueError, match=f"case-B.*{feature}"):
        adapter.predict_cases()

    assert model.frames == []


@pytest.mark.parametrize(
    "output",
    [
        [[0.9, float("nan")], [0.8, 0.2], [0.7, 0.3]],
        [[0.9, float("inf")], [0.8, 0.2], [0.7, 0.3]],
        [[1.1, -0.1], [0.8, 0.2], [0.7, 0.3]],
        [[-0.1, 1.1], [0.8, 0.2], [0.7, 0.3]],
        [[0.5, 0.5]],
        [0.5, 0.5, 0.5],
    ],
)
def test_invalid_model_scores_are_rejected(table, counting_model, output):
    model, _ = counting_model
    model.output = output

    with pytest.raises(ValueError, match="(?i)(model|score|shape)"):
        PreparedCaseAdapter.from_frame(table).predict_cases()


def test_batch_and_individual_scores_match_tiny_fitted_pipeline(tmp_path, table):
    """Exercise actual sklearn preprocessing without large local project assets."""
    feature_names = sorted(predict_v2.ALL_FEATURES, reverse=True)
    training = pd.concat([table[feature_names]] * 3, ignore_index=True)
    model = Pipeline([
        ("preprocessor", build_preprocessor(training)),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    model.fit(training, [1, 0, 1] * 3)
    path = tmp_path / "tiny-pipeline.joblib"
    joblib.dump(model, path)

    try:
        adapter = PreparedCaseAdapter.from_frame(table, model_path=path)
        batch = adapter.predict_cases(["case-C", "case-B", "case-A"])
        direct = model.predict_proba(
            table.set_index("case_id").loc[batch.case_id, feature_names]
        )[:, list(model.classes_).index(1)]
        individual = [adapter.predict_case(case_id)["risk_score"] for case_id in batch.case_id]

        np.testing.assert_allclose(batch.risk_score, direct, rtol=0, atol=1e-12)
        np.testing.assert_allclose(batch.risk_score, individual, rtol=0, atol=1e-12)
        assert batch.case_id.tolist() == ["case-C", "case-B", "case-A"]
        assert adapter.predict_cases(["case-B"]).risk_score.iloc[0] == pytest.approx(direct[1])
    finally:
        predict_v2.load_model.cache_clear()
