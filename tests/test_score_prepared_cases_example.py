"""Exercise the handoff's scoring and display flow without local model assets."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from examples.score_prepared_cases_v2 import dashboard_table, load_and_score
from src.models import predict_v2


def test_example_scores_only_selected_cases_and_preserves_empty_category(
    tmp_path, monkeypatch,
):
    class Model:
        feature_names_in_ = sorted(predict_v2.ALL_FEATURES, reverse=True)
        classes_ = [0, 1]
        calls = 0

        def predict_proba(self, frame):
            self.calls += 1
            assert list(frame) == self.feature_names_in_
            assert frame["featA_spend_area"].tolist() == ["", "Hardware"]
            return np.array([[0.4, 0.6], [0.8, 0.2]])

    model = Model()
    monkeypatch.setattr(predict_v2, "load_model", lambda _: model)
    features = {name: "example" for name in predict_v2.CATEGORICAL_FEATURES}
    features.update({name: 1.25 for name in predict_v2.FLOAT_FEATURES})
    features.update({name: 0 for name in predict_v2.INTEGER_FEATURES})
    table = pd.DataFrame([
        {
            **features,
            "case_id": case_id,
            "prediction_time": pd.Timestamp("2018-10-01", tz="UTC"),
            "featA_spend_area": spend_area,
        }
        for case_id, spend_area in [("one", "Hardware"), ("two", "")]
    ])
    dataset_path = tmp_path / "prepared.parquet"
    table.to_parquet(dataset_path, index=False)

    scored = load_and_score(
        dataset_path=dataset_path,
        model_path=tmp_path / "trusted.joblib",
        case_ids=["two", "one"],
    )

    assert model.calls == 1
    assert scored["case_id"].tolist() == ["two", "one"]
    assert scored["risk_score"].tolist() == pytest.approx([0.6, 0.2])
    assert not scored["score_calibrated"].any()
    assert scored["prediction_time"].equals(
        table["prediction_time"].reset_index(drop=True)
    )


def test_display_ranking_is_deterministic_and_separate_from_model_inputs():
    scored = pd.DataFrame({
        "case_id": ["b", "a", "c"],
        "prediction_time": pd.to_datetime(["2018-10-01"] * 3, utc=True),
        "risk_score": [0.4, 0.4, 0.8],
        "prediction_horizon_days": [60] * 3,
        "model_version": [predict_v2.MODEL_VERSION] * 3,
        "score_calibrated": [False] * 3,
    })
    original = scored.copy(deep=True)

    display = dashboard_table(scored)

    assert display["case_id"].tolist() == ["c", "a", "b"]
    assert display["review_priority_rank"].tolist() == [1, 2, 3]
    assert set(display) == set(scored) | {"review_priority_rank"}
    assert not set(display) & predict_v2.ALL_FEATURES
    pd.testing.assert_frame_equal(scored, original)


def test_example_reports_missing_assets_without_traceback(tmp_path):
    example = (
        Path(__file__).resolve().parents[1]
        / "examples/score_prepared_cases_v2.py"
    )
    missing = tmp_path / "absent.parquet"

    result = subprocess.run(
        [sys.executable, "-B", str(example), "--dataset-path", str(missing)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "absent.parquet" in result.stderr
    assert "Traceback" not in result.stderr
