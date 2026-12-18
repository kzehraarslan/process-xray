"""Tiny native-category and temporal isolation regression tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")
from src.models.predict_v2 import CATEGORICAL_FEATURES, FLOAT_FEATURES, INTEGER_FEATURES
from src.models.train_catboost_v2 import build_model, load_train_validation, native_features, run


@pytest.fixture
def features():
    return json.loads((Path(__file__).resolve().parents[1] / "reports/ml_baseline_metrics_v2.json").read_text())["feature_columns"]


@pytest.fixture
def table(features):
    values = {name: "known" for name in CATEGORICAL_FEATURES}
    values.update({name: 1.5 for name in FLOAT_FEATURES})
    values.update({name: 0 for name in INTEGER_FEATURES})
    rows = []
    for period, date in (("train", "2018-02-01"), ("validation", "2018-07-01"),
                         ("gap", "2018-09-01"), ("held-out", "2018-11-01")):
        for label in (0, 1):
            timestamp = pd.Timestamp(date, tz="UTC")
            rows.append({**values, "case_id": f"{period}-{label}", "group_id": f"{period}-{label}",
                         "prediction_time": timestamp, "label_available_time": timestamp + pd.Timedelta(days=60),
                         "label_future_event": label, "featA_spend_area": "" if label else "known"})
    return pd.DataFrame(rows)


def test_reader_pushes_temporal_filters_and_excludes_test_rows(tmp_path, table, features, monkeypatch):
    path = tmp_path / "prepared.parquet"
    # Invalid held-out features must never reach native input validation.
    table.loc[table.case_id.str.startswith("held-out"), "featA_pred_hour"] = 99
    table.to_parquet(path, index=False)
    original = pd.read_parquet
    calls = []
    def read(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", read)
    train, validation = load_train_validation(path, features)
    assert calls[0]["filters"]  # Filtering is passed to the Parquet reader.
    assert train.case_id.tolist() == ["train-0", "train-1"]
    assert validation.case_id.tolist() == ["validation-0", "validation-1"]
    native_features(train, features)
    native_features(validation, features)


def test_native_empty_category_preservation_and_seeded_fit(table, features):
    original = table.copy(deep=True)
    X = native_features(table, features)
    assert list(X) == features
    assert X.featA_spend_area.tolist() == table.featA_spend_area.tolist()
    pd.testing.assert_frame_equal(table, original)
    model = build_model()
    params = model.get_params()
    assert params["random_seed"] == 42 and params["thread_count"] == 1
    assert params["auto_class_weights"] == "Balanced"
    assert params["use_best_model"] is False and params["allow_writing_files"] is False
    model.set_params(iterations=3, depth=2)
    model.fit(X, table.label_future_event, cat_features=sorted(CATEGORICAL_FEATURES))
    assert model.get_cat_feature_indices() == sorted(features.index(name) for name in CATEGORICAL_FEATURES)
    scores = model.predict_proba(X)[:, 1]
    assert np.isfinite(scores).all()


def test_invalid_native_input_rejected(table, features):
    with pytest.raises(ValueError, match="Missing model features"):
        native_features(table.drop(columns=features[0]), features)
    table.loc[0, "featA_spend_area"] = " "
    with pytest.raises(ValueError, match="featA_spend_area"):
        native_features(table, features)


def test_results_cannot_overwrite_existing_files(tmp_path):
    output = tmp_path / "results.json"
    output.write_text("preserved")
    with pytest.raises(FileExistsError):
        run(output)
    assert output.read_text() == "preserved"
