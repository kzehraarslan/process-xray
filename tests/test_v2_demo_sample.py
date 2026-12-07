"""Deterministic V2 demo selection and small packaged-sample integrity checks."""

import json

import pandas as pd
import pytest

from src.data.make_v2_demo_sample import (
    DEFAULT_METRICS,
    DEFAULT_OUTPUT,
    HORIZON_DAYS,
    METADATA_COLUMNS,
    OBSERVATION_CUTOFF,
    TEST_START,
    file_sha256,
    select_demo_cases,
    write_demo_sample,
)
from src.models.predict_v2 import CATEGORICAL_FEATURES, FLOAT_FEATURES, INTEGER_FEATURES


@pytest.fixture
def feature_names():
    return json.loads(DEFAULT_METRICS.read_text())["feature_columns"]


@pytest.fixture
def source_table():
    features = {name: "Hardware" for name in CATEGORICAL_FEATURES}
    features.update({name: 12.5 for name in FLOAT_FEATURES})
    features.update({name: 0 for name in INTEGER_FEATURES})
    dates = list(pd.date_range("2018-09-29", periods=12, tz="UTC"))
    dates.append(pd.Timestamp("2018-12-01", tz="UTC"))
    rows = []
    for i, date in enumerate(dates):
        rows.append({
            **features,
            "case_id": f"case-{i:03d}",
            "prediction_time": date,
            "label_available_time": date + pd.Timedelta(days=HORIZON_DAYS),
            "label_future_event": i % 2,
            "future_amount": 999.0,
        })
    table = pd.DataFrame(rows)
    table.loc[5, "featA_spend_area"] = ""
    for name in CATEGORICAL_FEATURES - {"featB_last2_transition"}:
        table[name] = table[name].astype("category").cat.add_categories(["unused-source-category"])
    table["featA_pred_hour"] = table["featA_pred_hour"].astype("int32")
    return table


def test_selection_is_deterministic_label_independent_and_chronological(source_table, feature_names):
    sample = select_demo_cases(source_table, feature_names, sample_size=5)
    assert sample["case_id"].tolist() == ["case-002", "case-004", "case-005", "case-008", "case-011"]
    shuffled = source_table.sample(frac=1, random_state=81).copy()
    shuffled["label_future_event"] = 1 - shuffled["label_future_event"]
    shuffled["future_amount"] = -1.0
    pd.testing.assert_frame_equal(sample, select_demo_cases(shuffled, feature_names, 5))
    assert sample["prediction_time"].ge(TEST_START).all()
    assert (sample["prediction_time"] + pd.Timedelta(days=60)).le(OBSERVATION_CUTOFF).all()
    assert sample["featA_spend_area"].eq("").any()


def test_selected_feature_values_and_types_are_preserved_without_future_columns(source_table, feature_names):
    original = source_table.copy(deep=True)
    sample = select_demo_cases(source_table, feature_names, sample_size=5)
    expected = source_table.set_index("case_id").loc[sample["case_id"], ["prediction_time", *feature_names]]
    assert sample.columns.tolist() == [*METADATA_COLUMNS, *feature_names]
    assert sample.shape == (5, 25)
    for name in ["prediction_time", *feature_names]:
        actual = sample[name].reset_index(drop=True)
        comparison = expected[name].reset_index(drop=True)
        if isinstance(actual.dtype, pd.CategoricalDtype):
            pd.testing.assert_series_equal(actual.astype(object), comparison.astype(object))
            assert "unused-source-category" not in actual.cat.categories
        else:
            pd.testing.assert_series_equal(actual, comparison)
    pd.testing.assert_frame_equal(source_table, original)


def test_small_sources_and_single_row_sample_keep_authentic_empty_category(source_table, feature_names):
    all_candidates = select_demo_cases(source_table, feature_names, sample_size=75)
    assert len(all_candidates) == 10
    assert all_candidates["case_id"].is_unique
    single = select_demo_cases(source_table, feature_names, sample_size=1)
    assert single["case_id"].tolist() == ["case-005"]
    assert single.iloc[0]["featA_spend_area"] == ""


@pytest.mark.parametrize("sample_size", [0, -1, 1.5, True])
def test_invalid_sample_size_is_rejected(source_table, feature_names, sample_size):
    with pytest.raises(ValueError, match="positive integer"):
        select_demo_cases(source_table, feature_names, sample_size)


def test_source_schema_and_duplicate_identifiers_are_rejected(source_table, feature_names):
    with pytest.raises(ValueError, match="23-feature"):
        select_demo_cases(source_table, feature_names[:-1])
    with pytest.raises(ValueError, match="featA_spend_area"):
        select_demo_cases(source_table.drop(columns="featA_spend_area"), feature_names)
    source_table.loc[1, "case_id"] = source_table.loc[0, "case_id"]
    with pytest.raises(ValueError, match="duplicate case IDs"):
        select_demo_cases(source_table, feature_names)


def test_sample_requires_test_period_empty_category(source_table, feature_names):
    source_table["featA_spend_area"] = "Hardware"
    source_table.loc[0, "featA_spend_area"] = ""  # Pre-test empties do not qualify.
    with pytest.raises(ValueError, match="eligible test-period case.*empty"):
        select_demo_cases(source_table, feature_names)


def test_invalid_model_value_is_reported_with_case_identifier(source_table, feature_names):
    source_table.loc[5, "featA_pred_hour"] = 24
    with pytest.raises(ValueError, match="case-005.*featA_pred_hour"):
        select_demo_cases(source_table, feature_names)


def test_source_maturity_must_match_existing_v2_definition(source_table, feature_names):
    source_table.loc[0, "label_available_time"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="60-day"):
        select_demo_cases(source_table, feature_names)


def test_writing_is_byte_reproducible_with_portable_manifest(tmp_path, source_table, feature_names):
    source = tmp_path / "source.parquet"
    output = tmp_path / "demo.parquet"
    source_table.to_parquet(source, index=False)
    manifest = write_demo_sample(source, output, sample_size=5)
    first_bytes = output.read_bytes()
    first_metadata = output.with_suffix(".metadata.json").read_bytes()
    repeated = write_demo_sample(source, output, sample_size=5)
    assert output.read_bytes() == first_bytes
    assert output.with_suffix(".metadata.json").read_bytes() == first_metadata
    assert repeated == manifest
    assert manifest["sample"]["sha256"] == file_sha256(output)
    assert manifest["source"]["sha256"] == file_sha256(source)
    assert manifest["sample"]["feature_columns"] == feature_names
    assert manifest["sample"]["row_count"] == 5
    assert manifest["source"]["test_period_row_count"] == 10
    assert str(tmp_path) not in first_metadata.decode()
    with pytest.raises(ValueError, match="distinct"):
        write_demo_sample(source, source)


def test_missing_source_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.parquet"):
        write_demo_sample(tmp_path / "missing.parquet", tmp_path / "out.parquet")


def test_packaged_sample_checksum_and_dashboard_contract(feature_names):
    """Inspect only the small delivered assets, never the local full table/model."""
    manifest = json.loads(DEFAULT_OUTPUT.with_suffix(".metadata.json").read_text())
    sample = pd.read_parquet(DEFAULT_OUTPUT)
    assert file_sha256(DEFAULT_OUTPUT) == manifest["sample"]["sha256"]
    assert DEFAULT_OUTPUT.stat().st_size == manifest["sample"]["size_bytes"]
    assert sample.shape == (75, 25)
    assert manifest["sample"]["row_count"] == len(sample)
    assert sample.columns.tolist() == [*METADATA_COLUMNS, *feature_names]
    assert sample["case_id"].is_unique
    assert sample["case_id"].tolist() == manifest["sample"]["selected_case_ids"]
    assert sample["featA_spend_area"].eq("").sum() == manifest["sample"]["empty_spend_area_count"]
    assert manifest["sample"]["empty_spend_area_count"] >= 1
    assert sample["prediction_time"].ge(TEST_START).all()
    assert (sample["prediction_time"] + pd.Timedelta(days=60)).le(OBSERVATION_CUTOFF).all()
    assert manifest["sample"]["feature_columns"] == feature_names
    assert {name: str(dtype) for name, dtype in sample.dtypes.items()} == manifest["sample"]["dtypes"]
