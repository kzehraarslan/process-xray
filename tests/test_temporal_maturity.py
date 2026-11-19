
"""Tests for temporal label maturity in Process X-Ray."""

import pandas as pd
import pytest

from src.models.train_baseline import chronological_split


def create_dataset(n=100):
    times = pd.date_range(
        "2026-01-01",
        periods=n,
        freq="h",
        tz="UTC",
    )

    return pd.DataFrame({
        "case_id": [f"C{i}" for i in range(n)],
        "group_id": [f"C{i}" for i in range(n)],
        "prediction_time": times,
        "label_available_time": (
            times + pd.Timedelta(hours=4)
        ),
        "label_future_event": [
            i % 2 for i in range(n)
        ],
    })


def test_excludes_immature_labels():
    df = create_dataset()

    train, val, test = chronological_split(
        df,
        require_label_maturity=True,
    )

    # Initial chronological partitions: 70 / 15 / 15.
    # Four immature labels are excluded from
    # train and validation respectively.
    assert len(train) == 66
    assert len(val) == 11
    assert len(test) == 15

    assert (
        train["label_available_time"]
        < val["prediction_time"].min()
    ).all()

    assert (
        val["label_available_time"]
        < test["prediction_time"].min()
    ).all()


def test_rejects_missing_label_time_column():
    df = create_dataset()
    df = df.drop(columns=["label_available_time"])

    with pytest.raises(
        ValueError,
        match="label_available_time",
    ):
        chronological_split(
            df,
            require_label_maturity=True,
        )


def test_rejects_null_label_times():
    df = create_dataset()
    df.loc[0, "label_available_time"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Missing or invalid label availability",
    ):
        chronological_split(
            df,
            require_label_maturity=True,
        )


def test_rejects_labels_available_before_prediction():
    df = create_dataset()

    df.loc[0, "label_available_time"] = (
        df.loc[0, "prediction_time"]
        - pd.Timedelta(hours=1)
    )

    with pytest.raises(
        ValueError,
        match="precedes prediction time",
    ):
        chronological_split(
            df,
            require_label_maturity=True,
        )
