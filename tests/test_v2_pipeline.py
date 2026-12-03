
import pandas as pd
import pytest

from src.features.build_prefixes_v2 import build_prefix_dataset_v2
from src.models.train_baseline_v2 import chronological_split_v2


def make_events():
    prefix = [
        ("Create Purchase Order Item", "2018-01-01 09:00"),
        ("Record Goods Receipt", "2018-01-02 09:00"),
    ]

    scenarios = {
        "positive": prefix + [
            ("Change Price", "2018-01-10 09:00")
        ],
        "negative": prefix,
        "late_target": prefix + [
            ("Change Quantity", "2018-04-10 09:00")
        ],
        "boundary_60d": prefix + [
            ("Change Quantity", "2018-03-03 09:00")
        ],
        "same_timestamp": prefix + [
            ("Cancel Goods Receipt", "2018-01-02 09:00")
        ],
        "earlier_timestamp": prefix + [
            ("Cancel Invoice Receipt", "2018-01-01 11:00")
        ],
        "target_in_prefix": [
            ("Change Price", "2018-01-01 09:00"),
            ("Record Goods Receipt", "2018-01-02 09:00"),
        ],
        "beyond_cutoff": [
            ("Create Purchase Order Item", "2018-11-30 09:00"),
            ("Record Goods Receipt", "2018-12-01 09:00"),
        ],
        "suspect_case": prefix,
    }

    rows = []

    for case_id, events in scenarios.items():
        for order, (activity, timestamp) in enumerate(events, 1):
            rows.append({
                "case_id": case_id,
                "event_order": order,
                "event_time": pd.Timestamp(timestamp, tz="UTC"),
                "activity": activity,
                "time_suspect": (
                    case_id == "suspect_case" and order == 2
                ),
            })

    return pd.DataFrame(rows)


def test_v2_labels_and_exclusions():
    features, stats = build_prefix_dataset_v2(make_events())

    labels = features.set_index("case_id")[
        "label_future_event"
    ].to_dict()

    assert labels == {
        "positive": 1,
        "negative": 0,
        "late_target": 0,
        "boundary_60d": 1,
    }

    assert stats["dislanan_hedef_zaman_belirsizligi"] == 2
    assert stats["dislanan_onceden_hedef_olmus"] == 1
    assert stats["dislanan_sagdan_sansurlu_pencere_disi"] == 1
    assert stats["dislanan_time_suspect_vaka"] == 1

    assert (
        features["label_available_time"]
        - features["prediction_time"]
    ).eq(pd.Timedelta(days=60)).all()

    assert features["case_id"].is_unique
    assert features["group_id"].equals(features["case_id"])


def make_split_dataset():
    rows = []

    dates = {
        "train": "2018-02-01",
        "validation": "2018-07-01",
        "test": "2018-11-01",
    }

    for period, date in dates.items():
        for label in [0, 1]:
            prediction = pd.Timestamp(date, tz="UTC")
            case_id = f"{period}_{label}"

            rows.append({
                "case_id": case_id,
                "group_id": case_id,
                "prediction_time": prediction,
                "label_available_time": (
                    prediction + pd.Timedelta(days=60)
                ),
                "label_future_event": label,
            })

    return pd.DataFrame(rows)


def test_v2_temporal_split():
    df = make_split_dataset()

    train, validation, test = chronological_split_v2(df)

    assert set(train["case_id"]) == {"train_0", "train_1"}
    assert set(validation["case_id"]) == {
        "validation_0", "validation_1"
    }
    assert set(test["case_id"]) == {"test_0", "test_1"}

    assert train["label_available_time"].lt(
        pd.Timestamp("2018-06-01", tz="UTC")
    ).all()

    assert validation["label_available_time"].lt(
        pd.Timestamp("2018-10-01", tz="UTC")
    ).all()

    assert test["label_available_time"].le(
        pd.Timestamp("2019-01-17", tz="UTC")
    ).all()


def test_v2_rejects_incorrect_label_maturity():
    df = make_split_dataset()

    df.loc[0, "label_available_time"] = (
        df.loc[0, "prediction_time"]
        + pd.Timedelta(days=59)
    )

    with pytest.raises(ValueError, match="60-day"):
        chronological_split_v2(df)
