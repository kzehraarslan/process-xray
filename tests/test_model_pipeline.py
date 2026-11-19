
import pandas as pd

from src.models.train_baseline import (
    prepare_features,
    chronological_split,
    build_models,
)


def create_test_data(n=40):
    return pd.DataFrame({
        "case_id": [f"C{i}" for i in range(n)],
        "group_id": [f"C{i}" for i in range(n)],
        "prediction_time": pd.date_range(
            "2026-01-01", periods=n, freq="h"
        ),
        "label_future_event": [i % 2 for i in range(n)],
        "featA_flow_type": [
            "2-way" if i % 2 == 0 else "3-way"
            for i in range(n)
        ],
        "featA_elapsed_seconds": [
            60 + i * 10 for i in range(n)
        ],
        "featB_repeat_count": [
            i % 3 for i in range(n)
        ],
        "future_only_value": [
            999 for _ in range(n)
        ],
    })


def test_model_inputs_exclude_metadata_and_future():
    df = create_test_data()
    X, y = prepare_features(df)

    assert all(
        column.startswith(("featA_", "featB_"))
        for column in X.columns
    )

    assert "case_id" not in X.columns
    assert "group_id" not in X.columns
    assert "prediction_time" not in X.columns
    assert "label_future_event" not in X.columns
    assert "future_only_value" not in X.columns

    assert len(X) == len(y)


def test_chronological_split_has_no_overlap():
    df = create_test_data()
    train, val, test = chronological_split(df)

    assert (
        train["prediction_time"].max()
        < val["prediction_time"].min()
    )

    assert (
        val["prediction_time"].max()
        < test["prediction_time"].min()
    )

    train_cases = set(train["case_id"])
    val_cases = set(val["case_id"])
    test_cases = set(test["case_id"])

    assert train_cases.isdisjoint(val_cases)
    assert train_cases.isdisjoint(test_cases)
    assert val_cases.isdisjoint(test_cases)


def test_model_handles_unseen_category():
    df = create_test_data()
    train, val, _ = chronological_split(df)

    X_train, y_train = prepare_features(train)
    X_val, _ = prepare_features(val)

    model = build_models(X_train)["logistic_regression"]
    model.fit(X_train, y_train)

    X_val = X_val.copy()
    X_val.loc[X_val.index[0], "featA_flow_type"] = (
        "unknown-flow"
    )

    probabilities = model.predict_proba(X_val)

    assert probabilities.shape == (len(X_val), 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
