
"""
Process X-Ray — ML Baseline V2

Target:
    Predict whether a change/cancellation event will occur
    within 60 days after the second case event.

Evaluation:
    Fixed-date chronological train/validation/test split.
    Strict label maturity checks.
    Case-level isolation.
    Model selection on validation PR-AUC only.

V1 training code and outputs are preserved.
"""

import json
from pathlib import Path

import pandas as pd
import joblib

from src.models.train_baseline import (
    load_dataset,
    prepare_features,
    build_models,
    build_dummy_baseline,
    evaluate_model,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

DATA_PATH = Path(
    "data/processed/prefix_features_v2.parquet"
)

MODEL_PATH = Path(
    "data/processed/best_baseline_model_v2.joblib"
)

METRICS_PATH = Path(
    "reports/ml_baseline_metrics_v2.json"
)

TARGET_COLUMN = "label_future_event"

LABEL_TIME_COLUMN = "label_available_time"

HORIZON_DAYS = 60

OBSERVATION_CUTOFF = pd.Timestamp(
    "2019-01-17",
    tz="UTC",
)

VALIDATION_START = pd.Timestamp(
    "2018-06-01",
    tz="UTC",
)

TEST_START = pd.Timestamp(
    "2018-10-01",
    tz="UTC",
)


# ==========================================================
# FIXED CHRONOLOGICAL SPLIT
# ==========================================================

def chronological_split_v2(df):
    """
    Split using fixed calendar boundaries.

    Training:
        Labels must mature before validation starts.

    Validation:
        Predictions begin at validation start.
        Labels must mature before test starts.

    Test:
        Predictions begin at test start.
        Labels must mature by observation cutoff.

    Strict '<' prevents labels becoming available
    at exactly the next partition's start time.
    """

    df = df.copy()

    for column in [
        "prediction_time",
        LABEL_TIME_COLUMN,
    ]:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

        df[column] = pd.to_datetime(
            df[column],
            utc=True,
            errors="coerce",
        )

        if df[column].isna().any():
            raise ValueError(
                f"Invalid timestamps in {column}"
            )

    if "group_id" not in df.columns:
        raise ValueError("Missing group_id column.")

    if df["case_id"].duplicated().any():
        raise ValueError("Duplicate case IDs found.")

    expected_horizon = pd.Timedelta(
        days=HORIZON_DAYS
    )

    actual_horizons = (
        df[LABEL_TIME_COLUMN]
        - df["prediction_time"]
    )

    if not actual_horizons.eq(
        expected_horizon
    ).all():
        raise ValueError(
            "Dataset is not using a fixed "
            "60-day label maturity window."
        )

    if not df[LABEL_TIME_COLUMN].le(
        OBSERVATION_CUTOFF
    ).all():
        raise ValueError(
            "Dataset contains labels beyond "
            "the observation cutoff."
        )

    df = df.sort_values(
        ["prediction_time", "case_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Training labels must already be available
    # when validation begins.

    train_df = df[
        df[LABEL_TIME_COLUMN] < VALIDATION_START
    ].copy()

    # Validation predictions happen after
    # VALIDATION_START, but labels must be known
    # before TEST_START.

    val_df = df[
        (df["prediction_time"] >= VALIDATION_START)
        & (df[LABEL_TIME_COLUMN] < TEST_START)
    ].copy()

    # All test prediction windows must be complete
    # by the observation cutoff.

    test_df = df[
        (df["prediction_time"] >= TEST_START)
        & (
            df[LABEL_TIME_COLUMN]
            <= OBSERVATION_CUTOFF
        )
    ].copy()

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    # ------------------------------------------------------
    # VALIDATION CHECKS
    # ------------------------------------------------------

    for name, subset in splits.items():
        if subset.empty:
            raise ValueError(
                f"{name} partition is empty."
            )

        if set(
            subset[TARGET_COLUMN].unique()
        ) != {0, 1}:
            raise ValueError(
                f"{name} must contain both classes."
            )

    if not (
        train_df[LABEL_TIME_COLUMN]
        < VALIDATION_START
    ).all():
        raise ValueError(
            "Immature training labels detected."
        )

    if not (
        val_df[LABEL_TIME_COLUMN] < TEST_START
    ).all():
        raise ValueError(
            "Immature validation labels detected."
        )

    if not (
        test_df[LABEL_TIME_COLUMN]
        <= OBSERVATION_CUTOFF
    ).all():
        raise ValueError(
            "Immature test labels detected."
        )

    groups = {
        name: set(subset["group_id"])
        for name, subset in splits.items()
    }

    if (
        groups["train"] & groups["validation"]
        or groups["train"] & groups["test"]
        or groups["validation"] & groups["test"]
    ):
        raise ValueError(
            "Group leakage detected."
        )

    # ------------------------------------------------------
    # SPLIT SUMMARY
    # ------------------------------------------------------

    print("\n=== V2 TEMPORAL SPLIT ===")

    for name, subset in splits.items():
        print(
            f"{name}: {len(subset):,} cases | "
            f"positive rate: "
            f"{subset[TARGET_COLUMN].mean():.2%}"
        )

        print(
            "Prediction range:",
            subset["prediction_time"].min(),
            "->",
            subset["prediction_time"].max(),
        )

    used = sum(
        len(subset)
        for subset in splits.values()
    )

    print("\nTotal dataset cases:", len(df))
    print("Used cases:", used)
    print("Excluded by split:", len(df) - used)

    return train_df, val_df, test_df


# ==========================================================
# MODEL TRAINING
# ==========================================================

def run_training_v2():
    print("\n=== PROCESS X-RAY BASELINE V2 ===")
    print("Prediction horizon:", HORIZON_DAYS, "days")
    print("Observation cutoff:", OBSERVATION_CUTOFF)

    df = load_dataset(DATA_PATH)

    train_df, val_df, test_df = (
        chronological_split_v2(df)
    )

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    if (
        X_train.columns.tolist()
        != X_val.columns.tolist()
        or X_train.columns.tolist()
        != X_test.columns.tolist()
    ):
        raise ValueError(
            "Feature schema mismatch."
        )

    # ------------------------------------------------------
    # REFERENCE BASELINE
    # ------------------------------------------------------

    print("\nTraining reference: dummy_prior")

    dummy_model = build_dummy_baseline(X_train)

    dummy_model.fit(X_train, y_train)

    dummy_val_metrics = evaluate_model(
        dummy_model,
        X_val,
        y_val,
    )

    print(
        "Dummy validation PR-AUC:",
        f"{dummy_val_metrics['pr_auc']:.4f}",
    )

    validation_results = {
        "dummy_prior": dummy_val_metrics,
    }

    # ------------------------------------------------------
    # CANDIDATE MODELS
    # ------------------------------------------------------

    models = build_models(X_train)

    best_name = None
    best_model = None
    best_score = -1.0

    for name, model in models.items():
        print(f"\nTraining: {name}")

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_val,
            y_val,
        )

        validation_results[name] = metrics

        print(
            "Validation PR-AUC:",
            f"{metrics['pr_auc']:.4f}",
        )

        if metrics["pr_auc"] > best_score:
            best_score = metrics["pr_auc"]
            best_name = name
            best_model = model

    if best_model is None:
        raise RuntimeError(
            "No candidate model was selected."
        )

    print("\nSelected model:", best_name)

    # ------------------------------------------------------
    # FINAL HOLDOUT TEST
    # ------------------------------------------------------

    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test,
    )

    dummy_test_metrics = evaluate_model(
        dummy_model,
        X_test,
        y_test,
    )

    print("\n=== FINAL TEST RESULTS ===")

    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    print(
        "\nDummy test PR-AUC:",
        f"{dummy_test_metrics['pr_auc']:.4f}",
    )

    # ------------------------------------------------------
    # SAVE ARTIFACTS
    # ------------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {
        "experiment": "baseline_v2_60day_fixed_split",
        "target": TARGET_COLUMN,
        "prediction_horizon_days": HORIZON_DAYS,
        "observation_cutoff": str(
            OBSERVATION_CUTOFF
        ),
        "validation_start": str(
            VALIDATION_START
        ),
        "test_start": str(
            TEST_START
        ),
        "selected_model": best_name,
        "reference_model": "dummy_prior",
        "selection_metric": "validation_pr_auc",
        "label_maturity_enforced": True,
        "train_cases": len(train_df),
        "validation_cases": len(val_df),
        "test_cases": len(test_df),
        "excluded_by_split": (
            len(df)
            - len(train_df)
            - len(val_df)
            - len(test_df)
        ),
        "train_positive_rate": float(
            y_train.mean()
        ),
        "validation_positive_rate": float(
            y_val.mean()
        ),
        "test_positive_rate": float(
            y_test.mean()
        ),
        "feature_columns": X_train.columns.tolist(),
        "validation_results": validation_results,
        "test_results": test_metrics,
        "test_dummy_reference": dummy_test_metrics,
    }

    joblib.dump(best_model, MODEL_PATH)

    with METRICS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nModel saved:", MODEL_PATH)
    print("Metrics saved:", METRICS_PATH)


if __name__ == "__main__":
    run_training_v2()
