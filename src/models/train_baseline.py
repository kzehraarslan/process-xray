
"""
Process X-Ray — ML Baseline Training

Models:
    - Logistic Regression
    - Random Forest

Reference baseline:
    - DummyClassifier (prior)

Evaluation:
    - Chronological train/validation/test split
    - Temporal label maturity checks
    - Case-level isolation
    - PR-AUC, ROC-AUC, F1, Precision@10%

Model selection uses validation PR-AUC.
Test data is evaluated only after model selection.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================================
# CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

DATA_PATH = Path("data/processed/prefix_features.parquet")
MODEL_PATH = Path("data/processed/best_baseline_model.joblib")
METRICS_PATH = Path("reports/ml_baseline_metrics.json")

TARGET_COLUMN = "label_future_event"
LABEL_TIME_COLUMN = "label_available_time"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


# ==========================================================
# DATA LOADING
# ==========================================================

def load_dataset(path=DATA_PATH):
    """Load dataset and validate its basic structure."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_parquet(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    required = {
        "case_id",
        "group_id",
        "prediction_time",
        TARGET_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df[list(required)].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only binary labels."
        )

    if df["case_id"].duplicated().any():
        raise ValueError(
            "Duplicate case IDs found. "
            "Current pipeline expects one prefix per case."
        )

    df["prediction_time"] = pd.to_datetime(
        df["prediction_time"],
        utc=True,
        errors="coerce",
    )

    if df["prediction_time"].isna().any():
        raise ValueError(
            "Invalid prediction timestamps."
        )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    print(f"Loaded cases: {len(df):,}")
    print(f"Positive rate: {df[TARGET_COLUMN].mean():.2%}")

    return df


# ==========================================================
# FEATURE SELECTION
# ==========================================================

def prepare_features(df):
    """Select model features without metadata or labels."""

    feature_columns = [
        col for col in df.columns
        if col.startswith(("featA_", "featB_"))
    ]

    if not feature_columns:
        raise ValueError(
            "No model features found."
        )

    X = df[feature_columns].copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    y = df[TARGET_COLUMN].astype(int).copy()

    print(f"Feature count: {X.shape[1]}")

    return X, y


# ==========================================================
# TEMPORAL SPLITTING
# ==========================================================

def chronological_split(
    df,
    *,
    require_label_maturity=False,
):
    """
    Chronologically split cases by prediction time.

    Strict mode requires training labels to be available
    before validation and validation labels before testing.

    Non-strict mode is retained for legacy unit tests.
    """

    df = df.copy()

    df["prediction_time"] = pd.to_datetime(
        df["prediction_time"],
        utc=True,
        errors="coerce",
    )

    if df["prediction_time"].isna().any():
        raise ValueError(
            "Invalid prediction timestamps."
        )

    if len(df) < 30:
        raise ValueError(
            "At least 30 cases are required."
        )

    if require_label_maturity:
        if LABEL_TIME_COLUMN not in df.columns:
            raise ValueError(
                "Temporal validation requires "
                "'label_available_time'."
            )

        df[LABEL_TIME_COLUMN] = pd.to_datetime(
            df[LABEL_TIME_COLUMN],
            utc=True,
            errors="coerce",
        )

        if df[LABEL_TIME_COLUMN].isna().any():
            raise ValueError(
                "Missing or invalid label availability times."
            )

        if (
            df[LABEL_TIME_COLUMN] < df["prediction_time"]
        ).any():
            raise ValueError(
                "Label availability precedes prediction time."
            )

    df = df.sort_values(
        "prediction_time",
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(df)

    train_end_idx = int(n * TRAIN_RATIO)
    val_end_idx = int(
        n * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    val_start = df.iloc[
        train_end_idx
    ]["prediction_time"]

    test_start = df.iloc[
        val_end_idx
    ]["prediction_time"]

    if val_start >= test_start:
        raise ValueError(
            "Temporal split boundaries overlap. "
            "Check timestamp distribution."
        )

    train_df = df[
        df["prediction_time"] < val_start
    ].copy()

    val_df = df[
        (df["prediction_time"] >= val_start)
        & (df["prediction_time"] < test_start)
    ].copy()

    test_df = df[
        df["prediction_time"] >= test_start
    ].copy()

    if require_label_maturity:
        old_train_count = len(train_df)
        old_val_count = len(val_df)

        train_df = train_df[
            train_df[LABEL_TIME_COLUMN] < val_start
        ].copy()

        val_df = val_df[
            val_df[LABEL_TIME_COLUMN] < test_start
        ].copy()

        print(
            "Excluded immature training labels:",
            old_train_count - len(train_df),
        )

        print(
            "Excluded immature validation labels:",
            old_val_count - len(val_df),
        )

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    for name, subset in splits.items():
        if subset.empty:
            raise ValueError(
                f"{name} partition is empty."
            )

        if set(subset[TARGET_COLUMN].unique()) != {0, 1}:
            raise ValueError(
                f"{name} partition must contain both classes."
            )

        print(
            f"{name}: {len(subset):,} cases | "
            f"positive rate: "
            f"{subset[TARGET_COLUMN].mean():.2%}"
        )

    groups = [
        set(part["group_id"])
        for part in [train_df, val_df, test_df]
    ]

    if (
        groups[0] & groups[1]
        or groups[0] & groups[2]
        or groups[1] & groups[2]
    ):
        raise ValueError(
            "Group leakage detected."
        )

    return train_df, val_df, test_df


# ==========================================================
# PREPROCESSING
# ==========================================================

def build_preprocessor(X):
    """Fit transformations using training data only."""

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numeric_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_columns,
        ))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ==========================================================
# MODEL DEFINITIONS
# ==========================================================

def build_models(X_train):
    """Create candidate ML models."""

    return {
        "logistic_regression": Pipeline([
            (
                "preprocessor",
                build_preprocessor(X_train),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "random_forest": Pipeline([
            (
                "preprocessor",
                build_preprocessor(X_train),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=18,
                    min_samples_leaf=5,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]),
    }


def build_dummy_baseline(X_train):
    """
    Reference model that predicts class prevalence.

    It does not learn useful patterns from input features.
    It is not eligible for final model selection.
    """

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(X_train),
        ),
        (
            "classifier",
            DummyClassifier(strategy="prior"),
        ),
    ])


# ==========================================================
# EVALUATION
# ==========================================================

def precision_at_top_fraction(
    y_true,
    probabilities,
    fraction=0.10,
):
    y_array = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    k = max(
        1,
        math.ceil(len(y_array) * fraction),
    )

    indices = np.argsort(
        -probabilities,
        kind="stable",
    )[:k]

    return float(y_array[indices].mean())


def evaluate_model(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "pr_auc": float(
            average_precision_score(y, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "precision_at_top_10_percent": (
            precision_at_top_fraction(
                y,
                probabilities,
            )
        ),
        "positive_rate": float(np.mean(y)),
    }


# ==========================================================
# TRAINING PIPELINE
# ==========================================================

def run_training(
    *,
    require_label_maturity=True,
):
    """Train, compare, select, and evaluate models."""

    print("\n=== PROCESS X-RAY BASELINE ===")

    if not require_label_maturity:
        print(
            "WARNING: Non-strict temporal mode. "
            "Use only for synthetic tests."
        )

    df = load_dataset()

    train_df, val_df, test_df = chronological_split(
        df,
        require_label_maturity=require_label_maturity,
    )

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    if (
        X_train.columns.tolist() != X_val.columns.tolist()
        or X_train.columns.tolist() != X_test.columns.tolist()
    ):
        raise ValueError(
            "Feature schema mismatch across partitions."
        )

    # ------------------------------------------------------
    # 1. REFERENCE BASELINE
    # ------------------------------------------------------

    print("\nTraining reference: dummy_prior")

    dummy_model = build_dummy_baseline(X_train)

    dummy_model.fit(X_train, y_train)

    dummy_val_metrics = evaluate_model(
        dummy_model,
        X_val,
        y_val,
    )

    validation_results = {
        "dummy_prior": dummy_val_metrics,
    }

    print(
        "Dummy Validation PR-AUC:",
        f"{dummy_val_metrics['pr_auc']:.4f}",
    )

    # ------------------------------------------------------
    # 2. CANDIDATE MODELS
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

    print(f"\nSelected model: {best_name}")

    # ------------------------------------------------------
    # 3. FINAL TEST EVALUATION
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

    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    print(
        "\nDummy Test PR-AUC:",
        f"{dummy_test_metrics['pr_auc']:.4f}",
    )

    print(
        "Selected Model Test PR-AUC:",
        f"{test_metrics['pr_auc']:.4f}",
    )

    # ------------------------------------------------------
    # 4. SAVE MODEL AND METRICS
    # ------------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(best_model, MODEL_PATH)

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {
        "experiment": "baseline_v3_dummy_reference",
        "target": TARGET_COLUMN,
        "selected_model": best_name,
        "reference_model": "dummy_prior",
        "selection_metric": "validation_pr_auc",
        "label_maturity_enforced": require_label_maturity,
        "train_cases": len(train_df),
        "validation_cases": len(val_df),
        "test_cases": len(test_df),
        "feature_columns": X_train.columns.tolist(),
        "validation_results": validation_results,
        "test_results": test_metrics,
        "test_dummy_reference": dummy_test_metrics,
    }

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

    print(f"\nModel saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")


if __name__ == "__main__":
    run_training()
