
"""
Process X-Ray — ML Baseline Training

Models:
    - Logistic Regression
    - Random Forest

Evaluation:
    - Chronological train / validation / test split
    - PR-AUC (Average Precision)
    - ROC-AUC
    - Precision, Recall, F1
    - Precision@Top10%

The test set is used only after model selection.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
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
# 1. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

DATA_PATH = Path("data/processed/prefix_features.parquet")
MODEL_PATH = Path("data/processed/best_baseline_model.joblib")
METRICS_PATH = Path("reports/ml_baseline_metrics.json")

TARGET_COLUMN = "label_future_event"

METADATA_COLUMNS = [
    "case_id",
    "group_id",
    "case_start_time",
    "prediction_time",
    "prefix_length",
]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


# ==========================================================
# 2. DATA LOADING AND VALIDATION
# ==========================================================

def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the feature dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {path}"
        )

    df = pd.read_parquet(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    required_columns = {
        TARGET_COLUMN,
        "case_id",
        "group_id",
        "prediction_time",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "Target column must contain only 0 and 1."
        )

    # The current design has exactly one prefix per case.
    if df["case_id"].duplicated().any():
        raise ValueError(
            "Duplicate case IDs found. "
            "Multi-prefix datasets require grouped splitting."
        )

    df["prediction_time"] = pd.to_datetime(
        df["prediction_time"],
        errors="coerce",
        utc=True,
    )

    if df["prediction_time"].isna().any():
        raise ValueError(
            "Invalid prediction timestamps found."
        )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    print(f"Loaded cases: {len(df):,}")
    print(f"Positive cases: {df[TARGET_COLUMN].sum():,}")
    print(f"Positive rate: {df[TARGET_COLUMN].mean():.2%}")

    return df


# ==========================================================
# 3. FEATURE SELECTION
# ==========================================================

def prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features and labels."""

    feature_columns = [
        column
        for column in df.columns
        if column.startswith(("featA_", "featB_"))
    ]

    if not feature_columns:
        raise ValueError("No model features found.")

    X = df[feature_columns].copy()
    y = df[TARGET_COLUMN].copy()

    # Prevent numerical issues during preprocessing.
    X = X.replace([np.inf, -np.inf], np.nan)

    print(f"Feature count: {X.shape[1]}")

    return X, y


# ==========================================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================================

def chronological_split(df: pd.DataFrame):
    """
    Split by prediction time, preserving timestamp groups.

    A timestamp cannot appear in multiple partitions.
    """

    df = df.sort_values(
        "prediction_time",
        kind="mergesort",
    ).reset_index(drop=True)

    if len(df) < 30:
        raise ValueError(
            "At least 30 cases are required for this split."
        )

    train_index = int(len(df) * TRAIN_RATIO)
    validation_index = int(
        len(df) * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_cutoff = df.loc[train_index, "prediction_time"]
    validation_cutoff = df.loc[
        validation_index, "prediction_time"
    ]

    train_df = df[
        df["prediction_time"] < train_cutoff
    ].copy()

    val_df = df[
        (df["prediction_time"] >= train_cutoff)
        & (df["prediction_time"] < validation_cutoff)
    ].copy()

    test_df = df[
        df["prediction_time"] >= validation_cutoff
    ].copy()

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    for name, subset in splits.items():
        if subset.empty:
            raise ValueError(
                f"{name} split is empty. Check timestamps."
            )

        if set(subset[TARGET_COLUMN].unique()) != {0, 1}:
            raise ValueError(
                f"{name} split must contain both classes."
            )

        print(
            f"{name}: {len(subset):,} cases | "
            f"positive rate: "
            f"{subset[TARGET_COLUMN].mean():.2%}"
        )

    # Ensure that cases do not overlap.
    train_groups = set(train_df["group_id"])
    val_groups = set(val_df["group_id"])
    test_groups = set(test_df["group_id"])

    if (
        train_groups & val_groups
        or train_groups & test_groups
        or val_groups & test_groups
    ):
        raise ValueError(
            "Group leakage detected between data splits."
        )

    return train_df, val_df, test_df


# ==========================================================
# 5. PREPROCESSING
# ==========================================================

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build preprocessing steps.

    All learned transformations are fitted on train only.
    """

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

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

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ==========================================================
# 6. MODEL DEFINITIONS
# ==========================================================

def build_models(X_train: pd.DataFrame) -> dict:
    """Create independent preprocessing and model pipelines."""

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


# ==========================================================
# 7. MODEL EVALUATION
# ==========================================================

def precision_at_top_fraction(
    y_true,
    probabilities,
    fraction: float = 0.10,
) -> float:
    """Precision among the highest-risk fraction of cases."""

    y_array = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    k = max(1, math.ceil(len(y_array) * fraction))

    ranked_indices = np.argsort(-probabilities)[:k]

    return float(y_array[ranked_indices].mean())


def evaluate_model(model, X, y) -> dict:
    """Calculate classification and ranking metrics."""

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
                y, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, predictions, zero_division=0
            )
        ),
        "precision_at_top_10_percent": (
            precision_at_top_fraction(
                y, probabilities, fraction=0.10
            )
        ),
        "positive_rate": float(np.mean(y)),
    }


# ==========================================================
# 8. TRAINING AND MODEL SELECTION
# ==========================================================

def run_training():
    """Train models, select on validation, test once."""

    print("\n=== PROCESS X-RAY BASELINE ===")

    df = load_dataset()

    train_df, val_df, test_df = chronological_split(df)

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    models = build_models(X_train)

    validation_results = {}

    best_name = None
    best_model = None
    best_score = -1.0

    for name, model in models.items():
        print(f"\nTraining: {name}")

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model, X_val, y_val
        )

        validation_results[name] = metrics

        print(
            f"Validation PR-AUC: "
            f"{metrics['pr_auc']:.4f}"
        )
        print(
            f"Validation Precision@Top10%: "
            f"{metrics['precision_at_top_10_percent']:.4f}"
        )

        if metrics["pr_auc"] > best_score:
            best_score = metrics["pr_auc"]
            best_name = name
            best_model = model

    # Evaluate the selected model on untouched test data.
    print(f"\nSelected model: {best_name}")

    test_metrics = evaluate_model(
        best_model, X_test, y_test
    )

    print("\n=== FINAL TEST RESULTS ===")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save model locally. This path is Git-ignored.
    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(best_model, MODEL_PATH)

    # Save experiment metadata and metrics.
    METRICS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    results = {
        "experiment": "baseline_v1",
        "target": TARGET_COLUMN,
        "selected_model": best_name,
        "selection_metric": "validation_pr_auc",
        "train_cases": len(train_df),
        "validation_cases": len(val_df),
        "test_cases": len(test_df),
        "feature_columns": X_train.columns.tolist(),
        "validation_results": validation_results,
        "test_results": test_metrics,
    }

    with open(
        METRICS_PATH, "w", encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nModel saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")


# ==========================================================
# 9. ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    run_training()
