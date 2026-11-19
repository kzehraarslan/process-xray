
"""
Process X-Ray — Baseline Smoke Test

Tests the complete ML training pipeline using synthetic data.
No real project data is required or modified.
"""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import train_baseline


def create_synthetic_dataset(n_cases=240):
    rng = np.random.default_rng(42)

    repeat_count = rng.integers(0, 3, size=n_cases)

    df = pd.DataFrame({
        "case_id": [
            f"CASE_{i:04d}" for i in range(n_cases)
        ],
        "group_id": [
            f"CASE_{i:04d}" for i in range(n_cases)
        ],
        "prediction_time": pd.date_range(
            "2025-01-01",
            periods=n_cases,
            freq="h",
        ),
        "label_future_event": (
            np.arange(n_cases) % 4 == 0
        ).astype(int),
        "featA_flow_type": rng.choice(
            ["2-way", "3-way", "consignment"],
            size=n_cases,
        ),
        "featA_last_activity": rng.choice(
            ["Create Purchase Order Item", "Record Goods Receipt"],
            size=n_cases,
        ),
        "featA_elapsed_seconds": rng.integers(
            60, 50000, size=n_cases
        ),
        "featB_repeat_count": repeat_count,
        "featB_has_repeat": (
            repeat_count > 0
        ).astype(int),
        "featB_unique_activity_count": (
            2 - (repeat_count > 0).astype(int)
        ),
        "featB_last2_transition": rng.choice(
            ["Create -> Record", "Create -> Create"],
            size=n_cases,
        ),
    })

    return df


def main():
    original_directory = Path.cwd()

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        data_dir = temp_path / "data" / "processed"
        data_dir.mkdir(parents=True)

        dataset = create_synthetic_dataset()

        dataset.to_parquet(
            data_dir / "prefix_features.parquet",
            index=False,
        )

        print("Synthetic dataset created.")
        print(f"Cases: {len(dataset)}")

        try:
            os.chdir(temp_path)
            train_baseline.run_training()
        finally:
            os.chdir(original_directory)

        model_path = (
            temp_path / "data" / "processed"
            / "best_baseline_model.joblib"
        )
        metrics_path = (
            temp_path / "reports"
            / "ml_baseline_metrics.json"
        )

        assert model_path.exists(), "Model file not created."
        assert metrics_path.exists(), "Metrics file not created."

        model = joblib.load(model_path)
        results = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        assert hasattr(model, "predict_proba")
        assert results["selected_model"] in {
            "logistic_regression",
            "random_forest",
        }

        assert (
            0 <= results["test_results"]["pr_auc"] <= 1
        )

        print("\nSMOKE TEST PASSED!")
        print("Training, evaluation and saving work.")


if __name__ == "__main__":
    main()
