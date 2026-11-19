
"""
Process X-Ray — Temporal ML Smoke Test
Uses synthetic data and a temporary directory.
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

    prediction_times = pd.date_range(
        "2025-01-01",
        periods=n_cases,
        freq="h",
        tz="UTC",
    )

    # Synthetic outcomes become known 4 hours later.
    label_times = prediction_times + pd.Timedelta(hours=4)

    repeat_count = rng.integers(0, 2, size=n_cases)

    return pd.DataFrame({
        "case_id": [
            f"CASE_{i:04d}" for i in range(n_cases)
        ],
        "group_id": [
            f"CASE_{i:04d}" for i in range(n_cases)
        ],
        "prediction_time": prediction_times,
        "label_available_time": label_times,
        "label_future_event": (
            np.arange(n_cases) % 4 == 0
        ).astype(int),
        "featA_flow_type": rng.choice(
            ["2-way", "3-way", "consignment"],
            size=n_cases,
        ),
        "featA_last_activity": rng.choice(
            ["Create PO", "Record GR"],
            size=n_cases,
        ),
        "featA_elapsed_seconds": rng.integers(
            60,
            50000,
            size=n_cases,
        ),
        "featB_repeat_count": repeat_count,
        "featB_has_repeat": repeat_count,
        "featB_unique_activity_count": 2 - repeat_count,
        "featB_last2_transition": rng.choice(
            ["Create -> Record", "Create -> Create"],
            size=n_cases,
        ),
    })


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

            # Strict temporal checking is enabled.
            train_baseline.run_training(
                require_label_maturity=True
            )
        finally:
            os.chdir(original_directory)

        model_path = (
            data_dir / "best_baseline_model.joblib"
        )

        metrics_path = (
            temp_path
            / "reports"
            / "ml_baseline_metrics.json"
        )

        assert model_path.exists()
        assert metrics_path.exists()

        model = joblib.load(model_path)

        results = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        assert hasattr(model, "predict_proba")
        assert results["label_maturity_enforced"] is True
        assert results["selected_model"] in {
            "logistic_regression",
            "random_forest",
        }

        assert 0 <= results["test_results"]["pr_auc"] <= 1

        print("\nSMOKE TEST PASSED!")
        print("Temporal validation and ML pipeline work.")


if __name__ == "__main__":
    main()
