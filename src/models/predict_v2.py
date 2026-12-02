
"""Inference interface for the Process X-Ray V2 baseline model."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "data/processed/best_baseline_model_v2.joblib"
)

PREDICTION_HORIZON_DAYS = 60


@lru_cache(maxsize=4)
def load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load and cache a trained sklearn pipeline."""
    path = Path(model_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    model = joblib.load(path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The saved model does not support predict_proba()."
        )

    if not hasattr(model, "feature_names_in_"):
        raise TypeError(
            "The saved model does not expose feature_names_in_."
        )

    if not hasattr(model, "classes_") or 1 not in model.classes_:
        raise ValueError(
            "The saved model does not contain the positive class (1)."
        )

    return model


def predict_risk(
    features: Mapping[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """
    Predict the score for a single prepared case.

    Input:
        Mapping of model-ready features produced by the V2
        feature engineering pipeline.

    Output:
        Uncalibrated risk score for a target event occurring
        within the next 60 days.
    """
    model = load_model(model_path)

    expected_features = list(model.feature_names_in_)
    missing_features = [
        name for name in expected_features
        if name not in features
    ]

    if missing_features:
        raise ValueError(
            "Missing required features: "
            + ", ".join(missing_features)
        )

    # Preserve the exact feature order used during training.
    input_frame = pd.DataFrame(
        [{name: features[name] for name in expected_features}],
        columns=expected_features,
    )

    positive_class_index = list(model.classes_).index(1)

    score = float(
        model.predict_proba(input_frame)[0][positive_class_index]
    )

    return {
        "risk_score": score,
        "prediction_horizon_days": PREDICTION_HORIZON_DAYS,
        "model_version": "v2_random_forest",
        "score_calibrated": False,
    }
