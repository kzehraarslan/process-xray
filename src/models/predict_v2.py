
"""Validated inference interface for Process X-Ray V2."""

import math
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "data/processed/best_baseline_model_v2.joblib"
)

PREDICTION_HORIZON_DAYS = 60
MODEL_VERSION = "v2_random_forest"


CATEGORICAL_FEATURES = frozenset({
    "featA_flow_type",
    "featA_spend_area",
    "featA_first_activity",
    "featA_last_activity",
    "featB_last2_transition",
})

FLOAT_FEATURES = frozenset({
    "featA_elapsed_seconds",
    "featB_mean_step_seconds",
    "featB_max_step_seconds",
})

INTEGER_FEATURES = frozenset({
    "featA_pred_hour",
    "featA_pred_dayofweek",
    "featB_unique_activity_count",
    "featB_repeat_count",
    "featB_has_repeat",
    "featB_cnt_change_approval_for_purchase_order",
    "featB_cnt_create_purchase_order_item",
    "featB_cnt_create_purchase_requisition_item",
    "featB_cnt_delete_purchase_order_item",
    "featB_cnt_receive_order_confirmation",
    "featB_cnt_record_goods_receipt",
    "featB_cnt_record_service_entry_sheet",
    "featB_cnt_srm:_complete",
    "featB_cnt_srm:_created",
    "featB_cnt_vendor_creates_invoice",
})

ALL_FEATURES = (
    CATEGORICAL_FEATURES
    | FLOAT_FEATURES
    | INTEGER_FEATURES
)


@lru_cache(maxsize=4)
def load_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load a trusted, trained sklearn pipeline."""
    path = Path(model_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    # Only load model artifacts from trusted project sources.
    model = joblib.load(path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Model does not support predict_proba()."
        )

    if not hasattr(model, "feature_names_in_"):
        raise TypeError(
            "Model does not expose feature_names_in_."
        )

    if not hasattr(model, "classes_") or 1 not in model.classes_:
        raise ValueError(
            "Model does not contain positive class 1."
        )

    return model


def validate_features(
    features: Mapping[str, Any],
    expected_features: list[str],
) -> dict[str, Any]:
    """Validate input values and preserve training feature order."""

    if not isinstance(features, Mapping):
        raise TypeError(
            "Features must be provided as a mapping."
        )

    if set(expected_features) != ALL_FEATURES:
        raise ValueError(
            "Model feature schema does not match the V2 contract."
        )

    missing = [
        name for name in expected_features
        if name not in features
    ]

    if missing:
        raise ValueError(
            "Missing required features: " + ", ".join(missing)
        )

    validated = {}

    for name in expected_features:
        value = features[name]

        if name in CATEGORICAL_FEATURES:
            # The fitted encoder learned an exact empty spend-area category.
            if not isinstance(value, str) or (
                not value.strip()
                and not (name == "featA_spend_area" and value == "")
            ):
                raise ValueError(
                    f"{name} must be a non-empty string."
                )

            validated[name] = value

        elif name in INTEGER_FEATURES:
            if isinstance(value, bool) or not isinstance(
                value, Integral
            ):
                raise ValueError(
                    f"{name} must be an integer."
                )

            number = int(value)

            if name == "featA_pred_hour" and not 0 <= number <= 23:
                raise ValueError(
                    f"{name} must be between 0 and 23."
                )

            if name == "featA_pred_dayofweek" and not 0 <= number <= 6:
                raise ValueError(
                    f"{name} must be between 0 and 6."
                )

            if name == "featB_has_repeat" and number not in (0, 1):
                raise ValueError(
                    f"{name} must be 0 or 1."
                )

            validated[name] = number

        elif name in FLOAT_FEATURES:
            if isinstance(value, bool) or not isinstance(
                value, Real
            ):
                raise ValueError(
                    f"{name} must be numeric."
                )

            number = float(value)

            if not math.isfinite(number):
                raise ValueError(
                    f"{name} must be finite."
                )

            validated[name] = number

    return validated


def predict_risk(
    features: Mapping[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """
    Generate an uncalibrated 60-day risk score.

    Input must contain all 23 engineered V2 features.
    Additional fields are ignored.
    """
    model = load_model(model_path)

    expected_features = list(model.feature_names_in_)

    validated = validate_features(
        features,
        expected_features,
    )

    input_frame = pd.DataFrame(
        [validated],
        columns=expected_features,
    )

    positive_class_index = list(model.classes_).index(1)

    score = float(
        model.predict_proba(input_frame)[0][positive_class_index]
    )

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(
            "Model returned an invalid risk score."
        )

    return {
        "risk_score": score,
        "prediction_horizon_days": PREDICTION_HORIZON_DAYS,
        "model_version": MODEL_VERSION,
        "score_calibrated": False,
    }
