"""Case selection and inference for an existing V2 prepared-feature table.

Create one adapter per dataset/model pair and reuse it across case selections::

    adapter = PreparedCaseAdapter(dataset_path=table_path, model_path=model_path)
    result = adapter.predict_case(case_id)
    scored = adapter.predict_cases()  # One Pipeline call for the whole table.

The result retains the table's case ID and prediction timestamp alongside the
uncalibrated inference result. Features are neither regenerated nor preprocessed.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models import predict_v2


DEFAULT_DATASET_PATH = (
    predict_v2.PROJECT_ROOT / "data/processed/prefix_features_v2.parquet"
)


class PreparedCaseAdapter:
    """Load a prepared table once and score cases by their unique string IDs.

    Paths may be configured independently. The model must be a trusted V2
    artifact. Extra table columns, including offline labels, are never sent to
    inference. ``prediction_time`` is returned as stored, without serialization
    or timezone conversion.

    Invalid table/model schemas and missing or duplicate IDs raise ValueError.
    Missing files raise FileNotFoundError; an unknown selected ID raises KeyError.
    """

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        model_path: str | Path = predict_v2.DEFAULT_MODEL_PATH,
    ):
        self.dataset_path = Path(dataset_path).expanduser().resolve()
        self.model_path = Path(model_path).expanduser().resolve()

        if not self.dataset_path.is_file():
            raise FileNotFoundError(
                f"Prepared feature table not found: {self.dataset_path}"
            )

        self._initialize(pd.read_parquet(self.dataset_path))

    @classmethod
    def from_frame(
        cls,
        table: pd.DataFrame,
        model_path: str | Path = predict_v2.DEFAULT_MODEL_PATH,
    ) -> "PreparedCaseAdapter":
        """Use an in-memory prepared table without changing its values.

        The adapter owns a copy of the required columns. The caller's frame is
        not mutated, and later changes to it do not alter the adapter's cases.
        """
        adapter = cls.__new__(cls)
        adapter.dataset_path = None
        adapter.model_path = Path(model_path).expanduser().resolve()
        adapter._initialize(table)
        return adapter

    def _initialize(self, table: pd.DataFrame) -> None:
        if not isinstance(table, pd.DataFrame):
            raise TypeError("Prepared cases must be provided as a DataFrame.")

        self._model = predict_v2.load_model(self.model_path)
        self._feature_names = tuple(self._model.feature_names_in_)

        if (
            len(self._feature_names) != len(predict_v2.ALL_FEATURES)
            or set(self._feature_names) != predict_v2.ALL_FEATURES
        ):
            raise ValueError(
                "Model feature schema does not match the V2 contract."
            )

        if not table.columns.is_unique:
            duplicates = table.columns[table.columns.duplicated()].tolist()
            raise ValueError(
                f"Duplicate columns in prepared feature table: {duplicates}"
            )

        missing_metadata = [
            name for name in ("case_id", "prediction_time")
            if name not in table.columns
        ]
        if missing_metadata:
            raise ValueError(
                "Missing required metadata columns: "
                + ", ".join(missing_metadata)
            )

        missing_features = [
            name for name in self._feature_names
            if name not in table.columns
        ]
        if missing_features:
            raise ValueError(
                "Missing required model features: "
                + ", ".join(missing_features)
            )

        case_ids = table["case_id"]
        if not case_ids.astype(object).map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(
                "Case IDs must be non-empty strings with no missing values."
            )

        duplicated = case_ids.duplicated(keep=False)
        if duplicated.any():
            examples = case_ids[duplicated].drop_duplicates().head(5).tolist()
            raise ValueError(
                f"Duplicate case IDs in prepared feature table: {examples}"
            )

        if table["prediction_time"].isna().any():
            raise ValueError("prediction_time contains missing values.")

        # Keep metadata separate from the exact feature projection used below.
        columns = ["case_id", "prediction_time", *self._feature_names]
        self._cases = table[columns].copy().set_index("case_id", drop=False)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Required engineered features in the fitted artifact's input order."""
        return self._feature_names

    @property
    def case_ids(self) -> tuple[str, ...]:
        """Available IDs in their original table order."""
        return tuple(self._cases.index)

    def predict_case(self, case_id: str) -> dict[str, Any]:
        """Score one prepared case, preserving its metadata and feature values."""
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case_id must be a non-empty string.")

        if case_id not in self._cases.index:
            raise KeyError(f"Unknown case_id: {case_id!r}")

        features = self._cases.loc[
            case_id, list(self._feature_names)
        ].to_dict()
        result = predict_v2.predict_risk(features, model_path=self.model_path)

        return {
            "case_id": self._cases.at[case_id, "case_id"],
            "prediction_time": self._cases.at[case_id, "prediction_time"],
            **result,
        }

    def predict_cases(
        self,
        case_ids: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Score all cases or a unique selection with one Pipeline call.

        Results follow the table order, or the requested ID order when supplied.
        Every selected input is checked using the individual inference contract
        before prediction. No partial results are returned for invalid inputs.
        Empty selections return an empty result with the same columns.
        """
        if case_ids is None:
            selected = self._cases
        else:
            if isinstance(case_ids, (str, bytes)):
                raise TypeError("case_ids must be an iterable of case ID strings.")
            try:
                requested = list(case_ids)
            except TypeError as exc:
                raise TypeError(
                    "case_ids must be an iterable of case ID strings."
                ) from exc

            for case_id in requested:
                if not isinstance(case_id, str) or not case_id.strip():
                    raise ValueError("Every case_id must be a non-empty string.")

            if len(requested) != len(set(requested)):
                raise ValueError("Duplicate case IDs in the requested selection.")

            unknown = [key for key in requested if key not in self._cases.index]
            if unknown:
                raise KeyError(f"Unknown case IDs: {unknown[:5]!r}")

            selected = self._cases.loc[requested]

        result = selected[["case_id", "prediction_time"]].reset_index(drop=True)
        feature_names = list(self._feature_names)
        feature_frame = selected[feature_names]
        for case_id, features in zip(
            selected.index, feature_frame.to_dict("records")
        ):
            try:
                predict_v2.validate_features(features, feature_names)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid model input for case_id {case_id!r}: {exc}"
                ) from exc

        scores = np.empty(0, dtype=float)
        if not selected.empty:
            # Feed the original values/dtypes in training order. Validation does
            # not replace inputs; all fitted preprocessing stays in the Pipeline.
            probabilities = np.asarray(self._model.predict_proba(feature_frame))
            expected_shape = (len(selected), len(self._model.classes_))
            if probabilities.shape != expected_shape:
                raise ValueError("Model returned an invalid prediction shape.")

            positive_index = list(self._model.classes_).index(1)
            scores = probabilities[:, positive_index].astype(float)
            if not (
                np.isfinite(scores).all()
                and ((scores >= 0.0) & (scores <= 1.0)).all()
            ):
                raise ValueError("Model returned invalid risk scores.")

        result["risk_score"] = scores
        result["prediction_horizon_days"] = predict_v2.PREDICTION_HORIZON_DAYS
        result["model_version"] = predict_v2.MODEL_VERSION
        result["score_calibrated"] = False
        return result
