"""Read-only integration check against existing local V2 inference assets.

Run separately from the dataset-independent pytest suite:
    .venv/bin/python -B tests/smoke_test_prepared_cases_v2.py

Optional --dataset-path and --model-path arguments select trusted local assets.
For the handoff sample, add:
    --dataset-path data/samples/prefix_features_v2_demo.parquet
This script does not train models or write datasets, artifacts, or reports.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import predict_v2
from src.models.prepared_cases_v2 import PreparedCaseAdapter


def run_smoke(dataset_path: Path, model_path: Path) -> None:
    adapter = PreparedCaseAdapter(dataset_path, model_path)
    table = pd.read_parquet(dataset_path)
    model = predict_v2.load_model(model_path)
    feature_names = list(adapter.feature_names)
    assert feature_names == list(model.feature_names_in_)

    batch = adapter.predict_cases()
    assert list(batch.columns) == [
        "case_id", "prediction_time", "risk_score", "prediction_horizon_days",
        "model_version", "score_calibrated",
    ]
    assert len(batch) == len(table)
    pd.testing.assert_frame_equal(
        batch[["case_id", "prediction_time"]],
        table[["case_id", "prediction_time"]].reset_index(drop=True),
    )
    assert batch["prediction_horizon_days"].eq(60).all()
    assert batch["model_version"].eq(predict_v2.MODEL_VERSION).all()
    assert not batch["score_calibrated"].any()

    positive_index = list(model.classes_).index(1)
    direct_all = model.predict_proba(table[feature_names])[:, positive_index]
    np.testing.assert_allclose(batch["risk_score"], direct_all, rtol=1e-12, atol=1e-12)
    direct_by_id = pd.Series(direct_all, index=table["case_id"])
    batch_by_id = batch.set_index("case_id")

    affected = table.loc[table["featA_spend_area"].eq("")]
    if affected.empty:
        raise AssertionError(
            "Integration table must contain an authentic empty spend-area case."
        )

    # Check the whole affected cohort without slow per-case Pipeline calls.
    for features in affected[feature_names].to_dict("records"):
        validated = predict_v2.validate_features(features, feature_names)
        assert validated["featA_spend_area"] == ""

    affected_scores = direct_by_id.loc[affected["case_id"]].to_numpy()
    assert np.isfinite(affected_scores).all()
    assert ((affected_scores >= 0) & (affected_scores <= 1)).all()

    # Include the originally reproduced failure when that case is available.
    known_case = "2000000049_00001"
    selected_ids = []
    if affected["case_id"].eq(known_case).any():
        selected_ids.append(known_case)
    for cohort in [affected, table.loc[~table["featA_spend_area"].eq("")]]:
        if not cohort.empty:
            for position in [0, len(cohort) // 2, len(cohort) - 1]:
                selected_ids.append(cohort.iloc[position]["case_id"])
    selected_ids = list(dict.fromkeys(selected_ids))

    indexed = table.set_index("case_id", drop=False)
    direct_scores = direct_by_id.loc[selected_ids].to_numpy()

    requested_ids = list(reversed(selected_ids))
    requested_batch = adapter.predict_cases(requested_ids)
    assert requested_batch["case_id"].tolist() == requested_ids
    np.testing.assert_allclose(
        requested_batch["risk_score"], direct_by_id.loc[requested_ids],
        rtol=1e-12, atol=1e-12,
    )

    print(f"Prepared cases: {len(table):,}")
    print(f"Validated empty spend-area cases: {len(affected):,}")
    print(f"Artifact: {Path(model_path).expanduser().resolve()}")
    for case_id, direct_score in zip(selected_ids, direct_scores):
        row = indexed.loc[case_id]
        features = {name: row[name] for name in feature_names}
        public_result = predict_v2.predict_risk(features, model_path=model_path)
        result = adapter.predict_case(case_id)

        assert result["case_id"] == row["case_id"]
        assert result["prediction_time"] == row["prediction_time"]
        assert result["prediction_horizon_days"] == 60
        assert result["score_calibrated"] is False
        assert result["model_version"] == public_result["model_version"]
        for score in [
            public_result["risk_score"], result["risk_score"],
            batch_by_id.at[case_id, "risk_score"],
        ]:
            assert math.isclose(
                score, float(direct_score), rel_tol=1e-12, abs_tol=1e-12
            ), f"Pipeline inference mismatch for case {case_id}"
        print(f"{case_id}: uncalibrated score {result['risk_score']:.12f}")

    print(
        f"INTEGRATION SMOKE PASSED: all {len(batch):,} batch cases match direct "
        f"fitted Pipeline inference; {len(selected_ids)} representative cases "
        "also match individual and public inference."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=PROJECT_ROOT / "data/processed/prefix_features_v2.parquet",
    )
    parser.add_argument(
        "--model-path", type=Path, default=predict_v2.DEFAULT_MODEL_PATH
    )
    args = parser.parse_args()
    run_smoke(
        args.dataset_path.expanduser().resolve(),
        args.model_path.expanduser().resolve(),
    )


if __name__ == "__main__":
    main()
