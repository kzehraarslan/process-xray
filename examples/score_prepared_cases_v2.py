"""Prepared cases -> batch inference -> scored DataFrame -> review queue.

Run from the repository root:
    .venv/bin/python -B examples/score_prepared_cases_v2.py

The CLI prints a dashboard-ready table; it does not write files or launch a UI.
"""

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import predict_v2
from src.models.prepared_cases_v2 import PreparedCaseAdapter


DEMO_DATASET_PATH = (
    PROJECT_ROOT / "data/samples/prefix_features_v2_demo.parquet"
)
SCORED_COLUMNS = (
    "case_id",
    "prediction_time",
    "risk_score",
    "prediction_horizon_days",
    "model_version",
    "score_calibrated",
)


def load_and_score(
    dataset_path: str | Path = DEMO_DATASET_PATH,
    model_path: str | Path = predict_v2.DEFAULT_MODEL_PATH,
    case_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load the prepared table and score all cases or the requested selection."""
    adapter = PreparedCaseAdapter(dataset_path=dataset_path, model_path=model_path)
    return adapter.predict_cases(case_ids)


def dashboard_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Project score metadata and add a review rank within the scored cohort.

    Rank 1 has the highest uncalibrated score. Equal scores are ordered by case
    ID solely for deterministic display. The rank is a display field, never a
    model input or a validated business risk category.
    """
    missing = [name for name in SCORED_COLUMNS if name not in scored.columns]
    if missing:
        raise ValueError("Missing scored columns: " + ", ".join(missing))

    display = scored.loc[:, list(SCORED_COLUMNS)].copy()
    display = display.sort_values(
        ["risk_score", "case_id"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    display.insert(0, "review_priority_rank", range(1, len(display) + 1))
    return display


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=DEMO_DATASET_PATH)
    parser.add_argument(
        "--model-path", type=Path, default=predict_v2.DEFAULT_MODEL_PATH
    )
    parser.add_argument(
        "--case-id", action="append", dest="case_ids",
        help="Select an ID; repeat to score several cases in that order.",
    )
    parser.add_argument(
        "--limit", type=int, default=10,
        help="Maximum review-queue rows to print (all selected cases are scored).",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    try:
        scored = load_and_score(args.dataset_path, args.model_path, args.case_ids)
        display = dashboard_table(scored)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"Inference error: {exc}", file=sys.stderr)
        return 2

    print(f"Scored {len(scored)} prepared cases. Scores are uncalibrated.")
    print("Review priority is a rank within this selection; it is not a risk band.")
    print(display.head(args.limit).to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
