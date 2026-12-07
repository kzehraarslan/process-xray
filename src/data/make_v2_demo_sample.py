"""Select a reproducible, label-free demo from the existing V2 feature table.

Run from the repository root with ``python -m src.data.make_v2_demo_sample``.
This script never rebuilds features, trains a model, or writes the source table.
"""

import argparse
import hashlib
import json
import platform
from numbers import Integral
from pathlib import Path

import pandas as pd
import pyarrow

from src.models.predict_v2 import ALL_FEATURES, PROJECT_ROOT, validate_features
from src.models.train_baseline_v2 import (
    HORIZON_DAYS,
    OBSERVATION_CUTOFF,
    TEST_START,
)


DEFAULT_SOURCE = PROJECT_ROOT / "data/processed/prefix_features_v2.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/samples/prefix_features_v2_demo.parquet"
DEFAULT_METRICS = PROJECT_ROOT / "reports/ml_baseline_metrics_v2.json"
METADATA_COLUMNS = ["case_id", "prediction_time"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _test_candidates(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[
        table["prediction_time"].ge(TEST_START)
        & table["label_available_time"].le(OBSERVATION_CUTOFF)
    ].sort_values(["prediction_time", "case_id"], kind="mergesort")


def select_demo_cases(
    table: pd.DataFrame,
    feature_names: list[str],
    sample_size: int = 75,
) -> pd.DataFrame:
    """Select test cases without examining outcome labels or changing values.

    Reserve the first chronologically sorted empty-spend-area case. Select the
    remaining rows at evenly spaced integer positions in the other candidates,
    then return chronological order. Small source tables return all candidates.
    Only category dictionaries are pruned; every selected scalar is preserved.
    """
    if isinstance(sample_size, bool) or not isinstance(sample_size, Integral) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer.")
    if len(feature_names) != len(ALL_FEATURES) or set(feature_names) != ALL_FEATURES:
        raise ValueError("Feature schema does not match the 23-feature V2 contract.")
    if not table.columns.is_unique:
        raise ValueError("Prepared source table contains duplicate columns.")
    required = [*METADATA_COLUMNS, "label_available_time", *feature_names]
    missing = [name for name in required if name not in table.columns]
    if missing:
        raise ValueError("Missing required source columns: " + ", ".join(missing))
    ids = table["case_id"]
    if not ids.astype(object).map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("Source case IDs must be non-empty strings.")
    if ids.duplicated().any():
        raise ValueError("Prepared source table contains duplicate case IDs.")
    for name in ["prediction_time", "label_available_time"]:
        dtype = table[name].dtype
        if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC" or table[name].isna().any():
            raise ValueError(f"{name} must contain nonmissing UTC timestamps.")
    if not (table["label_available_time"] - table["prediction_time"]).eq(
        pd.Timedelta(days=HORIZON_DAYS)
    ).all():
        raise ValueError("Source must use the established fixed 60-day label window.")

    candidates = _test_candidates(table).reset_index(drop=True)
    if candidates.empty:
        raise ValueError("Source contains no eligible test-period cases.")
    empty_positions = candidates.index[candidates["featA_spend_area"].eq("")]
    if len(empty_positions) == 0:
        raise ValueError("No eligible test-period case has an exact empty spend area.")
    anchor = empty_positions[0]
    remaining = candidates.drop(index=anchor)
    count = min(int(sample_size), len(candidates)) - 1
    if count <= 0:
        positions = []
    elif count == 1:
        positions = [0]
    else:
        positions = [i * (len(remaining) - 1) // (count - 1) for i in range(count)]
    selected = pd.concat([candidates.loc[[anchor]], remaining.iloc[positions]])
    selected = selected.sort_values(["prediction_time", "case_id"], kind="mergesort")
    sample = selected[[*METADATA_COLUMNS, *feature_names]].reset_index(drop=True).copy()
    for case_id, features in zip(sample["case_id"], sample[feature_names].to_dict("records")):
        try:
            validate_features(features, feature_names)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid model input for source case {case_id!r}: {exc}") from exc
    for name in sample.select_dtypes(include="category"):
        sample[name] = sample[name].cat.remove_unused_categories()
    return sample


def _portable_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def write_demo_sample(
    source_path: str | Path = DEFAULT_SOURCE,
    output_path: str | Path = DEFAULT_OUTPUT,
    metadata_path: str | Path | None = None,
    metrics_path: str | Path = DEFAULT_METRICS,
    sample_size: int = 75,
) -> dict:
    """Write only the small sample and its portable provenance/checksum manifest."""
    source = Path(source_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    metadata = Path(metadata_path).expanduser().resolve() if metadata_path else output.with_suffix(".metadata.json")
    metrics = Path(metrics_path).expanduser().resolve()
    if output == metadata or output in (source, metrics) or metadata in (source, metrics):
        raise ValueError("Source, metrics, sample and metadata paths must be distinct.")
    for path in [source, metrics]:
        if not path.is_file():
            raise FileNotFoundError(f"Required source file not found: {path}")
    feature_names = json.loads(metrics.read_text(encoding="utf-8"))["feature_columns"]
    table = pd.read_parquet(source)
    sample = select_demo_cases(table, feature_names, sample_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(output, engine="pyarrow", compression="snappy", index=False, version="2.6")
    manifest = {
        "format_version": 1,
        "generator": "src/data/make_v2_demo_sample.py",
        "model_release": "ml-v2-baseline-0.1.0",
        "selection": {
            "source": "Existing full V2 prepared-feature table; features are not regenerated.",
            "test_start_inclusive": TEST_START.isoformat(),
            "observation_cutoff_inclusive": OBSERVATION_CUTOFF.isoformat(),
            "prediction_horizon_days": HORIZON_DAYS,
            "requested_rows": int(sample_size),
            "algorithm": (
                "Filter prediction_time >= test_start and label_available_time <= cutoff; "
                "require fixed 60-day maturity. Sort by prediction_time, case_id. Reserve the "
                "first exact empty-spend-area case. From the remaining N candidates choose K "
                "rows at positions floor(i*(N-1)/(K-1)), i=0..K-1 (K=1 uses position 0); "
                "combine and sort again. K=min(requested_rows,candidate_count)-1. "
                "No outcome labels or model scores influence selection."
            ),
        },
        "source": {
            "path": _portable_path(source),
            "sha256": file_sha256(source),
            "row_count": len(table),
            "test_period_row_count": len(_test_candidates(table)),
            "feature_order_source": _portable_path(metrics),
            "feature_order_source_sha256": file_sha256(metrics),
        },
        "sample": {
            "path": _portable_path(output),
            "sha256": file_sha256(output),
            "size_bytes": output.stat().st_size,
            "row_count": len(sample),
            "column_count": len(sample.columns),
            "empty_spend_area_count": int(sample["featA_spend_area"].eq("").sum()),
            "prediction_time_min": sample["prediction_time"].min().isoformat(),
            "prediction_time_max": sample["prediction_time"].max().isoformat(),
            "metadata_columns": METADATA_COLUMNS,
            "feature_columns": feature_names,
            "dtypes": {name: str(dtype) for name, dtype in sample.dtypes.items()},
            "selected_case_ids": sample["case_id"].tolist(),
            "excluded_information": "All source columns other than case_id, prediction_time and the 23 model features.",
        },
        "serialization": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "engine": "pyarrow",
            "compression": "snappy",
            "parquet_version": "2.6",
            "index": False,
            "unused_category_dictionary_entries_removed": True,
        },
    }
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-path", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata-path", type=Path)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--sample-size", type=int, default=75)
    args = parser.parse_args()
    manifest = write_demo_sample(**vars(args))
    print(json.dumps(manifest["sample"], indent=2))


if __name__ == "__main__":
    main()
