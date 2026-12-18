"""One fixed validation-only experiment; run python -m src.models.train_catboost_v2.

Install requirements-catboost.txt first. No model files are written. Parquet
predicate filtering excludes held-out rows before they enter the experiment.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.models.predict_v2 import ALL_FEATURES, CATEGORICAL_FEATURES, validate_features
from src.models.train_baseline import evaluate_model
from src.models.train_baseline_v2 import HORIZON_DAYS, VALIDATION_START, TEST_START

ROOT = Path(__file__).resolve().parents[2]
CONFIG = dict(
    iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
    loss_function="Logloss", auto_class_weights="Balanced", random_seed=42,
    task_type="CPU", thread_count=1, boosting_type="Plain", has_time=True,
    use_best_model=False, allow_writing_files=False, verbose=False,
)


def load_train_validation(path, feature_names):
    """Apply exactly the baseline train/validation predicates, never read test rows."""
    if len(feature_names) != 23 or set(feature_names) != ALL_FEATURES:
        raise ValueError("Expected the exact 23 V2 features.")
    metadata = ["case_id", "group_id", "prediction_time", "label_available_time", "label_future_event"]
    table = pd.read_parquet(
        path, engine="pyarrow", columns=metadata + feature_names,
        filters=[
            [("label_available_time", "<", VALIDATION_START.to_pydatetime())],
            [("prediction_time", ">=", VALIDATION_START.to_pydatetime()),
             ("label_available_time", "<", TEST_START.to_pydatetime())],
        ],
    ).sort_values(["prediction_time", "case_id"], kind="mergesort")
    if table.case_id.duplicated().any():
        raise ValueError("Duplicate case IDs.")
    if not (table.label_available_time - table.prediction_time).eq(pd.Timedelta(days=HORIZON_DAYS)).all():
        raise ValueError("Invalid V2 label maturity.")
    train = table.loc[table.label_available_time.lt(VALIDATION_START)].copy()
    validation = table.loc[
        table.prediction_time.ge(VALIDATION_START) & table.label_available_time.lt(TEST_START)
    ].copy()
    for subset in (train, validation):
        if subset.empty or set(subset.label_future_event.unique()) != {0, 1}:
            raise ValueError("Each partition must contain both classes.")
    if set(train.group_id) & set(validation.group_id):
        raise ValueError("Group leakage between partitions.")
    return train, validation


def native_features(table, feature_names):
    """Validate original scalars, exposing strings to CatBoost without encoding."""
    missing = set(feature_names) - set(table)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    frame = table[feature_names].copy()
    for values in frame.to_dict("records"):
        validate_features(values, feature_names)
    for name in CATEGORICAL_FEATURES:
        frame[name] = frame[name].astype(object)
    return frame


def build_model():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(**CONFIG)


def run(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite results: {output}")
    import catboost
    reference = json.loads((ROOT / "reports/ml_baseline_metrics_v2.json").read_text())
    mlp = json.loads((ROOT / "reports/mlp_experiments_v2.json").read_text())
    features = reference["feature_columns"]
    train, validation = load_train_validation(ROOT / "data/processed/prefix_features_v2.parquet", features)
    if len(train) != reference["train_cases"] or len(validation) != reference["validation_cases"]:
        raise ValueError("Partition sizes differ from the recorded baseline.")
    X_train = native_features(train, features)
    X_val = native_features(validation, features)
    model = build_model()
    start = perf_counter()
    # Fixed tree budget; no eval_set, internal split, test access, or tuning.
    model.fit(X_train, train.label_future_event, cat_features=sorted(CATEGORICAL_FEATURES))
    seconds = perf_counter() - start
    metrics = evaluate_model(model, X_val, validation.label_future_event)
    comparisons = {
        "logistic_regression": reference["validation_results"]["logistic_regression"]["pr_auc"],
        "random_forest": reference["validation_results"]["random_forest"]["pr_auc"],
        **{name: entry["validation_metrics"]["pr_auc"] for name, entry in mlp["results"].items()},
    }
    counts = train.label_future_event.value_counts()
    results = dict(
        experiment="v2_catboost_fixed_validation_only", python=platform.python_version(),
        catboost=catboost.__version__, pandas=pd.__version__,
        source="data/processed/prefix_features_v2.parquet",
        feature_columns=features, categorical_features=sorted(CATEGORICAL_FEATURES),
        train_cases=len(train), validation_cases=len(validation),
        split={key: reference[key] for key in ("validation_start", "test_start", "observation_cutoff")},
        partition_case_ids_sha256={
            name: hashlib.sha256(json.dumps(subset.case_id.tolist()).encode()).hexdigest()
            for name, subset in (("train", train), ("validation", validation))
        },
        empty_spend_area_counts={"train": int(X_train.featA_spend_area.eq("").sum()),
                                 "validation": int(X_val.featA_spend_area.eq("").sum())},
        imbalance_method="CatBoost Balanced: training-only class counts, max(class_count)/class_count",
        training_class_counts={str(k): int(v) for k, v in counts.items()},
        expected_class_weights={str(k): float(counts.max()/v) for k, v in counts.items()},
        configuration=CONFIG, fitted_parameters=model.get_all_params(),
        tree_count=model.tree_count_, training_seconds=seconds,
        timing_scope="fit including native categorical processing; excludes data loading and validation",
        classification_threshold_for_metrics=0.5,
        threshold_note="Baseline reporting convention, not a dashboard risk threshold; scores uncalibrated.",
        held_out_test_accessed=False, validation_metrics=metrics,
        reference_validation_pr_auc=comparisons,
        validation_pr_auc_difference={name: metrics["pr_auc"]-score for name, score in comparisons.items()},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
    print(json.dumps(results, indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/catboost_experiment_v2.json")
    run(parser.parse_args().output)
