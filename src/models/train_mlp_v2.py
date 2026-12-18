"""Validation-only V2 MLP experiments: python -m src.models.train_mlp_v2.

Uses the baseline temporal split, training-only preprocessing and balanced
training sample weights. No model artifacts or held-out test scores are saved.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from src.models.train_baseline import (
    build_preprocessor, evaluate_model, load_dataset, prepare_features,
)
from src.models.train_baseline_v2 import chronological_split_v2


ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURES = {"MLP-A": (64,), "MLP-B": (64, 32)}
SEED = 42


def build_mlp(X_train, architecture, max_iter=200):
    return Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=architecture, random_state=SEED,
            early_stopping=False, max_iter=max_iter, batch_size=256,
            learning_rate_init=0.001, alpha=0.0001, tol=0.0001,
            n_iter_no_change=20,
        )),
    ])


def fit_experiment(X_train, y_train, X_val, y_val, architecture, max_iter=200):
    weights = compute_sample_weight("balanced", y_train)
    model = build_mlp(X_train, architecture, max_iter)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(X_train, y_train, classifier__sample_weight=weights)
        elapsed = perf_counter() - start
        metrics = evaluate_model(model, X_val, y_val)
    classifier = model.named_steps["classifier"]
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    return {
        "architecture": list(architecture), "seed": SEED,
        "parameters": classifier.get_params(),
        "training_seconds_including_preprocessing": elapsed,
        "iterations": int(classifier.n_iter_),
        "converged": not convergence,
        "convergence_warnings": convergence,
        "other_warnings": [str(w.message) for w in caught if not issubclass(w.category, ConvergenceWarning)],
        "final_training_loss": float(classifier.loss_),
        "validation_metrics": metrics,
        "training_weight_by_class": {
            str(label): float(weights[np.asarray(y_train) == label][0])
            for label in sorted(set(y_train))
        },
    }


def run(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite experiment results: {output}")
    data_path = ROOT / "data/processed/prefix_features_v2.parquet"
    reference = json.loads((ROOT / "reports/ml_baseline_metrics_v2.json").read_text())
    train, validation, held_out = chronological_split_v2(load_dataset(data_path))
    del held_out  # Never fit, score, or select on this partition.
    X_train, y_train = prepare_features(train)
    X_val, y_val = prepare_features(validation)
    expected = reference["feature_columns"]
    if len(expected) != 23 or list(X_train) != expected or list(X_val) != expected:
        raise ValueError("Expected the baseline's exact 23-feature schema/order.")
    if len(train) != reference["train_cases"] or len(validation) != reference["validation_cases"]:
        raise ValueError("Partition counts differ from the recorded baseline.")
    results = {
        "experiment": "v2_temporal_mlp_validation_only",
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "train_cases": len(train), "validation_cases": len(validation),
        "feature_columns": expected,
        "split": {key: reference[key] for key in ["validation_start", "test_start", "observation_cutoff"]},
        "imbalance_method": "balanced sample weights computed from training labels only",
        "early_stopping": False, "blas_threads": 1,
        "classification_threshold_for_metrics": 0.5,
        "threshold_note": "Baseline evaluation convention; not an approved dashboard risk threshold.",
        "held_out_test_evaluated": False,
        "reference_validation": {key: reference["validation_results"][key] for key in ["logistic_regression", "random_forest"]},
        "results": {},
    }
    for name, architecture in ARCHITECTURES.items():
        print(f"Training {name} {architecture}", flush=True)
        result = fit_experiment(X_train, y_train, X_val, y_val, architecture)
        results["results"][name] = result
        print(json.dumps({"model": name, **result}, indent=2), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/mlp_experiments_v2.json")
    run(parser.parse_args().output)
