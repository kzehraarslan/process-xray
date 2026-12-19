"""Controlled MLP-A V3 fit: python -B -m src.models.train_mlp_context_v3.

Uses the existing pinned experiment environment. No held-out labels, trace-level
context additions, model serialization, or changes to existing experiment files.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from src.features.build_context_v3 import build_context_v3, EVENT_CONTEXT, CONTEXT_FEATURES
from src.models.train_catboost_v2 import load_train_validation
from src.models.train_mlp_v2 import build_mlp
from src.models.improve_v2 import metrics

ROOT = Path(__file__).resolve().parents[2]


def case_hashes(train, validation):
    return {name: hashlib.sha256(json.dumps(d.case_id.tolist()).encode()).hexdigest()
            for name, d in [("train", train), ("validation", validation)]}


def verified_context(train, validation, events, expected_hashes):
    """Fail closed on changed provenance/partitions; preserve every V2 scalar."""
    if EVENT_CONTEXT != {"resource": "resource", "amount": "cum_net_worth_eur"}:
        raise ValueError("Unverified V3 context provenance.")
    if case_hashes(train, validation) != expected_hashes:
        raise ValueError("Case IDs/order differ from the established V3/V2 partitions.")
    augmented = []
    for base in [train, validation]:
        frame = build_context_v3(base, events)
        pd.testing.assert_frame_equal(frame[list(base)], base)
        if set(frame)-set(base) != set(CONTEXT_FEATURES):
            raise ValueError("Unexpected context features.")
        augmented.append(frame)
    return augmented


def fit_mlp_context(X_train, y_train, X_val, y_val, max_iter=200):
    """Exactly the established MLP-A, including training-only balanced weights."""
    model = build_mlp(X_train, (64,), max_iter=max_iter)
    weights = compute_sample_weight("balanced", y_train)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(X_train, y_train, classifier__sample_weight=weights)
        elapsed = perf_counter()-start
        scores = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
    values = metrics(y_val, scores)
    values["f1"] = float(f1_score(y_val, scores >= .5, zero_division=0))
    classifier = model.named_steps["classifier"]
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    result = {"parameters": classifier.get_params(), "training_seconds_including_preprocessing": elapsed,
              "iterations": int(classifier.n_iter_), "converged": not convergence,
              "convergence_warnings": convergence,
              "other_warnings": [str(w.message) for w in caught if not issubclass(w.category, ConvergenceWarning)],
              "final_training_loss":float(classifier.loss_), "validation_metrics":values,
              "class_weights":{str(label):float(weights[np.asarray(y_train)==label][0]) for label in sorted(set(y_train))}}
    return model, result


def run(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    v2 = json.loads((ROOT/"reports/mlp_experiments_v2.json").read_text())
    context = json.loads((ROOT/"reports/v3_business_context_results.json").read_text())
    audit_path = ROOT/"reports/v3_business_context_audit.json"
    audit = json.loads(audit_path.read_text())
    if audit["accepted_features"] != CONTEXT_FEATURES:
        raise ValueError("V3 audit does not approve the expected four prefix features.")
    features = v2["feature_columns"]
    train, validation = load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet", features)
    if (len(train), len(validation)) != (v2["train_cases"], v2["validation_cases"]):
        raise ValueError("Unexpected partition sizes.")
    events = pd.read_parquet(
        ROOT/"data/processed/events_clean.parquet",
        columns=["case_id","event_order","event_time","resource","cum_net_worth_eur"],
        filters=[("event_order","<=",2), ("case_id","in",pd.concat([train.case_id,validation.case_id]).tolist())],
    )
    augmented_train, augmented_val = verified_context(train, validation, events, context["partition_hashes"])
    columns = features + CONTEXT_FEATURES
    if len(columns) != 27:
        raise ValueError("Expected exactly 27 features.")
    model, result = fit_mlp_context(augmented_train[columns], train.label_future_event,
                                    augmented_val[columns], validation.label_future_event)
    # Guard against an unnoticed configuration change after the baseline study.
    if json.loads(json.dumps(result["parameters"])) != v2["results"]["MLP-A"]["parameters"]:
        raise ValueError("MLP configuration differs from the established V2 run.")
    report = {"experiment":"MLP-A V3 event context", "python":platform.python_version(),
              "sklearn":sklearn.__version__, "train_cases":len(train), "validation_cases":len(validation),
              "partition_hashes":case_hashes(train,validation), "feature_columns":columns,
              "context_provenance":EVENT_CONTEXT, "audit_sha256":hashlib.sha256(audit_path.read_bytes()).hexdigest(),
              "held_out_test_labels_read":False, "threshold":.5, "threads":1,
              "threshold_note":"Existing F1/precision/recall reporting convention; scores uncalibrated.",
              "preprocessing":"Training-only median numeric imputation/StandardScaler and most-frequent categorical imputation/OneHotEncoder(handle_unknown=ignore). Empty strings/NONE preserved, no target encoding.",
              "comparisons":{"V2-MLP-A":v2["results"]["MLP-A"],
                             "V3-CatBoost":context["results"]["V3-event-context"]},
              "result":result,
              "limits":"Single seeded comparison on repeatedly used validation. Joint context effect, not individual attribution. Inherited V2 trace fields remain unchanged and are not independently certified as-of. Raw event provenance does not independently certify ingestion latency. No fresh post-shift/test claim."}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print(json.dumps(result,indent=2),flush=True)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"reports/mlp_context_v3_results.json")
    run(parser.parse_args().output)
