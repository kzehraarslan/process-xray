"""Fit exactly two V3 CatBoost groups; reuse saved V2/full-V3 comparisons.

Run python -B -m src.models.ablate_context_v3 with requirements-catboost.txt.
Raw prefix values and the existing builders remain unchanged. No models saved.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import catboost
import pandas as pd

from src.models.train_catboost_v2 import load_train_validation, native_features, CONFIG
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context
from src.models.improve_v2 import metrics

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {"V3-resource-only": ["ctxV3_resource_1", "ctxV3_resource_2"],
          "V3-amount-only": ["ctxV3_amount_1", "ctxV3_amount_2"]}


def fit_groups(train, validation, base_features):
    """One fit per declared group; all CatBoost statistics are training-only."""
    results = {}
    for name, additions in GROUPS.items():
        A, B = native_features(train, base_features), native_features(validation, base_features)
        for column in additions:
            A[column], B[column] = train[column].to_numpy(), validation[column].to_numpy()
        if len(A.columns) != 25 or list(A.columns) != base_features+additions:
            raise ValueError("Expected the unchanged 23 features plus the selected pair.")
        model = catboost.CatBoostClassifier(**CONFIG)
        start = perf_counter()
        model.fit(A, train.label_future_event, cat_features=categorical_columns(A.columns))
        elapsed = perf_counter()-start
        scores = model.predict_proba(B)[:,list(model.classes_).index(1)]
        result = {"feature_columns":list(A), "feature_count":len(A.columns),
                  "training_seconds":elapsed,
                  "validation_metrics":metrics(validation.label_future_event,scores), "cohorts":{}}
        for activity in ["Vendor creates invoice", "Record Goods Receipt"]:
            mask = validation.featB_last2_transition.eq("Create Purchase Order Item -> "+activity)
            result["cohorts"][activity] = {"cases":int(mask.sum()),
                **metrics(validation.loc[mask,"label_future_event"],scores[mask])}
        results[name] = result
        print(name,json.dumps(result["validation_metrics"]),flush=True)
    return results


def run(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    previous_path = ROOT/"reports/v3_business_context_results.json"
    previous = json.loads(previous_path.read_text())
    if previous["configuration"] != CONFIG or previous["catboost"] != catboost.__version__:
        raise ValueError("CatBoost version/configuration differs from saved comparison.")
    features = previous["results"]["V2"]["feature_columns"]
    train, val = load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet",features)
    if (len(train),len(val)) != (previous["train_cases"],previous["validation_cases"]):
        raise ValueError("Unexpected case counts.")
    events = pd.read_parquet(ROOT/"data/processed/events_clean.parquet",
        columns=["case_id","event_order","event_time","resource","cum_net_worth_eur"],
        filters=[("event_order","<=",2),("case_id","in",pd.concat([train.case_id,val.case_id]).tolist())])
    A,B = verified_context(train,val,events,previous["partition_hashes"])
    results = fit_groups(A,B,features)
    report = {"experiment":"V3 two-group ablation", "python":platform.python_version(),
              "catboost":catboost.__version__, "configuration":CONFIG,
              "train_cases":len(train), "validation_cases":len(val),
              "partition_hashes":previous["partition_hashes"],
              "saved_comparison_sha256":hashlib.sha256(previous_path.read_bytes()).hexdigest(),
              "saved_comparisons":previous["results"], "new_fits":2,"results":results,
              "held_out_test_labels_read":False,
              "safeguards":"Unchanged V2/V3 builders. Raw event-1/event-2 values preserved. Native numeric borders and category statistics trained on training only. No eval_set, early stopping, tuning, model serialization, or baseline refits.",
              "limits":"Exploratory group attribution, pending independent V3 leakage verification. Repeated validation use, a single seed and inherited trace features prevent fresh confirmatory or causal claims."}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"reports/v3_context_ablation_results.json")
    run(parser.parse_args().output)
