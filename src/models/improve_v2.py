"""Small diagnostic-led validation study; python -m src.models.improve_v2.

Requires requirements-catboost.txt. Reuses predicate-filtered train/validation
loading; no held-out labels, deployed artifacts, or feature engineering changes.
Only a new JSON report is saved, with exclusive creation.
"""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from src.models.train_baseline import build_models
from src.models.train_catboost_v2 import load_train_validation, native_features, CONFIG
from src.models.train_mlp_v2 import build_mlp
from src.models.train_baseline_v2 import OBSERVATION_CUTOFF, TEST_START, HORIZON_DAYS

ROOT = Path(__file__).resolve().parents[2]
ABLATIONS = {
    "RF-no-transition": ["featB_last2_transition"],
    "RF-no-activity-identities": ["featB_last2_transition", "featA_first_activity", "featA_last_activity"],
    "RF-no-calendar": ["featA_pred_hour", "featA_pred_dayofweek"],
}


def metrics(y, scores, threshold=0.5):
    y, scores = np.asarray(y), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    result = {"pr_auc": float(average_precision_score(y, scores)),
              "roc_auc": float(roc_auc_score(y, scores)),
              "precision": float(precision_score(y, scores >= threshold, zero_division=0)),
              "recall": float(recall_score(y, scores >= threshold, zero_division=0)),
              "positive_prevalence": float(y.mean())}
    for fraction, suffix in [(0.05, "top5"), (0.1, "top10")]:
        selected = y[order[:max(1, math.ceil(len(y)*fraction))]]
        result[f"precision_{suffix}"] = float(selected.mean())
        if suffix == "top10":
            result["recall_top10"] = float(selected.sum()/y.sum())
    return result


def categorical_shift(train, validation):
    a, b = train.value_counts(normalize=True), validation.value_counts(normalize=True)
    index = a.index.union(b.index)
    return float((a.reindex(index, fill_value=0)-b.reindex(index, fill_value=0)).abs().sum()/2)


def numeric_shift(train, validation):
    # All boundaries are learned from training only, including infinite tails.
    edges = np.unique(np.quantile(train, np.linspace(0, 1, 11)))
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    a = np.histogram(train, bins=edges)[0]/len(train)
    b = np.histogram(validation, bins=edges)[0]/len(validation)
    a, b = np.maximum(a, 1e-6), np.maximum(b, 1e-6)
    return {"psi": float(np.sum((b-a)*np.log(b/a))),
            "training_bin_edges": [str(x) for x in edges],
            "train_quantiles": np.quantile(train, [0, .25, .5, .75, 1]).tolist(),
            "validation_quantiles": np.quantile(validation, [0, .25, .5, .75, 1]).tolist()}


def cohort_errors(table, scores):
    data = table.copy()
    data["month"] = data.prediction_time.dt.strftime("%Y-%m")
    y = data.label_future_event
    data["FP"] = (scores >= .5) & y.eq(0)
    data["FN"] = (scores < .5) & y.eq(1)
    data["TP"] = (scores >= .5) & y.eq(1)
    result = {}
    for column in ["featB_last2_transition", "featA_flow_type", "month"]:
        grouped = data.groupby(column, observed=True).agg(
            cases=("label_future_event", "size"), positives=("label_future_event", "sum"),
            FP=("FP", "sum"), FN=("FN", "sum"), TP=("TP", "sum"))
        grouped["prevalence"] = grouped.positives/grouped.cases
        grouped["false_positive_rate"] = grouped.FP/(grouped.cases-grouped.positives).replace(0, np.nan)
        grouped["false_negative_rate"] = grouped.FN/grouped.positives.replace(0, np.nan)
        result[column] = json.loads(grouped.reset_index().to_json(orient="records"))
    return result


def post_shift_feasibility():
    return {"observation_cutoff": str(OBSERVATION_CUTOFF),
            "latest_mature_prediction": str(OBSERVATION_CUTOFF-pd.Timedelta(days=HORIZON_DAYS)),
            "existing_test_start": str(TEST_START),
            "calendar_feasible": True, "fresh_independent_post_september_holdout": False,
            "explanation": "Oct 1 through Nov 18 00:00 UTC can mature by Jan 17. All eligible post-September cases are in the existing held-out partition. Its prior repeated inspection prevents treating it as a fresh confirmatory test; this study does not read its labels. Later predictions lack a full 60-day window. New later data and a later cutoff are needed for fresh evaluation; no cutoff changes are made here."}


def run(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    baseline = json.loads((ROOT/"reports/ml_baseline_metrics_v2.json").read_text())
    features = baseline["feature_columns"]
    train, val = load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet", features)
    assert (len(train), len(val)) == (baseline["train_cases"], baseline["validation_cases"])
    X, V = native_features(train, features), native_features(val, features)
    y, z = train.label_future_event, val.label_future_event
    shifts = {}
    for column in features:
        if column in ["featA_pred_hour", "featA_pred_dayofweek"] or X[column].dtype == object:
            shifts[column] = {"total_variation": categorical_shift(X[column], V[column])}
        else:
            shifts[column] = numeric_shift(X[column], V[column])
    diagnostics = {"distribution_shift": shifts,
                   "prevalence": {"train": float(y.mean()), "validation": float(z.mean())},
                   "redundant_elapsed_features": {c: float(X[c].eq(X.featA_elapsed_seconds).mean())
                      for c in ["featB_mean_step_seconds", "featB_max_step_seconds"]},
                   "ablation_C_rationale": "Hour TV shift 0.494 observed before experiment selection, much larger than transition/flow TV. Remove hour and weekday together to test scheduling shortcuts.",
                   "cautions": ["Training errors are in-sample, not generalization estimates.",
                       "Small cohorts have unstable prevalence/error estimates; interpret cohorts >=200 cases.",
                       "Transitions encode business semantics and are not automatically leakage; activity counts can remain proxies after removal.",
                       "The fixed two-event prefix makes duration and repetition summaries structurally redundant.",
                       "Existing activity-count vocabulary was selected on the full eligible cohort, not training alone; no outcome labels were used, but future feature versions should freeze vocabulary on training.",
                       "Repeated validation-driven experimentation biases winner estimates; no statistical significance or fresh test performance is claimed."]}
    results, rf_scores = {}, None
    with threadpool_limits(limits=1):
        for name in ["Logistic Regression", "Random Forest", "MLP-A", "MLP-B", "CatBoost-balanced", "CatBoost-unweighted", *ABLATIONS]:
            columns = [c for c in features if c not in ABLATIONS.get(name, [])]
            A, B = X[columns], V[columns]
            fit_args = {}
            if name.startswith("CatBoost"):
                params = {**CONFIG, "auto_class_weights": "Balanced" if name.endswith("balanced") else "None"}
                model = catboost.CatBoostClassifier(**params)
                fit_args["cat_features"] = [c for c in columns if A[c].dtype == object]
            elif name.startswith("MLP"):
                model = build_mlp(A, (64,) if name == "MLP-A" else (64, 32))
                fit_args["classifier__sample_weight"] = compute_sample_weight("balanced", y)
            else:
                model = build_models(A)["logistic_regression" if name == "Logistic Regression" else "random_forest"]
                if name != "Logistic Regression":
                    model.set_params(classifier__n_jobs=1)
            start = perf_counter()
            model.fit(A, y, **fit_args)
            elapsed = perf_counter()-start
            scores = model.predict_proba(B)[:, list(model.classes_).index(1)]
            results[name] = {**metrics(z, scores), "training_seconds": elapsed,
                             "features_removed": ABLATIONS.get(name, []), "feature_count": len(columns)}
            if name.startswith("MLP"):
                results[name]["epochs"] = int(model.named_steps["classifier"].n_iter_)
            if name == "Random Forest":
                rf_scores = scores
                diagnostics["train_errors"] = cohort_errors(train, model.predict_proba(A)[:,1])
                diagnostics["validation_errors"] = cohort_errors(val, scores)
                diagnostics["feature_importance_caution"] = "Impurity importance is biased toward continuous/high-cardinality and correlated features. It is descriptive only."
                expanded = model.named_steps["preprocessor"].get_feature_names_out()
                diagnostics["rf_top_encoded_importances"] = sorted(zip(expanded.tolist(), model.named_steps["classifier"].feature_importances_.tolist()), key=lambda t: -t[1])[:15]
            print(name, json.dumps(results[name]), flush=True)
    report = {"python": platform.python_version(), "sklearn": sklearn.__version__, "catboost": catboost.__version__,
              "seed": 42, "threads": 1, "threshold": .5,
              "threshold_note": "Existing evaluation convention, not a risk-band recommendation; ranking metrics do not depend on it.",
              "train_cases": len(train), "validation_cases": len(val), "feature_columns": features,
              "case_id_hashes": {name: hashlib.sha256(json.dumps(d.case_id.tolist()).encode()).hexdigest() for name,d in [("train", train),("validation",val)]},
              "catboost_configuration": CONFIG, "rf_configuration": {"trees":150,"max_depth":18,"min_samples_leaf":5,"class_weight":"balanced_subsample"},
              "diagnostics": diagnostics, "post_shift_feasibility": post_shift_feasibility(),
              "held_out_labels_read": False, "results": results,
              "comparison_caution": "Fresh fits of original configurations on identical cases. No deployed artifact was fitted or replaced. Original PR-AUC values checked separately against saved reports. No multiple-testing-adjusted improvement claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"reports/v2_improvement_experiments.json")
    run(parser.parse_args().output)
