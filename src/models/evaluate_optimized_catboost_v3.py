"""Complete the single outer comparison after documenting an inner-support issue.

No new search or inner fits. The initial strict selection rejected every result
solely because only one inner unseen-resource group was sufficiently supported.
The original plan/results are immutable; save an explicit training-only addendum
BEFORE fitting/evaluating the cross-fold winner once. No outer-driven retry.
"""
import argparse
import json

import catboost

import pandas as pd

from src.features.build_context_v3 import build_context_v3
from src.models import optimize_catboost_v3 as experiment


def select_training_candidate(results):
    baseline = results[0]
    eligible = []
    for candidate in results[1:]:
        fold_wins = sum(a["overall"]["average_precision"] > b["overall"]["average_precision"]
                        for a, b in zip(candidate["folds"], baseline["folds"]))
        # Low-support folds cannot certify robustness; do not silently discard
        # their measured direction either. Overall macro AP remains primary.
        unseen_no_losses = all(
            a["resources"]["resource1_unseen"]["average_precision"] is not None
            and a["resources"]["resource1_unseen"]["average_precision"] >= b["resources"]["resource1_unseen"]["average_precision"]
            for a, b in zip(candidate["folds"], baseline["folds"]))
        if candidate["mean_average_precision"] > baseline["mean_average_precision"] and fold_wins >= 2 and unseen_no_losses:
            eligible.append(candidate)
    return sorted(eligible, key=lambda row: (-row["mean_average_precision"], -row["mean_precision_top10"],
                                            row["std_average_precision"], row["name"]))[0] if eligible else None


def run(resume_fitted_candidate=False):
    addendum_file = experiment.path("_selection_addendum.json")
    results_file = experiment.path("_final_results.json")
    report_file = experiment.path("_final_report.md")
    protected_outputs = [results_file, report_file, experiment.ARTIFACTS / "candidate_validation_predictions.parquet"]
    if not resume_fitted_candidate:
        protected_outputs.extend([addendum_file, experiment.ARTIFACTS / "candidate.cbm"])
    for file in protected_outputs:
        if file.exists():
            raise FileExistsError(file)
    initial = json.loads(experiment.path("_results.json").read_text())
    assert initial["outer_evaluation"] is None and initial["final_fits"] == 0
    assert initial["new_configurations_including_baseline_and_masking"] == 8
    for name, digest in initial["plan"]["source_and_protected_file_sha256"].items():
        assert experiment.sha(experiment.ROOT / name) == digest, name
    candidate = select_training_candidate(initial["selection"]["inner_results"])
    if candidate is None:
        raise ValueError("No training-only candidate improves ranking and unseen direction")
    rule = "Higher mean AP, >=2/3 fold AP wins and no resource1-unseen AP decrease in any inner fold; rank by mean AP, P@10, lower AP SD, name. Low-support unseen folds are exploratory, not evidence of robust generalization."
    addendum = {
        "reason": "Original >=2 stable unseen-fold gate is infeasible: unseen positives per fold are 35, 13, 1; only one reaches the prespecified 20-positive support. Preserve original rejection and permit one exploratory outer evaluation using original training-only scores.",
        "selection_rule": rule,
        "selected_name": candidate["name"], "selected_configuration": candidate["configuration"],
        "selected_mask_fraction": candidate["mask_fraction"],
        "selected_mean_inner_ap": candidate["mean_average_precision"],
        "baseline_mean_inner_ap": initial["selection"]["inner_results"][0]["mean_average_precision"],
        "original_selection_sha256": experiment.sha(experiment.path("_selection.json")),
        "original_results_sha256": experiment.sha(experiment.path("_results.json")),
        "outer_validation_labels_or_features_loaded_before_addendum": False,
        "new_hyperparameter_configurations_or_inner_fits": 0,
        "protocol_deviation": True,
        "implementation_sha256": experiment.sha(__file__),
    }
    # This file is durable before ANY outer-label/features read or final fit.
    if resume_fitted_candidate:
        saved = json.loads(addendum_file.read_text())
        assert saved["selected_name"] == candidate["name"]
        assert saved["selected_configuration"] == candidate["configuration"]
        assert saved["selected_mask_fraction"] == candidate["mask_fraction"]
        addendum = saved
    else:
        experiment.save(addendum_file, addendum)
    print("TRAINING-ONLY ADDENDUM FROZEN: " + candidate["name"], flush=True)
    reference = json.loads((experiment.ROOT / "reports/v3_business_context_results.json").read_text())
    features = reference["results"]["V2"]["feature_columns"]
    train = experiment.load_training_only(experiment.ROOT / "data/processed/prefix_features_v2.parquet", features)
    assert experiment.case_hash(train) == reference["partition_hashes"]["train"]
    events = pd.read_parquet(experiment.ROOT / "data/processed/events_clean.parquet",
                             columns=["case_id", "event_order", "event_time", "resource", "cum_net_worth_eur"],
                             filters=[("event_order", "<=", 2), ("case_id", "in", train.case_id.tolist())])
    augmented = build_context_v3(train, events)
    pd.testing.assert_frame_equal(augmented[list(train)], train)
    X = experiment.native_context(train, augmented, features)
    fitted, metadata = None, None
    if resume_fitted_candidate:
        checkpoint = json.loads((experiment.ARTIFACTS / "resume_checkpoint.json").read_text())
        assert experiment.sha(experiment.ARTIFACTS / "candidate.cbm") == checkpoint["candidate_sha256"]
        assert experiment.sha(addendum_file) == checkpoint["selection_addendum_sha256"]
        assert checkpoint["candidate_validation_predictions_performed"] == 0
        fitted = catboost.CatBoostClassifier()
        fitted.load_model(str(experiment.ARTIFACTS / "candidate.cbm"))
        metadata = {"training_seconds": None,
                    "training_masking": experiment.mask_training_identities(X, candidate["mask_fraction"])[1],
                    "recording_note": "Original final fit completed once. Exact local timer was lost to the subsequent reader-index assertion; no refit for timing.",
                    "seconds_from_selection_freeze_to_model_write_including_preprocessing": checkpoint["seconds_from_selection_freeze_to_model_write_including_preprocessing"]}
    outer = experiment.outer_evaluation(candidate, train, {"events": events}, X, reference, features,
                                        selection_file=addendum_file, fitted_model=fitted, fit_metadata=metadata)
    for name, digest in initial["plan"]["source_and_protected_file_sha256"].items():
        assert experiment.sha(experiment.ROOT / name) == digest, name
    result = {**initial, "protocol_addendum": addendum, "outer_evaluation": outer,
              "final_fits": 1, "initial_results_sha256": experiment.sha(experiment.path("_results.json")),
              "engine_sha256_for_final_fit": experiment.sha(experiment.__file__)}
    result["plan"] = {**initial["plan"], "selection_rule": rule}
    result["selection"] = {**initial["selection"], "selected_name": candidate["name"],
                           "selected_configuration": candidate["configuration"],
                           "selected_mask_fraction": candidate["mask_fraction"],
                           "initial_stable_unseen_gate_passed": False,
                           "selection_amended_before_outer_access": True}
    experiment.save(results_file, result)
    experiment.write_report(result, destination=report_file)
    print(json.dumps(outer["cohorts"]["overall"], indent=2), flush=True)
    print("One outer evaluation complete; no further selection or refits.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-fitted-candidate", action="store_true")
    run(parser.parse_args().resume_fitted_candidate)
