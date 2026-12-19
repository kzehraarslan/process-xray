"""Controlled V4 relationship ablations, unchanged CatBoost and frozen splits.

Python 3.12 + requirements-catboost.txt:
  python -B -m src.models.train_relations_v4 --stage inner
  python -B -m src.models.train_relations_v4 --stage final
All new files; no test rows, trace attributes, target changes or model retuning.
"""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd

from src.features.build_context_v3 import build_context_v3
from src.features.build_relations_v4 import build_relations_v4, GROUPS, CATEGORICAL_V4, missing_resource
from src.models.optimize_catboost_v3 import (
    ROOT, case_hash, identity_status, load_training_only, native_context, score_metrics, sha, temporal_folds,
)
from src.models.train_catboost_v2 import CONFIG, load_train_validation
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context

OUT = ROOT/"data/processed/v4_relational_features"
PREFIX = ROOT/"reports/v4_relational_features"
VARIANTS = [("V4-resource", ["resource"]), ("V4-resource-transition", ["resource", "transition"]),
            ("V4-amount", ["amount"]), ("V4-all", ["resource", "transition", "amount"])]
DEFINITIONS = {
    "ctxV4_resource_relation": "same_known/different_known if both raw event resources are recorded; otherwise unobserved. Missing is null, whitespace-only/empty or literal NONE; do not treat two missing actors as same.",
    "ctxV4_transition_resource_relation": "Exact frozen activity transition + ' || ' + resource_relation; no actor identifiers or string-derived roles in the new category.",
    "ctxV4_amount_delta": "Raw recorded event-2 Cumulative net worth (EUR) minus event-1 value for the same item/case, in anonymized value units; not a loss/exposure estimate.",
    "ctxV4_amount_relative_delta": "(a2-a1)/(|a1|+|a2|), with zero if both values are zero. Bounded [-1,1], no arbitrary epsilon or denominator imputation.",
}
TOL = 1e-12


def path(suffix):
    return PREFIX.with_name(PREFIX.name+suffix)


def read(file):
    return json.loads(Path(file).read_text())


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prefix_events(base):
    return pd.read_parquet(ROOT/"data/processed/events_clean.parquet",
        columns=["case_id", "event_order", "event_time", "activity", "resource", "cum_net_worth_eur"],
        filters=[("event_order", "<=", 2), ("case_id", "in", base.case_id.tolist())])


def training_data(reference):
    base = load_training_only(ROOT/"data/processed/prefix_features_v2.parquet", reference["results"]["V2"]["feature_columns"]).reset_index(drop=True)
    if case_hash(base) != reference["partition_hashes"]["train"] or len(base) != 53408 or int(base.label_future_event.sum()) != 2835:
        raise ValueError("Frozen training membership/labels changed")
    events = prefix_events(base)
    v3 = build_context_v3(base, events)
    pd.testing.assert_frame_equal(v3[list(base)], base, check_exact=True)
    return base, events, v3


def model_frame(base, v3, augmented, groups, reference):
    frame = native_context(base, v3, reference["results"]["V2"]["feature_columns"])
    if list(frame) != reference["results"]["V3-event-context"]["feature_columns"]:
        raise ValueError("Original V3 feature order differs")
    for group in groups:
        for col in GROUPS[group]:
            frame[col] = augmented[col].to_numpy()
            if col in CATEGORICAL_V4:
                frame[col] = frame[col].astype(object)
    return frame


def resource_metrics(A, B, y, scores):
    status = identity_status(A.ctxV3_resource_1, B.ctxV3_resource_1)
    return {name: score_metrics(np.asarray(y)[status == name], scores[status == name])
            for name in ("seen", "unseen", "missing") if (status == name).any()}


def fit(A, y):
    model = catboost.CatBoostClassifier(**CONFIG)
    cats = categorical_columns(A.columns)+[c for c in A if c in CATEGORICAL_V4]
    start = perf_counter()
    model.fit(A, y, cat_features=cats)
    return model, perf_counter()-start


def summarize(name, groups, folds, columns):
    aps = [f["overall"]["average_precision"] for f in folds]
    stable = [f["resource1"]["unseen"] for f in folds
              if "unseen" in f["resource1"] and not f["resource1"]["unseen"]["unstable"]]
    return {"name": name, "groups": groups, "feature_columns": columns, "feature_count": len(columns),
            "folds": folds, "mean_ap": float(np.mean(aps)), "sd_ap": float(np.std(aps)),
            "minimum_fold_ap": float(min(aps)),
            "mean_p10": float(np.mean([f["overall"]["precision_top10"] for f in folds])),
            "supported_unseen_folds": len(stable),
            "supported_unseen_ap": float(np.mean([f["average_precision"] for f in stable])) if stable else None,
            "fit_seconds": float(sum(f["fit_seconds"] for f in folds))}


def select_representation(baseline, candidates):
    """Joint guard first; one explicitly exploratory AP winner if none passes."""
    eligible = []
    for candidate in candidates:
        candidate["ap_fold_wins_vs_v3"] = sum(a["overall"]["average_precision"] > b["overall"]["average_precision"]+TOL
            for a, b in zip(candidate["folds"], baseline["folds"]))
        support = candidate["supported_unseen_folds"] >= 1 and baseline["supported_unseen_folds"] >= 1
        support = support and candidate["supported_unseen_ap"] >= baseline["supported_unseen_ap"]-TOL
        candidate["joint_guard_passed"] = bool(candidate["mean_ap"] > baseline["mean_ap"]+TOL
            and candidate["mean_p10"] >= baseline["mean_p10"]-TOL and candidate["ap_fold_wins_vs_v3"] >= 2 and support)
        if candidate["joint_guard_passed"]:
            eligible.append(candidate)
    # Always freeze ONE justified V4 for the requested outer comparison; a failed
    # guard cannot be relabeled robust just because it is the exploratory choice.
    pool = eligible or candidates
    return sorted(pool, key=lambda c: (-c["mean_ap"], -c["mean_p10"], c["sd_ap"], c["feature_count"], c["name"]))[0]


def audit_features(v3, augmented, X):
    columns = [c for names in GROUPS.values() for c in names]
    for col in columns:
        if augmented[col].nunique(dropna=False) < 2:
            raise ValueError("Proposed feature is constant: "+col)
        for old in list(X)+[c for c in columns if c < col]:
            source = augmented[old] if old in columns else X[old]
            if augmented[col].astype(object).equals(source.astype(object)):
                raise ValueError(f"Duplicate feature: {col} equals {old}")
    m1, m2 = missing_resource(v3.ctxV3_resource_1), missing_resource(v3.ctxV3_resource_2)
    missing_pattern = np.select([m1&m2, m1, m2], ["both_missing", "first_missing", "second_missing"], default="both_recorded")
    tab = pd.DataFrame({"transition": v3.featB_last2_transition.astype(object), "missing_pattern": missing_pattern,
                        "relation": augmented.ctxV4_resource_relation})
    states = tab.groupby("transition", observed=True).missing_pattern.nunique()
    if not states.eq(1).all():
        raise ValueError("Missingness no longer duplicates transition; reconsider the fixed feature plan")
    delta = augmented.ctxV4_amount_delta.to_numpy()
    return {"training_cases": len(v3), "resource_relation_counts": augmented.ctxV4_resource_relation.value_counts().to_dict(),
            "missing_pattern_counts": pd.Series(missing_pattern).value_counts().to_dict(),
            "activity_transitions": int(len(states)), "transitions_with_variable_missing_pattern": int(states.gt(1).sum()),
            "transitions_with_variable_resource_relation": int(tab.groupby("transition").relation.nunique().gt(1).sum()),
            "amount_equal_cases": int((delta == 0).sum()), "amount_changed_cases": int((delta != 0).sum()),
            "nonzero_abs_delta_quantiles_0_25_50_75_100": np.quantile(np.abs(delta[delta != 0]), [0,.25,.5,.75,1]).tolist(),
            "new_feature_cardinalities": {c: int(augmented[c].nunique()) for c in columns},
            "literal_duplicates_with_existing_features": [],
            "excluded_proposals": ["Resource missing flags/patterns: deterministic functions of activity transition in all 30 training transitions.",
                "New elapsed/mean/max gap: already identical existing columns for the two-event prefix.",
                "Log of original amount levels: monotone transform of existing numeric inputs, no new ordering for tree splits.",
                "User: duplicate of resource in prior verified prefix audit; no new actor role inferred.",
                "Vendor/company/document/item attributes: retrospective trace snapshots, not independently certified as-of event 2.",
                "Actor-pair identities/ID parsing: memorization risk and no role provenance."]}


def protected_hashes():
    names = ["data/processed/prefix_features_v2.parquet", "data/processed/events_clean.parquet",
        "data/processed/best_baseline_model_v2.joblib", "data/processed/v3_paired_validation_predictions.parquet",
        "data/processed/v3_catboost_optimization/inner_predictions.parquet", "reports/v3_business_context_results.json",
        "reports/v3_catboost_optimization_plan.json", "reports/v3_catboost_optimization_selection.json",
        "src/data/prepare_events.py", "src/features/build_context_v3.py", "src/features/build_prefixes_v2.py",
        "src/models/train_catboost_v2.py", "src/models/train_baseline_v2.py", "src/models/optimize_catboost_v3.py"]
    return {name: sha(ROOT/name) for name in names}


def unchanged(hashes):
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError("Existing input changed: "+name)


def inner():
    if OUT.exists() or any(path(s).exists() for s in ("_plan.json", "_selection.json", "_results.json", "_report.md")):
        raise FileExistsError("V4 outputs already exist; refusing overwrite")
    reference = read(ROOT/"reports/v3_business_context_results.json")
    prior = read(ROOT/"reports/v3_catboost_optimization_selection.json")
    prior_plan = read(ROOT/"reports/v3_catboost_optimization_plan.json")
    baseline_reference = next(c for c in prior["inner_results"] if c["name"] == "baseline")
    if CONFIG != reference["configuration"] or CONFIG != baseline_reference["configuration"] or catboost.__version__ != reference["catboost"]:
        raise ValueError("Frozen CatBoost configuration/runtime differs")
    for name, digest in prior_plan["source_and_protected_file_sha256"].items():
        if sha(ROOT/name) != digest:
            raise ValueError("Frozen input differs: "+name)
    base, events, v3 = training_data(reference)
    X = native_context(base, v3, reference["results"]["V2"]["feature_columns"])
    augmented = build_relations_v4(v3, events)
    audit = audit_features(v3, augmented, X)
    folds = temporal_folds(base)
    if [meta for _, _, meta in folds] != prior_plan["folds"]:
        raise ValueError("Original inner chronological folds differ")
    plan = {"configuration": CONFIG, "variants": [{"name": name, "groups": groups} for name, groups in VARIANTS],
            "original_v3_features": list(X), "new_feature_definitions": DEFINITIONS, "group_columns": GROUPS,
            "folds": [meta for _, _, meta in folds], "training_feature_audit": audit,
            "selection_rule": "First consider V4 variants with higher macro AP, >=2/3 AP fold wins, no macro P@10 loss and no AP loss on supported unseen folds versus V3. Rank passing variants by mean AP, P@10, lower AP SD, fewer features, name. If none passes, freeze the same-ranked best V4 for one explicitly exploratory outer comparison; do not claim robustness or replace V3.",
            "unseen_support": ">=200 cases and >=20 positives/negatives; known feasible support only fold 1 (35 positives), others 13 and 1 descriptive only.",
            "preprocessing": "All additions are deterministic within-case relations from raw events 1/2; no learned encodings outside each fit. Native CatBoost category statistics, numeric borders and Balanced class weights fitted on fit partition only; chronological has_time ordering preserved.",
            "amount_semantics": {"source_column": "cum_net_worth_eur", "original_event_key": "Cumulative net worth (EUR)",
                "documentation": "https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/",
                "justification": "Official description says event values use zero-preserving linear anonymization, preserving addition up to small rounding errors. Within-case same-column differences and symmetric ratios compare recorded values; no real monetary exposure or compliance violation is inferred."},
            "input_sha256": protected_hashes(), "training_case_id_sha256": case_hash(base),
            "code_sha256": {"training": sha(__file__), "builder": sha(ROOT/"src/features/build_relations_v4.py")},
            "main_validation_accessed_for_selection": False,
            "runtime": {"python": platform.python_version(), "catboost": catboost.__version__, "pandas": pd.__version__}}
    save(path("_plan.json"), plan)
    OUT.mkdir()
    cache = pd.read_parquet(ROOT/"data/processed/v3_catboost_optimization/inner_predictions.parquet", filters=[("configuration", "==", "baseline")])
    baseline_folds = []
    for i, (fit_index, val, metadata) in enumerate(folds, 1):
        rows = cache.loc[cache.fold.eq(i)]
        y = base.label_future_event.iloc[val].to_numpy()
        if rows.case_id.tolist() != base.case_id.iloc[val].tolist() or not np.array_equal(rows.training_label, y):
            raise ValueError("Cached V3 baseline does not align")
        measured = score_metrics(y, rows.score.to_numpy())
        if not np.isclose(measured["average_precision"], baseline_reference["folds"][i-1]["overall"]["average_precision"], atol=TOL, rtol=0):
            raise ValueError("V3 inner AP does not reproduce")
        baseline_folds.append({"fold": i, "overall": measured,
            "resource1": resource_metrics(X.iloc[fit_index], X.iloc[val], y, rows.score.to_numpy()), "fit_seconds": 0.})
    baseline = summarize("V3", [], baseline_folds, list(X))
    results = []
    for name, groups in VARIANTS:
        A = model_frame(base, v3, augmented, groups, reference)
        records = []
        for i, (fit_index, val, meta) in enumerate(folds, 1):
            model, seconds = fit(A.iloc[fit_index], base.label_future_event.iloc[fit_index])
            y = base.label_future_event.iloc[val].to_numpy()
            scores = model.predict_proba(A.iloc[val])[:, list(model.classes_).index(1)]
            record = {"fold": i, "overall": score_metrics(y, scores), "fit_seconds": seconds,
                "resource1": resource_metrics(X.iloc[fit_index], X.iloc[val], y, scores),
                "class_weights": model.get_all_params().get("class_weights", [])}
            records.append(record)
            file = OUT/f'{name}_fold{i}_predictions.parquet'
            pd.DataFrame({"case_id": base.case_id.iloc[val].to_numpy(), "training_label": y, "score": scores}).to_parquet(file, index=False)
            record["predictions_sha256"] = sha(file)
            print(f'{name} fold {i}: AP={record["overall"]["average_precision"]:.5f}, P10={record["overall"]["precision_top10"]:.5f}, fit={seconds:.1f}s', flush=True)
        results.append(summarize(name, groups, records, list(A)))
    selected = select_representation(baseline, results)
    selection = {"plan_sha256": sha(path("_plan.json")), "baseline_inner": baseline, "ablations": results,
        "selected": {key: selected[key] for key in ("name", "groups", "feature_columns", "feature_count", "mean_ap", "mean_p10", "joint_guard_passed")},
        "main_validation_labels_or_features_loaded": False, "selection_used_original_training_only": True}
    save(path("_selection.json"), selection)
    unchanged(plan["input_sha256"])
    print("FROZEN V4 CHOICE: "+json.dumps(selection["selected"]), flush=True)


def final():
    if path("_results.json").exists() or path("_report.md").exists():
        raise FileExistsError("V4 outer evaluation already completed")
    plan, selection = read(path("_plan.json")), read(path("_selection.json"))
    if sha(path("_plan.json")) != selection["plan_sha256"]:
        raise ValueError("Plan changed after training-only selection")
    unchanged(plan["input_sha256"])
    reference = read(ROOT/"reports/v3_business_context_results.json")
    base, events, v3 = training_data(reference)
    selected = selection["selected"]
    augmented = build_relations_v4(v3, events, selected["groups"])
    A = model_frame(base, v3, augmented, selected["groups"], reference)
    if list(A) != selected["feature_columns"]:
        raise ValueError("Frozen V4 schema changed")
    artifact, checkpoint = OUT/"selected_v4.cbm", OUT/"selected_v4_fit.json"
    if checkpoint.exists():
        training = read(checkpoint)
        if sha(artifact) != training["artifact_sha256"] or training["selection_sha256"] != sha(path("_selection.json")):
            raise ValueError("Existing final fit does not match the frozen V4")
        model = catboost.CatBoostClassifier()
        model.load_model(str(artifact))
    else:
        if artifact.exists():
            raise FileExistsError("Incomplete V4 fit; refusing artifact overwrite")
        model, seconds = fit(A, base.label_future_event)
        model.save_model(str(artifact))
        training = {"fit_seconds": seconds, "artifact_sha256": sha(artifact), "selection_sha256": sha(path("_selection.json")),
                    "fitted_parameters": model.get_all_params(), "feature_columns": list(A)}
        save(checkpoint, training)
    # First access to main validation, after immutable selection and full fit.
    train, validation = load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet", reference["results"]["V2"]["feature_columns"])
    train, validation = train.reset_index(drop=True), validation.reset_index(drop=True)
    pd.testing.assert_frame_equal(base, train, check_exact=True)
    validation_events = prefix_events(validation)
    aug_train, aug_val = verified_context(train, validation, pd.concat([events, validation_events], ignore_index=True), reference["partition_hashes"])
    val4 = build_relations_v4(aug_val, validation_events, selected["groups"])
    B = model_frame(validation, aug_val, val4, selected["groups"], reference)
    if list(B) != list(A):
        raise ValueError("Outer V4 feature schema differs")
    y = validation.label_future_event.to_numpy()
    baseline = pd.read_parquet(ROOT/"data/processed/v3_paired_validation_predictions.parquet", columns=["case_id", "prediction_time", "validation_label", "score_v3"])
    if baseline.case_id.tolist() != validation.case_id.tolist() or not np.array_equal(baseline.validation_label, y):
        raise ValueError("Saved V3 validation scores/labels differ")
    if not baseline.prediction_time.reset_index(drop=True).equals(validation.prediction_time):
        raise ValueError("Saved V3 prediction times differ")
    file = OUT/"selected_v4_validation_predictions.parquet"
    if file.exists():
        scored = pd.read_parquet(file)
        if scored.case_id.tolist() != validation.case_id.tolist() or not np.array_equal(scored.validation_label, y):
            raise ValueError("Cached V4 validation predictions differ")
        scores = scored.score_v4.to_numpy()
    else:
        scores = model.predict_proba(B)[:, list(model.classes_).index(1)]
        scored = baseline.copy()
        scored["score_v4"] = scores
        scored.to_parquet(file, index=False)
    X3 = native_context(train, aug_train, reference["results"]["V2"]["feature_columns"])
    Y3 = native_context(validation, aug_val, reference["results"]["V2"]["feature_columns"])
    measured = {"V3": {"overall": score_metrics(y, baseline.score_v3.to_numpy()),
                       "resource1": resource_metrics(X3, Y3, y, baseline.score_v3.to_numpy())},
                "V4": {"overall": score_metrics(y, scores), "resource1": resource_metrics(X3, Y3, y, scores)}}
    if not np.isclose(measured["V3"]["overall"]["average_precision"], reference["results"]["V3-event-context"]["validation_metrics"]["pr_auc"], atol=TOL, rtol=0):
        raise ValueError("V3 baseline does not reproduce")
    deltas = {key: measured["V4"]["overall"][key]-measured["V3"]["overall"][key]
              for key in ("average_precision", "roc_auc", "precision_top5", "precision_top10", "recall_top10")}
    result = {"plan": plan, "selection": selection, "final_training": training, "outer_metrics": measured,
        "delta_vs_v3": deltas, "validation_case_id_sha256": case_hash(validation),
        "validation_predictions_sha256": sha(file), "selected_outer_evaluations": 1,
        "alternate_v4_outer_evaluations": 0, "new_inner_fits": 12, "new_final_fits": 1,
        "held_out_test_labels_accessed": False, "original_sources_unchanged": True,
        "claim_limit": "Historically reused validation, not independent confirmation; no outer-based feature or hyperparameter changes."}
    unchanged(plan["input_sha256"])
    save(path("_results.json"), result)
    write_report(result)
    print(json.dumps({"selected": selected, "outer_metrics": measured, "deltas": deltas}, indent=2), flush=True)


def write_report(result):
    chosen = result["selection"]["selected"]
    lines = ["# V4 prediction-time relationship feature experiment", "",
        "Unchanged event-2 prefix, 60-day target, original case IDs and labels. All 27 V3 features are preserved verbatim; only the following justified additions are considered.", "",
        "## Feature definitions and feasibility", "", "| Feature | Definition |", "|---|---|"]
    for name, definition in DEFINITIONS.items():
        lines.append(f'| {name} | {definition} |')
    audit = result["plan"]["training_feature_audit"]
    lines += ["", "Raw sources are the event-level resource, Cumulative net worth (EUR), activity and event timestamp on orders 1/2. The builder checks timestamp availability, exact agreement with original V3 context values and frozen first/last/transition activity fields; later events and trace attributes are ignored.", "",
        "[Official dataset semantics](https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/) document zero-preserving linear value anonymization. Within-case arithmetic and dimensionless relative differences compare recorded values in the same field. They do not imply actual monetary exposure, loss, balance, price variance or an accounting mismatch between potentially different activity meanings.", "",
        f'Training-only feasibility: resource states {audit["resource_relation_counts"]}; actor relation varies within {audit["transitions_with_variable_resource_relation"]} transitions. Missing patterns are deterministic in all {audit["activity_transitions"]} transitions, so standalone missingness flags were excluded. Amounts differ in {audit["amount_changed_cases"]}/53,408 cases and agree in {audit["amount_equal_cases"]}; nonzero absolute differences range from 9 to 966,242 recorded anonymized units, rather than floating rounding noise.', "",
        "No duplicate new columns or constants were admitted. Extra elapsed/time-gap copies, monotone copies of raw amount levels, duplicate user fields, actor-pair identifiers and retrospective vendor/company/document/item attributes were excluded. Inherited V2 columns, including existing redundant timing fields, remain unchanged.", "",
        "## Training-only controlled ablations", "",
        "| Representation | Features | Mean AP ± fold SD | Fold APs | Mean P@10 | Supported unseen AP* | AP fold wins | Joint guard |", "|---|---:|---:|---|---:|---:|---:|---|"]
    for row in [result["selection"]["baseline_inner"]]+result["selection"]["ablations"]:
        aps='/'.join(f'{f["overall"]["average_precision"]:.4f}' for f in row["folds"])
        unseen=f'{row["supported_unseen_ap"]:.5f}' if row['supported_unseen_ap'] is not None else 'none'
        lines.append(f'| {row["name"]} | {row["feature_count"]} | {row["mean_ap"]:.5f} ± {row["sd_ap"]:.5f} | {aps} | {row["mean_p10"]:.5f} | {unseen} | {row.get("ap_fold_wins_vs_v3", "reference")} | {row.get("joint_guard_passed", "reference")} |')
    lines += ["", "resource adds the three-state actor relation; resource-transition also adds its activity-transition interaction; amount adds the two recorded-value differences; all adds all four. Every ablation retains the original 27 features. V3 baseline scores were reused and reproduced, not refit.", "",
        "*Only fold 1 meets >=200 cases and >=20 positive/negative unseen-resource support: 413 cases/35 positives. Other folds have 464/13 and 94/1; full group metrics are saved but not treated as reliable robustness evidence.", "",
        result["plan"]["selection_rule"], "",
        f'Chosen before main-validation access: **{chosen["name"]}, {chosen["feature_count"]} features**, joint guard passed: **{chosen["joint_guard_passed"]}**.', "",
        "## One selected main-validation evaluation", "", "| Model | AP | ROC-AUC | P@5% | P@10% | Recall@10% | Seen resource-1 AP | Unseen resource-1 AP |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in result["outer_metrics"].items():
        m=row['overall'];values=' | '.join(f'{m[k]:.6f}' for k in ("average_precision", "roc_auc", "precision_top5", "precision_top10", "recall_top10"))
        lines.append(f'| {name} | {values} | {row["resource1"]["seen"]["average_precision"]:.6f} | {row["resource1"]["unseen"]["average_precision"]:.6f} |')
    lines += ["", 'V4 minus V3: '+', '.join(f'{key} {value:+.6f}' for key,value in result['delta_vs_v3'].items())+'.', "",
        f'Full-training fit: {result["final_training"]["fit_seconds"]:.1f}s on 53,408 original training cases. Exactly one selected V4 score vector on 42,532 validation cases; no alternate representation was tried on main validation. Scores are uncalibrated. Seen/unseen identities use the original raw training resources; missing is separate. Subgroup top-k is ceil(0.1×subgroup size) with stable descending scores. AP is sklearn average_precision_score.', "",
        "## Protocol, limitations and reproduction", "",
        "All fits use frozen CatBoost 1.2.10: 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced, seed 42, Plain boosting, CPU/thread_count=1, has_time=True. Native category statistics, numeric borders and class weights fit only on each chronological fit subset; no eval_set, early stopping or hyperparameter search. Pure per-case additions require no cross-case fitting.", "",
        "Three original inner evaluation windows: March 16–22, March 22–28, March 28–April 2 (end exclusive). Expanding fit sets contain 3,162/6,403/10,367 cases, with labels mature strictly before evaluation starts. Evaluation sets contain 4,144/3,860/2,652 cases; case/group isolation and original hashes are checked. Main validation is June–August; there is no September-shift confirmation. Only 407 training cases have an observed amount change; many proposed relationships carry no information beyond raw V3 values, only a more direct inductive representation.", "",
        "Reused validation and historically inspected prior test are not independent confirmation. New V4 relations are verified prefix-only, but inherited V2 trace-field caveats remain. No claim of monetary harm, causal mechanism, calibrated risk percentages or deployment readiness follows from point metric gains.", "",
        "Run Python 3.12 with requirements-catboost.txt: python -B -m src.models.train_relations_v4 --stage inner, then --stage final. Training-only plan/selection, exact definitions, provenance/runtime/code hashes, per-fold metrics and new artifact metadata are saved. New private model/scores: data/processed/v4_relational_features/. Existing V2/V3 code/artifacts, reports, data, dashboard and Aslı handoff are unchanged. Outputs refuse overwrite; completed final-fit checkpoints can be reused without refitting. No commit or push."]
    with path("_report.md").open("x") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["inner", "final"], required=True)
    args=parser.parse_args()
    inner() if args.stage == "inner" else final()
