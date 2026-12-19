"""Bounded training-only temporal CatBoost search; one frozen outer evaluation.

Run with Python 3.12 and requirements-catboost.txt:
    python -B -m src.models.optimize_catboost_v3
All outputs are new and protected against overwriting. No held-out rows, trace
attributes, external validation eval_set, early stopping, or deployment changes.
"""
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features.build_context_v3 import build_context_v3, CONTEXT_FEATURES, EVENT_CONTEXT
from src.models.train_catboost_v2 import CONFIG, load_train_validation, native_features
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context
from src.models.train_baseline_v2 import VALIDATION_START

ROOT = Path(__file__).resolve().parents[2]
PREFIX = ROOT / "reports/v3_catboost_optimization"
ARTIFACTS = ROOT / "data/processed/v3_catboost_optimization"
RESOURCE_COLUMNS = ["ctxV3_resource_1", "ctxV3_resource_2"]
MASK = "__PROCESS_XRAY_TRAINING_MASK__"
FOLD_WINDOWS = [("2018-03-16", "2018-03-22"), ("2018-03-22", "2018-03-28"),
                ("2018-03-28", "2018-04-02")]
SETTINGS = [
    ("baseline", {}),
    ("shallow_regularized", dict(depth=4, iterations=500, learning_rate=.03, l2_leaf_reg=10.)),
    ("medium_strong_l2", dict(depth=5, iterations=500, learning_rate=.03, l2_leaf_reg=30.)),
    ("regularized_balanced", dict(depth=6, iterations=400, learning_rate=.04, l2_leaf_reg=10.)),
    ("regularized_sqrt_balanced", dict(depth=6, iterations=400, learning_rate=.04, l2_leaf_reg=10., auto_class_weights="SqrtBalanced")),
    ("regularized_unweighted", dict(depth=6, iterations=400, learning_rate=.04, l2_leaf_reg=10., auto_class_weights="None")),
]


def path(suffix):
    return PREFIX.with_name(PREFIX.name + suffix)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def case_hash(frame):
    return hashlib.sha256(json.dumps(frame.case_id.tolist()).encode()).hexdigest()


def load_training_only(source, features):
    """Same established training predicate; no outer validation labels loaded."""
    return pd.read_parquet(
        source, columns=["case_id", "group_id", "prediction_time", "label_available_time",
                         "label_future_event"] + features,
        filters=[("label_available_time", "<", VALIDATION_START.to_pydatetime())],
    ).sort_values(["prediction_time", "case_id"], kind="mergesort")


def temporal_folds(train):
    if train.case_id.duplicated().any():
        raise ValueError("Duplicate training case IDs")
    if not train.label_available_time.sub(train.prediction_time).eq(pd.Timedelta(days=60)).all():
        raise ValueError("Expected unchanged 60-day maturity")
    if not train.label_available_time.lt(VALIDATION_START).all():
        raise ValueError("Inner folds must be inside original training")
    if train.case_id.tolist() != train.sort_values(["prediction_time", "case_id"], kind="mergesort").case_id.tolist():
        raise ValueError("Training must retain chronological case ordering")
    folds, used = [], set()
    for start, end in FOLD_WINDOWS:
        start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
        fit = np.flatnonzero(train.label_available_time.lt(start).to_numpy())
        val = np.flatnonzero((train.prediction_time.ge(start) & train.prediction_time.lt(end)).to_numpy())
        A, B = train.iloc[fit], train.iloc[val]
        if set(A.group_id) & set(B.group_id) or used & set(B.case_id):
            raise ValueError("Case/group leakage or overlapping inner evaluation windows")
        for part in (A, B):
            if set(part.label_future_event.unique()) != {0, 1}:
                raise ValueError("Both classes required per inner partition")
        used.update(B.case_id)
        folds.append((fit, val, {
            "evaluation_start": start.isoformat(), "evaluation_end_exclusive": end.isoformat(),
            "fit_cases": len(A), "fit_positives": int(A.label_future_event.sum()),
            "evaluation_cases": len(B), "evaluation_positives": int(B.label_future_event.sum()),
            "fit_case_id_sha256": case_hash(A), "evaluation_case_id_sha256": case_hash(B),
            "fit_last_prediction": A.prediction_time.max().isoformat(),
            "fit_last_label_available": A.label_available_time.max().isoformat(),
            "evaluation_last_label_available": B.label_available_time.max().isoformat(),
        }))
    return folds


def is_missing(values):
    return values.isna() | values.astype(object).map(
        lambda value: isinstance(value, str) and (not value.strip() or value == "NONE"))


def identity_status(train, evaluation):
    """Status always relative to ORIGINAL unmasked fit identities; missing separate."""
    known = set(train.loc[~is_missing(train)].astype(object))
    return np.where(is_missing(evaluation), "missing", np.where(evaluation.isin(known), "seen", "unseen"))


def mask_training_identities(X, fraction, seed=42):
    """Deterministically remove whole identities from fit only, never eval values.

    Hash equality, not identifier parsing: same identity maps consistently across
    both columns. Missing/blank/NONE categories retain their exact original value.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("Mask fraction must be within [0,1]")
    out, summary = X.copy(deep=True), {}
    for col in RESOURCE_COLUMNS:
        present = ~is_missing(X[col])
        values = X.loc[present, col].astype(object)
        if MASK in set(X[col]):
            raise ValueError("Mask marker collides with source category")
        unique = set(values)
        selected = {value for value in unique if int.from_bytes(
            hashlib.sha256(f"{seed}\0{value}".encode()).digest()[:8], "big") / 2**64 < fraction}
        rows = present & X[col].isin(selected)
        out[col] = out[col].astype(object)
        out.loc[rows, col] = MASK
        summary[col] = {"present_identities": len(unique), "masked_identities": len(selected),
                        "masked_rows": int(rows.sum()), "present_rows": int(present.sum()),
                        "actual_present_row_mask_fraction": float(rows.sum()/present.sum()) if present.any() else 0.}
    return out, summary


def score_metrics(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    if not (len(y) == len(scores) and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()):
        raise ValueError("Invalid/alignment-broken predictions")
    positive = int(y.sum())
    order = np.argsort(-scores, kind="stable")
    result = {"cases": len(y), "positives": positive, "prevalence": float(y.mean()) if len(y) else None,
              "unstable": len(y) < 200 or positive < 20 or len(y)-positive < 20,
              "average_precision": float(average_precision_score(y, scores)) if positive else None,
              "roc_auc": float(roc_auc_score(y, scores)) if 0 < positive < len(y) else None}
    for fraction, suffix in ((.05, "top5"), (.1, "top10")):
        k = min(len(y), max(1, math.ceil(len(y)*fraction)))
        chosen = y[order[:k]]
        result["precision_"+suffix] = float(chosen.mean()) if len(y) else None
        if suffix == "top10":
            result["recall_top10"] = float(chosen.sum()/positive) if positive else None
            result["precision_top10_lift"] = result["precision_top10"] / result["prevalence"] if positive else None
    return result


def resource_metrics(A, B, y, scores):
    return {f"resource{order}_{status}": score_metrics(y[mask], scores[mask])
            for order in (1, 2)
            for statuses in [identity_status(A[f"ctxV3_resource_{order}"], B[f"ctxV3_resource_{order}"])]
            for status in ("seen", "unseen", "missing")
            for mask in [statuses == status]}


def native_context(base, augmented, features):
    A = native_features(base, features)
    for name in CONTEXT_FEATURES:
        A[name] = augmented[name].to_numpy()
    for col in categorical_columns(A.columns):
        A[col] = A[col].astype(object)
    if len(A.columns) != 27:
        raise ValueError("V3 requires exactly 27 input columns")
    return A


def fit_once(A, y, config, mask_fraction):
    start = perf_counter()
    masked, masking = mask_training_identities(A, mask_fraction)
    model = catboost.CatBoostClassifier(**config)
    # No eval_set, no random internal holdout, no early stopping/best-iteration search.
    model.fit(masked, y, cat_features=categorical_columns(A.columns))
    return model, perf_counter()-start, masking


def evaluate_inner(name, config, mask_fraction, X, train, folds):
    evaluations, predictions = [], []
    for i, (fit, val, metadata) in enumerate(folds):
        A, B = X.iloc[fit], X.iloc[val]
        y_fit = train.label_future_event.iloc[fit].to_numpy()
        y_val = train.label_future_event.iloc[val].to_numpy()
        model, elapsed, masking = fit_once(A, y_fit, config, mask_fraction)
        scores = model.predict_proba(B)[:, list(model.classes_).index(1)]
        evaluations.append({"fold": i+1, "training_seconds": elapsed,
                            "overall": score_metrics(y_val, scores),
                            "resources": resource_metrics(A, B, y_val, scores),
                            "training_masking": masking,
                            "fitted_class_weights": model.get_all_params().get("class_weights", [])})
        predictions.append(pd.DataFrame({"configuration": name, "fold": i+1,
                                        "case_id": train.case_id.iloc[val].to_numpy(),
                                        "training_label": y_val, "score": scores}))
        print(f'{name} fold {i+1}: AP={evaluations[-1]["overall"]["average_precision"]:.5f}, fit={elapsed:.1f}s', flush=True)
    aps = [row["overall"]["average_precision"] for row in evaluations]
    unseen = [row["resources"]["resource1_unseen"] for row in evaluations]
    stable = [row["average_precision"] for row in unseen if not row["unstable"]]
    return {"name": name, "configuration": config, "mask_fraction": mask_fraction,
            "folds": evaluations, "mean_average_precision": float(np.mean(aps)),
            "std_average_precision": float(np.std(aps)), "minimum_average_precision": float(min(aps)),
            "mean_precision_top10": float(np.mean([row["overall"]["precision_top10"] for row in evaluations])),
            "mean_resource1_unseen_ap_stable_folds": float(np.mean(stable)) if stable else None,
            "stable_unseen_folds": len(stable),
            "training_seconds": float(sum(row["training_seconds"] for row in evaluations))}, predictions


def choose_candidate(results):
    """Fixed gate before ANY outer data: mean AP, >=2 fold wins, unseen guard."""
    baseline = results[0]
    eligible = []
    for result in results[1:]:
        wins = sum(a["overall"]["average_precision"] > b["overall"]["average_precision"]
                   for a, b in zip(result["folds"], baseline["folds"]))
        result["fold_ap_wins_vs_baseline"] = wins
        guard = result["stable_unseen_folds"] >= 2 and baseline["stable_unseen_folds"] >= 2
        guard = guard and result["mean_resource1_unseen_ap_stable_folds"] >= baseline["mean_resource1_unseen_ap_stable_folds"]
        result["eligible_by_frozen_rule"] = bool(result["mean_average_precision"] > baseline["mean_average_precision"] and wins >= 2 and guard)
        if result["eligible_by_frozen_rule"]:
            eligible.append(result)
    # AP is primary; exact tie uses P@10 then lower cross-fold AP std, then name.
    return sorted(eligible, key=lambda r: (-r["mean_average_precision"], -r["mean_precision_top10"], r["std_average_precision"], r["name"]))[0] if eligible else None


def outer_evaluation(selected, train, augmented, X, reference, features, selection_file=None,
                     fitted_model=None, fit_metadata=None):
    """Called only after immutable selection JSON is written; predict outer ONCE."""
    selection_file = Path(selection_file) if selection_file else path("_selection.json")
    if not selection_file.exists():
        raise ValueError("Freeze training-only selection before outer validation access")
    frozen = json.loads(selection_file.read_text())
    if frozen.get("selected_name") != selected["name"]:
        raise ValueError("Candidate differs from the saved training-only choice")
    if fitted_model is None:
        model, seconds, masking = fit_once(X, train.label_future_event, selected["configuration"], selected["mask_fraction"])
        # New candidate artifact, never any deployed or existing model path.
        model.save_model(str(ARTIFACTS / "candidate.cbm"))
        save(ARTIFACTS / "final_fit_metadata.json", {"training_seconds": seconds, "training_masking": masking})
    else:
        model = fitted_model
        if model.feature_names_ != list(X):
            raise ValueError("Resumed model feature schema differs")
        seconds = fit_metadata["training_seconds"]
        masking = fit_metadata["training_masking"]
    base_train, validation = load_train_validation(ROOT / "data/processed/prefix_features_v2.parquet", features)
    # A filtered Parquet read assigns reader-local row indexes. Identity/order and
    # every value must match; those incidental indexes are not case identifiers.
    pd.testing.assert_frame_equal(base_train.reset_index(drop=True), train.reset_index(drop=True), check_exact=True)
    events = pd.read_parquet(ROOT / "data/processed/events_clean.parquet",
                             columns=["case_id", "event_order", "event_time", "resource", "cum_net_worth_eur"],
                             filters=[("event_order", "<=", 2), ("case_id", "in", validation.case_id.tolist())])
    all_prefixes = pd.concat([augmented["events"], events], ignore_index=True)
    aug_train, aug_val = verified_context(base_train, validation, all_prefixes, reference["partition_hashes"])
    B = native_context(validation, aug_val, features)
    if list(B) != reference["results"]["V3-event-context"]["feature_columns"]:
        raise ValueError("V3 schema/order changed")
    scores = model.predict_proba(B)[:, list(model.classes_).index(1)]
    paired = pd.read_parquet(ROOT / "data/processed/v3_paired_validation_predictions.parquet",
                             columns=["case_id", "prediction_time", "validation_label", "score_v3"])
    if paired.case_id.tolist() != validation.case_id.tolist() or not np.array_equal(paired.validation_label, validation.label_future_event):
        raise ValueError("Saved baseline case IDs/labels do not align")
    if not paired.prediction_time.reset_index(drop=True).equals(validation.prediction_time.reset_index(drop=True)):
        raise ValueError("Saved baseline timestamps do not align")
    y = validation.label_future_event.to_numpy()
    baseline_scores = paired.score_v3.to_numpy()
    baseline_metrics = score_metrics(y, baseline_scores)
    previous = reference["results"]["V3-event-context"]["validation_metrics"]
    for new, old in (("average_precision", "pr_auc"), ("roc_auc", "roc_auc"),
                     ("precision_top5", "precision_top5"), ("precision_top10", "precision_top10"), ("recall_top10", "recall_top10")):
        if not np.isclose(baseline_metrics[new], previous[old], atol=1e-12, rtol=0):
            raise ValueError(f"Saved baseline metrics differ: {new}")
    masks = {"overall": np.ones(len(validation), dtype=bool)}
    for order in (1, 2):
        statuses = identity_status(X[f"ctxV3_resource_{order}"], B[f"ctxV3_resource_{order}"])
        for status in ("seen", "unseen", "missing"):
            masks[f"resource{order}_{status}"] = statuses == status
    for transition, count in validation.featB_last2_transition.value_counts().items():
        if count >= 100:
            masks["transition: " + str(transition)] = validation.featB_last2_transition.eq(transition).to_numpy()
    for month in sorted(validation.prediction_time.dt.strftime("%Y-%m").unique()):
        masks["month: " + month] = validation.prediction_time.dt.strftime("%Y-%m").eq(month).to_numpy()
    cohorts = {name: {"baseline": score_metrics(y[mask], baseline_scores[mask]),
                      "candidate": score_metrics(y[mask], scores[mask])} for name, mask in masks.items()}
    for row in cohorts.values():
        a, b = row["baseline"]["average_precision"], row["candidate"]["average_precision"]
        row["delta_average_precision"] = b-a if a is not None and b is not None else None
    paired["candidate_score"] = scores
    paired.to_parquet(ARTIFACTS / "candidate_validation_predictions.parquet", index=False)
    return {"configuration_name": selected["name"], "training_seconds": seconds,
            "training_masking": masking, "fitted_class_weights": model.get_all_params().get("class_weights", []),
            "candidate_sha256": sha(ARTIFACTS / "candidate.cbm"), "cohorts": cohorts,
            "selection_json_sha256": sha(selection_file),
            "selection_file": str(selection_file.relative_to(ROOT)),
            "candidate_outer_predict_proba_calls": 1,
            "resumed_existing_fit": fitted_model is not None,
            "fit_metadata": fit_metadata,
            "baseline_source": "Existing aligned saved validation scores; no baseline refit."}


def run():
    for file in [path(s) for s in ("_plan.json", "_selection.json", "_results.json", "_report.md")]:
        if file.exists():
            raise FileExistsError(file)
    if ARTIFACTS.exists():
        raise FileExistsError(ARTIFACTS)
    reference_file = ROOT / "reports/v3_business_context_results.json"
    reference = json.loads(reference_file.read_text())
    if reference["configuration"] != CONFIG or catboost.__version__ != reference["catboost"]:
        raise ValueError("Frozen baseline configuration/runtime mismatch")
    if EVENT_CONTEXT != {"resource": "resource", "amount": "cum_net_worth_eur"}:
        raise ValueError("Context provenance changed")
    audit = json.loads((ROOT / "reports/v3_business_context_audit.json").read_text())
    if audit["accepted_features"] != CONTEXT_FEATURES:
        raise ValueError("Unapproved V3 feature sources")
    protected = [ROOT / p for p in ("data/processed/prefix_features_v2.parquet", "data/processed/events_clean.parquet",
                 "data/processed/best_baseline_model_v2.joblib", "data/processed/v3_paired_validation_predictions.parquet",
                 "reports/v3_business_context_results.json", "reports/v3_paired_generalization.json",
                 "src/features/build_context_v3.py", "src/models/train_catboost_v2.py", "src/models/train_baseline_v2.py")]
    checksums = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    features = reference["results"]["V2"]["feature_columns"]
    train = load_training_only(ROOT / "data/processed/prefix_features_v2.parquet", features)
    if case_hash(train) != reference["partition_hashes"]["train"] or len(train) != 53408:
        raise ValueError("Original training membership/order differs")
    folds = temporal_folds(train)
    events = pd.read_parquet(ROOT / "data/processed/events_clean.parquet",
                             columns=["case_id", "event_order", "event_time", "resource", "cum_net_worth_eur"],
                             filters=[("event_order", "<=", 2), ("case_id", "in", train.case_id.tolist())])
    augmented = build_context_v3(train, events)
    pd.testing.assert_frame_equal(augmented[list(train)], train)
    X = native_context(train, augmented, features)
    if list(X) != reference["results"]["V3-event-context"]["feature_columns"]:
        raise ValueError("Frozen 27-column feature order differs")
    plan = {"phase1_settings": [{"name": name, "configuration": {**CONFIG, **changes}} for name, changes in SETTINGS],
            "phase2": "Two variants: 20% and 40% deterministic whole-identity masking on the mean-AP-winning phase1 configuration; train only, no inference transformation. Eight configurations total including baseline.",
            "folds": [metadata for _, _, metadata in folds],
            "selection_rule": "Require higher mean AP than baseline, AP wins in >=2/3 folds, >=2 stable unseen-resource1 folds and no drop in their mean AP. Eligible candidates ranked by mean AP, P@10, lower AP std, name. No eligible result => retain baseline, skip outer evaluation.",
            "stable_unseen_rule": ">=200 cases, >=20 positives and >=20 negatives; natural raw unmasked training identities define groups for all configurations.",
            "class_weights": "Balanced/SqrtBalanced derive only from each fit partition's label counts; None uses unit weights.",
            "has_time": "True throughout; stable prediction_time/case_id order is preserved by fit selection and masking. Native category statistics and numeric borders fitted on fit rows only; no eval_set or preprocessing fit on evaluation data.",
            "has_time_limit": "Row ordering is not an online 60-day delayed-label encoder. All fit labels mature before each evaluation start; inner training CTR steps can use earlier rows whose labels were not yet mature at that row's historical prediction time. This offline fitting does not expose evaluation labels.",
            "catboost_documentation": "https://catboost.ai/docs/en/references/training-parameters/common#has_time",
            "outer_validation_accessed_for_selection": False,
            "training_case_id_sha256": case_hash(train), "source_and_protected_file_sha256": checksums,
            "seed": 42, "runtime": {"python": platform.python_version(), "catboost": catboost.__version__, "pandas": pd.__version__},
            "claim_limit": "Original training covers mostly January-March 2018, so strict maturity permits only small January fit sets and March inner evaluations. Historical validation/test reuse remains a limitation."}
    save(path("_plan.json"), plan)
    ARTIFACTS.mkdir(parents=True)
    results, all_predictions = [], []
    for name, changes in SETTINGS:
        result, preds = evaluate_inner(name, {**CONFIG, **changes}, 0., X, train, folds)
        results.append(result)
        all_predictions.extend(preds)
    best_phase1 = max(results, key=lambda row: (row["mean_average_precision"], row["mean_precision_top10"]))
    for fraction in (.2, .4):
        result, preds = evaluate_inner(f'identity_mask_{int(100*fraction)}', best_phase1["configuration"], fraction, X, train, folds)
        results.append(result)
        all_predictions.extend(preds)
    candidate = choose_candidate(results)
    selection = {"selected_name": candidate["name"] if candidate else None,
                 "selected_configuration": candidate["configuration"] if candidate else None,
                 "selected_mask_fraction": candidate["mask_fraction"] if candidate else None,
                 "phase2_base": best_phase1["name"], "inner_results": results,
                 "selection_used_original_training_only": True,
                 "outer_validation_labels_or_features_loaded_before_freeze": False,
                 "plan_sha256": sha(path("_plan.json"))}
    save(path("_selection.json"), selection)
    pd.concat(all_predictions, ignore_index=True).to_parquet(ARTIFACTS / "inner_predictions.parquet", index=False)
    print('FROZEN TRAINING-ONLY CHOICE: '+str(selection["selected_name"]), flush=True)
    outer = outer_evaluation(candidate, train, {"events": events}, X, reference, features) if candidate else None
    if any(sha(p) != checksums[str(p.relative_to(ROOT))] for p in protected):
        raise ValueError("Existing protected file changed")
    report = {"plan": plan, "selection": selection, "outer_evaluation": outer,
              "held_out_test_labels_read": False, "existing_protected_files_unchanged": True,
              "new_configurations_including_baseline_and_masking": len(results),
              "inner_fits": len(results)*len(folds), "final_fits": int(candidate is not None),
              "code_sha256": sha(__file__)}
    save(path("_results.json"), report)
    write_report(report)
    print('Saved optimization results and comparison report.', flush=True)
    return report


def write_report(report, destination=None):
    lines = ["# V3 CatBoost: bounded training-only temporal optimization", "",
             "Selection used original training data only. Existing validation is historically reused and is not independent confirmation. No held-out test labels were read.", "",
             "## Inner folds", "", "| Evaluation window (UTC; end exclusive) | Fit cases / positives | Evaluation cases / positives |", "|---|---:|---:|"]
    for fold in report["plan"]["folds"]:
        lines.append(f'| {fold["evaluation_start"][:10]} to {fold["evaluation_end_exclusive"][:10]} | {fold["fit_cases"]:,} / {fold["fit_positives"]:,} | {fold["evaluation_cases"]:,} / {fold["evaluation_positives"]:,} |')
    lines += ["", "Expanding fit sets require label_available_time strictly before evaluation start. Evaluation windows are disjoint and stay within the original training cases; every label uses the existing 60-day maturity. Cases/groups do not overlap between fit and evaluation. Early folds are infeasible because almost all eligible training cases start in January 2018; even these folds train on substantially fewer cases than the final fit.", "",
              "## Eight configurations, three folds each", "", "| Configuration | Depth / iterations / learning rate / L2 / weights | Mean AP ± fold SD | Fold APs | Mean P@10 | Mean unseen resource-1 AP* | Fit seconds |", "|---|---|---:|---|---:|---:|---:|"]
    for row in report["selection"]["inner_results"]:
        c = row["configuration"]
        unseen = row["mean_resource1_unseen_ap_stable_folds"]
        fold_aps = ' / '.join(f'{f["overall"]["average_precision"]:.4f}' for f in row["folds"])
        lines.append(f'| {row["name"]} | {c["depth"]} / {c["iterations"]} / {c["learning_rate"]} / {c["l2_leaf_reg"]} / {c["auto_class_weights"]} | {row["mean_average_precision"]:.4f} ± {row["std_average_precision"]:.4f} | {fold_aps} | {row["mean_precision_top10"]:.4f} | {unseen:.4f} | {row["training_seconds"]:.1f} |' if unseen is not None else f'| {row["name"]} | {c} | {row["mean_average_precision"]:.4f} | {fold_aps} | {row["mean_precision_top10"]:.4f} | unavailable | {row["training_seconds"]:.1f} |')
    lines += ["", "*Macro mean across folds with >=200 cases, >=20 positives and >=20 negatives. Seen/unseen groups use original, unmasked fit identities; missing/blank/NONE is separate. Complete per-fold resource-1/resource-2 counts, metrics, masking rates and fitted class weights are in the results JSON. Top-k is ceil(fraction × subgroup size), with stable descending score order; AP is sklearn average_precision_score.", "",
              "Settings 4–6 compare Balanced, SqrtBalanced and no weighting at identical tree parameters. Six fixed settings include the original baseline. The two masking variants use the phase-1 mean-AP winner and mask 20%/40% of whole nonmissing identities by seeded SHA-256, consistently across both resource columns; training rows only. No actor roles are inferred and evaluation values are untouched. Category-uniform masking can produce very different row masking rates when identities are concentrated; actual rates are recorded.", "",
              "[CatBoost has_time documentation](https://catboost.ai/docs/en/references/training-parameters/common#has_time) confirms that input order is used instead of random permutations in categorical conversion/tree construction. All fits preserve stable prediction_time/case_id ordering, use native categories and fit numeric borders only on fit rows. No eval_set, early stopping, or validation-fitted transforms. This ordering does not implement delayed-label online CTRs: all fit labels are available before each held-out fold begins. All settings retain Plain boosting, seed 42, CPU/thread_count=1 and other frozen baseline parameters.", "",
              "## Frozen choice and one outer evaluation", "", report["plan"]["selection_rule"], "",
              f'Chosen solely before outer access: **{report["selection"]["selected_name"]}**. Phase-2 base: {report["selection"]["phase2_base"]}. The selection JSON was saved before loading outer validation features or labels.']
    if report.get("protocol_addendum"):
        lines += ["", "**Protocol deviation documented before outer access:** the original unseen-support gate required two stable folds, but the original three unseen subgroups contained only 35, 13 and 1 positives. All configurations were rejected on support alone. The original plan, measurements and rejection remain unchanged. A separate pre-outer addendum permits the highest mean-AP candidate with >=2 fold wins and no AP loss in any of the three natural unseen subgroups; low-support subgroup estimates remain explicitly exploratory. This is an adaptive training-only selection rule, not a fully prespecified robustness validation. No new hyperparameter configurations were added."]
    outer = report["outer_evaluation"]
    if outer is None:
        lines += ["", "No configuration passed the prespecified ranking/robustness gate. Retain the baseline; no final model was trained and no new outer evaluation was performed."]
    else:
        cohorts = outer["cohorts"]
        lines += ["", "| Cohort | Cases / positives | Baseline AP | Candidate AP | Delta AP | Baseline P@10 | Candidate P@10 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, values in cohorts.items():
            if name.startswith("resource2_"):
                continue
            a, b = values["baseline"], values["candidate"]
            if a["average_precision"] is None:
                continue
            lines.append(f'| {name} | {a["cases"]:,} / {a["positives"]:,} | {a["average_precision"]:.4f} | {b["average_precision"]:.4f} | {values["delta_average_precision"]:+.4f} | {a["precision_top10"]:.4f} | {b["precision_top10"]:.4f} |')
        lines += ["", "| Overall validation metric | Saved baseline | Frozen candidate |", "|---|---:|---:|"]
        for key in ("average_precision", "roc_auc", "precision_top5", "precision_top10", "recall_top10"):
            lines.append(f'| {key} | {cohorts["overall"]["baseline"][key]:.6f} | {cohorts["overall"]["candidate"][key]:.6f} |')
        timing = f'{outer["training_seconds"]:.1f} seconds' if outer["training_seconds"] is not None else 'exact fit timer unavailable after a post-fit index-check exception; the original fitted model was resumed without retraining (see fit_metadata in JSON)'
        lines += ["", f'Final training: {timing}, on all 53,408 original training cases. Exactly one candidate predict_proba call on the unchanged 42,532 validation cases. Saved baseline scores reproduce all original ranking metrics within 1e-12; baseline was not refit. Subgroup rankings are computed within each subgroup. Cohorts with fewer than 200 cases or 20 positives/negatives are flagged unstable in JSON. Rare transitions <100 cases are not displayed. No threshold or parameter was changed after outer access.']
        a, b = cohorts["overall"], cohorts["resource1_unseen"]
        if a["delta_average_precision"] > 0 and b["delta_average_precision"] > 0:
            verdict = "The frozen candidate improves both overall and unseen-resource-1 AP on this reused validation set. Treat it as a provisional research improvement, not independent confirmation or authorization to replace deployment."
        else:
            verdict = "The candidate does not improve both overall and unseen-resource-1 AP on the reused validation set. Do not replace the V3 baseline on this evidence; report the ranking/robustness trade-off rather than selecting another configuration using outer results."
        lines += ["", verdict]
    lines += ["", "## Limits and reproduction", "",
              "Inner folds span only March and use small January fit sets, so they cannot reproduce the later resource churn or September process shift. Macro-fold uncertainty is not a statistical confidence interval. Single-seed selection across eight configurations can still overfit the original training partition. Resource-identity masking models generic identity absence, not a validated mechanism for real staff turnover; missingness still encodes activity patterns. Existing event-1/event-2 provenance and inherited V2 field limitations are unchanged. The prior test was inspected historically; neither it nor reused validation is fresh independent confirmation.", "",
              "No deployed model, existing V2/V3 artifact, feature builder, dashboard integration or Aslı handoff file was modified. Candidate models and per-case predictions, if present, are new Git-ignored research files under data/processed/v3_catboost_optimization/. No commit or push.", "",
              "Code: src/models/optimize_catboost_v3.py; environment: Python 3.12 plus requirements-catboost.txt (CatBoost 1.2.10). Run python -B -m src.models.optimize_catboost_v3 in a checkout with no existing optimization outputs; existing outputs are never overwritten. The saved plan, selection and results JSON files preserve fixed settings, folds, original case-ID hashes, input hashes, per-fold measurements and the frozen pre-outer selection."]
    with (Path(destination) if destination else path("_report.md")).open("x") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    run()
