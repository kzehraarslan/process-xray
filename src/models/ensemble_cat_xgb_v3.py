"""Prespecified score/rank ensemble using frozen V3 predictions; no new fits.

Python 3.12 + requirements-catboost.txt (NumPy/pandas/SciPy):
  python -B -m src.models.ensemble_cat_xgb_v3 --stage inner
  python -B -m src.models.ensemble_cat_xgb_v3 --stage final
The two stages separate training-only selection from one outer evaluation.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

from src.models.optimize_catboost_v3 import (
    ROOT, case_hash, identity_status, load_training_only, score_metrics, sha, temporal_folds,
)
from src.models.train_catboost_v2 import CONFIG, load_train_validation

OUT = ROOT / "data/processed/v3_cat_xgb_ensemble"
PREFIX = ROOT / "reports/v3_cat_xgb_ensemble"
CAT_CACHE = ROOT / "data/processed/v3_catboost_optimization/inner_predictions.parquet"
XGB_CACHE = ROOT / "data/processed/v3_architecture_benchmark"
WEIGHTS = [1., .75, .5, .25, 0.]
TOL = 1e-12


def path(suffix):
    return PREFIX.with_name(PREFIX.name+suffix)


def read(file):
    return json.loads(Path(file).read_text())


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_aligned(a, b, expected_ids, labels, a_label, b_label):
    for frame, column in ((a, a_label), (b, b_label)):
        if not frame.case_id.is_unique or frame.case_id.tolist() != list(expected_ids):
            raise ValueError("Frozen prediction case IDs/order mismatch")
        if not np.array_equal(frame[column], labels):
            raise ValueError("Frozen prediction labels mismatch")


def percentiles(scores):
    """Label-free midrank percentiles in the COMPLETE fixed evaluation cohort.

    Ties receive their average rank; n constant scores all map to 0.5. This is
    batch-relative rank voting, not calibration or case-independent inference.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected nonempty finite scores")
    return (rankdata(scores, method="average")-.5)/len(scores)


def blend(cat, xgb, weight, method):
    cat, xgb = np.asarray(cat, dtype=np.float64), np.asarray(xgb, dtype=np.float64)
    if cat.shape != xgb.shape or cat.ndim != 1 or not len(cat):
        raise ValueError("Blend arrays must have identical nonempty one-dimensional shape")
    if not np.isfinite(cat).all() or not np.isfinite(xgb).all() or not 0 <= weight <= 1:
        raise ValueError("Invalid blend scores/weight")
    if method == "rank":
        cat, xgb = percentiles(cat), percentiles(xgb)
    elif method != "raw":
        raise ValueError("Unknown blend method")
    return weight*cat+(1-weight)*xgb


def agreement(y, cat, xgb):
    y, cat, xgb = np.asarray(y), np.asarray(cat), np.asarray(xgb)
    if not (len(y) == len(cat) == len(xgb)):
        raise ValueError("Agreement input lengths differ")
    k = max(1, math.ceil(.1*len(y)))
    a = set(np.argsort(-cat, kind="stable")[:k])
    b = set(np.argsort(-xgb, kind="stable")[:k])
    positives = set(np.flatnonzero(y == 1))
    pa, pb = a & positives, b & positives
    nonconstant = len(y) > 1 and np.std(cat) > 0 and np.std(xgb) > 0
    return {
        "cases": len(y), "positives": int(y.sum()), "top10_k_each_model": k,
        "pearson_score_correlation": float(pearsonr(cat, xgb).statistic) if nonconstant else None,
        "spearman_rank_correlation": float(spearmanr(cat, xgb).statistic) if nonconstant else None,
        "kendall_tau_b": float(kendalltau(cat, xgb).statistic) if nonconstant else None,
        "top10_shared_cases": len(a & b), "top10_overlap_fraction": len(a & b)/k,
        "top10_jaccard": len(a & b)/len(a | b),
        "cat_top10_positive_cases": len(pa), "xgb_top10_positive_cases": len(pb),
        "shared_top10_positive_cases": len(pa & pb), "cat_only_top10_positive_cases": len(pa-pb),
        "xgb_only_top10_positive_cases": len(pb-pa), "union_top10_positive_cases": len(pa | pb),
        "union_positive_recall": len(pa | pb)/len(positives) if positives else None,
        "cat_score_distribution": distribution(cat), "xgb_score_distribution": distribution(xgb),
    }


def distribution(scores):
    return {"mean": float(np.mean(scores)), "sd": float(np.std(scores)),
            "quantiles_0_25_50_75_100": np.quantile(scores, [0, .25, .5, .75, 1]).tolist()}


def resources(base):
    events = pd.read_parquet(ROOT/"data/processed/events_clean.parquet",
        columns=["case_id", "event_time", "resource"],
        filters=[("event_order", "==", 1), ("case_id", "in", base.case_id.tolist())])
    if not events.case_id.is_unique or set(events.case_id) != set(base.case_id):
        raise ValueError("Event-1 resource availability/membership mismatch")
    events = events.set_index("case_id").reindex(base.case_id)
    if not events.event_time.reset_index(drop=True).le(base.prediction_time.reset_index(drop=True)).all():
        raise ValueError("Resource is not prefix-available")
    return events.resource.reset_index(drop=True).astype(object)


def group_metrics(y, scores, statuses):
    return {name: score_metrics(np.asarray(y)[statuses == name], scores[statuses == name])
            for name in ("seen", "unseen", "missing") if (statuses == name).any()}


def choose_candidate(candidates):
    baseline = next(c for c in candidates if c["method"] == "raw" and c["cat_weight"] == 1.)
    supported = baseline["supported_unseen_folds"]
    eligible = []
    for candidate in candidates:
        pure_cat = candidate["cat_weight"] == 1.
        candidate["fold_ap_wins_vs_cat"] = sum(
            a["overall"]["average_precision"] > b["overall"]["average_precision"]+TOL
            for a, b in zip(candidate["folds"], baseline["folds"]))
        ap_ok = candidate["mean_ap"] > baseline["mean_ap"]+TOL
        p_ok = candidate["mean_p10"] >= baseline["mean_p10"]-TOL
        unseen_ok = bool(supported) and candidate["supported_unseen_mean_ap"] >= baseline["supported_unseen_mean_ap"]-TOL
        candidate["eligible"] = bool(pure_cat or (ap_ok and p_ok and unseen_ok and candidate["fold_ap_wins_vs_cat"] >= 2))
        if candidate["eligible"]:
            eligible.append(candidate)
    # Cat-only fallback guarantees a feasible choice; never relax support gates
    # after looking at blends. AP primary; P@10/min fold AP break exact ties.
    return sorted(eligible, key=lambda c: (-c["mean_ap"], -c["mean_p10"], -c["minimum_fold_ap"],
                                         c["method"] != "raw", -c["cat_weight"]))[0]


def input_hashes():
    files = [ROOT/p for p in ["data/processed/prefix_features_v2.parquet", "data/processed/events_clean.parquet",
        "reports/v3_business_context_results.json", "reports/v3_catboost_optimization_plan.json",
        "reports/v3_catboost_optimization_selection.json", "reports/v3_architecture_benchmark_plan.json",
        "reports/v3_architecture_benchmark_selection.json", "data/processed/v3_paired_validation_predictions.parquet",
        "data/processed/best_baseline_model_v2.joblib"]]
    files += [CAT_CACHE]
    files += [XGB_CACHE/f'xgb_depth4_sqrt_fold{i}{suffix}' for i in (1, 2, 3)
              for suffix in (".json", "_predictions.parquet")]
    files += [XGB_CACHE/f'xgb_depth4_sqrt_final{suffix}' for suffix in (".json", ".ubj", "_preprocessing.json")]
    files += [XGB_CACHE/"xgb_depth4_sqrt_validation_predictions.parquet"]
    return {str(file.relative_to(ROOT)): sha(file) for file in files}


def unchanged(hashes):
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError("Existing input changed: "+name)


def inner():
    if OUT.exists() or any(path(s).exists() for s in ("_plan.json", "_selection.json", "_results.json", "_report.md")):
        raise FileExistsError("Ensemble outputs already exist; refusing overwrite")
    reference = read(ROOT/"reports/v3_business_context_results.json")
    architecture_plan = read(ROOT/"reports/v3_architecture_benchmark_plan.json")
    architecture_selection = read(ROOT/"reports/v3_architecture_benchmark_selection.json")
    cat_plan = read(ROOT/"reports/v3_catboost_optimization_plan.json")
    cat_selection = read(ROOT/"reports/v3_catboost_optimization_selection.json")
    frozen_cat = next(c for c in cat_selection["inner_results"] if c["name"] == "baseline")
    frozen_xgb = next(c for c in architecture_selection["selected"] if c["setting"]["family"] == "xgboost")
    if frozen_cat["configuration"] != reference["configuration"] or reference["configuration"] != CONFIG or frozen_cat["mask_fraction"] != 0:
        raise ValueError("CatBoost configuration changed")
    if frozen_xgb["setting"]["name"] != "xgb_depth4_sqrt":
        raise ValueError("Selected XGBoost configuration changed")
    if architecture_plan["feature_columns"] != reference["results"]["V3-event-context"]["feature_columns"]:
        raise ValueError("Frozen V3 schema changed")
    base = load_training_only(ROOT/"data/processed/prefix_features_v2.parquet", reference["results"]["V2"]["feature_columns"]).reset_index(drop=True)
    if case_hash(base) != reference["partition_hashes"]["train"]:
        raise ValueError("Frozen training membership changed")
    folds = temporal_folds(base)
    if [m for _, _, m in folds] != architecture_plan["folds"] or architecture_plan["folds"] != cat_plan["folds"]:
        raise ValueError("Cached temporal folds differ")
    r = resources(base)
    statuses = [identity_status(r.iloc[fit], r.iloc[val]) for fit, val, _ in folds]
    supported = [i for i, ((_, val, _), status) in enumerate(zip(folds, statuses))
                 if (status == "unseen").sum() >= 200
                 and base.label_future_event.iloc[val].to_numpy()[status == "unseen"].sum() >= 20
                 and (status == "unseen").sum()-base.label_future_event.iloc[val].to_numpy()[status == "unseen"].sum() >= 20]
    hashes = input_hashes()
    # Establish exact source provenance before using any cached score outcomes.
    for old in (architecture_plan["source_and_protected_sha256"], cat_plan["source_and_protected_file_sha256"]):
        for name, digest in old.items():
            if sha(ROOT/name) != digest:
                raise ValueError("Frozen input provenance differs: "+name)
    plan = {"catboost_configuration": CONFIG, "xgboost_selection": frozen_xgb,
        "feature_columns": architecture_plan["feature_columns"], "folds": [m for _, _, m in folds],
        "cat_weights": WEIGHTS, "methods": ["raw", "rank"],
        "rank_definition": "For each model separately, (average rank-.5)/n over the COMPLETE fixed evaluation cohort, including tied midranks. Blend these percentiles; no labels, training fit, or subgroup-specific reranking used for normalization.",
        "rank_limit": "Batch-relative voting; adding/removing cases changes scores. Not a calibrated probability or independent per-case scoring function. Inner normalization uses each entire fold; outer uses all frozen validation cases together.",
        "selection_rule": "Cat-only is fallback. Other candidates require higher macro mean AP than Cat-only, AP wins in >=2/3 folds, no macro mean P@10 loss versus Cat-only, no AP loss on adequately supported unseen folds. Rank eligible candidates by mean AP, mean P@10, minimum fold AP; exact ties prefer raw then higher Cat weight. No main-validation weight selection.",
        "supported_unseen_rule": ">=200 cases, >=20 positives and negatives. Known feasible support is one fold only; unsupported folds remain descriptive and are never used as robust evidence.",
        "supported_unseen_fold_numbers": [i+1 for i in supported],
        "input_sha256": hashes, "training_case_id_sha256": case_hash(base),
        "code_sha256": sha(__file__), "main_validation_scores_loaded_for_selection": False,
        "new_base_model_fits": 0, "reuse_reason": "Matching frozen inner scores and complete original-training outer scores already exist; no refit is necessary."}
    save(path("_plan.json"), plan)
    OUT.mkdir()
    cat = pd.read_parquet(CAT_CACHE, filters=[("configuration", "==", "baseline")])
    panels, complementary = [], []
    for index, ((_, val, metadata), status) in enumerate(zip(folds, statuses), 1):
        A = cat.loc[cat.fold.eq(index)].reset_index(drop=True)
        B = pd.read_parquet(XGB_CACHE/f'xgb_depth4_sqrt_fold{index}_predictions.parquet')
        fold_info = read(XGB_CACHE/f'xgb_depth4_sqrt_fold{index}.json')
        if fold_info["setting"] != frozen_xgb["setting"] or fold_info["fold"] != metadata:
            raise ValueError("XGBoost fold configuration changed")
        if sha(XGB_CACHE/f'xgb_depth4_sqrt_fold{index}_predictions.parquet') != fold_info["predictions_sha256"]:
            raise ValueError("XGBoost cached score checksum mismatch")
        y = base.label_future_event.iloc[val].to_numpy()
        validate_aligned(A, B, base.case_id.iloc[val], y, "training_label", "label")
        a, b = A.score.to_numpy(), B.score.to_numpy()
        if not np.isclose(score_metrics(y, a)["average_precision"], frozen_cat["folds"][index-1]["overall"]["average_precision"], atol=TOL, rtol=0):
            raise ValueError("CatBoost inner AP does not reproduce")
        panels.append((y, a, b, status))
        complementary.append({"fold": index, **agreement(y, a, b)})
    candidates = []
    for method in ("raw", "rank"):
        for weight in WEIGHTS:
            evaluations = []
            for i, (y, a, b, status) in enumerate(panels):
                scores = blend(a, b, weight, method)
                evaluations.append({"fold": i+1, "overall": score_metrics(y, scores), "resource1": group_metrics(y, scores, status)})
            aps = [e["overall"]["average_precision"] for e in evaluations]
            candidates.append({"method": method, "cat_weight": weight, "xgb_weight": 1-weight,
                "folds": evaluations, "mean_ap": float(np.mean(aps)), "sd_ap": float(np.std(aps)),
                "minimum_fold_ap": float(min(aps)),
                "mean_p10": float(np.mean([e["overall"]["precision_top10"] for e in evaluations])),
                "supported_unseen_folds": [i+1 for i in supported],
                "supported_unseen_mean_ap": float(np.mean([evaluations[i]["resource1"]["unseen"]["average_precision"] for i in supported])) if supported else None})
    selected = choose_candidate(candidates)
    save(path("_selection.json"), {"plan_sha256": sha(path("_plan.json")),
        "selected": {k: selected[k] for k in ("method", "cat_weight", "xgb_weight", "mean_ap", "mean_p10", "supported_unseen_mean_ap")},
        "candidates": candidates, "inner_complementarity": complementary,
        "training_only_selection": True, "main_validation_scores_accessed": False})
    unchanged(hashes)
    print(json.dumps({"selected": read(path("_selection.json"))["selected"], "new_model_fits": 0}), flush=True)


def final():
    if path("_results.json").exists() or path("_report.md").exists() or (OUT/"selected_validation_predictions.parquet").exists():
        raise FileExistsError("Selected blend already evaluated; refusing another outer evaluation")
    plan, selection = read(path("_plan.json")), read(path("_selection.json"))
    if sha(path("_plan.json")) != selection["plan_sha256"]:
        raise ValueError("Plan changed after training-only choice")
    unchanged(plan["input_sha256"])
    reference = read(ROOT/"reports/v3_business_context_results.json")
    train, validation = load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet", reference["results"]["V2"]["feature_columns"])
    train, validation = train.reset_index(drop=True), validation.reset_index(drop=True)
    if case_hash(train) != reference["partition_hashes"]["train"] or case_hash(validation) != reference["partition_hashes"]["validation"]:
        raise ValueError("Frozen partition case IDs/order changed")
    a = pd.read_parquet(ROOT/"data/processed/v3_paired_validation_predictions.parquet", columns=["case_id", "prediction_time", "validation_label", "score_v3"])
    b = pd.read_parquet(XGB_CACHE/"xgb_depth4_sqrt_validation_predictions.parquet")
    y = validation.label_future_event.to_numpy()
    validate_aligned(a, b, validation.case_id, y, "validation_label", "validation_label")
    for frame in (a, b):
        if not frame.prediction_time.reset_index(drop=True).equals(validation.prediction_time):
            raise ValueError("Prediction timestamp mismatch")
    raw_cat, raw_xgb = a.score_v3.to_numpy(), b.score.to_numpy()
    cat_metrics, xgb_metrics = score_metrics(y, raw_cat), score_metrics(y, raw_xgb)
    if not np.isclose(cat_metrics["average_precision"], reference["results"]["V3-event-context"]["validation_metrics"]["pr_auc"], atol=TOL, rtol=0):
        raise ValueError("Saved CatBoost outer AP does not reproduce")
    previous_xgb = read(ROOT/"reports/v3_architecture_benchmark_results.json")
    previous_xgb = next(item for item in previous_xgb["results"] if item["selection"]["setting"]["family"] == "xgboost")
    if not np.isclose(xgb_metrics["average_precision"], previous_xgb["metrics"]["average_precision"], atol=TOL, rtol=0):
        raise ValueError("Saved XGBoost outer AP does not reproduce")
    selected = selection["selected"]
    scores = blend(raw_cat, raw_xgb, selected["cat_weight"], selected["method"])
    status = identity_status(resources(train), resources(validation))
    measured = {"catboost": {"overall": cat_metrics, "resource1": group_metrics(y, raw_cat, status)},
                "xgboost": {"overall": xgb_metrics, "resource1": group_metrics(y, raw_xgb, status)},
                "selected": {"overall": score_metrics(y, scores), "resource1": group_metrics(y, scores, status)}}
    scored = validation[["case_id", "prediction_time"]].copy()
    scored["validation_label"], scored["cat_score"], scored["xgb_score"], scored["ensemble_score"] = y, raw_cat, raw_xgb, scores
    scored["resource1_status"] = status
    score_file = OUT/"selected_validation_predictions.parquet"
    scored.to_parquet(score_file, index=False)
    result = {"plan": plan, "selection": selection, "outer_metrics": measured,
        "outer_base_model_complementarity": agreement(y, raw_cat, raw_xgb),
        "selected_top10_agreement_with_cat": agreement(y, raw_cat, scores),
        "selected_top10_agreement_with_xgb": agreement(y, raw_xgb, scores),
        "prediction_file_sha256": sha(score_file), "selection_file_sha256": sha(path("_selection.json")),
        "selected_outer_blend_evaluations": 1, "alternative_outer_blends_evaluated": 0,
        "new_model_fits": 0, "held_out_test_labels_accessed": False,
        "claim_limit": "Reused historical validation, not independent confirmation; no outer-driven weight changes or score calibration."}
    unchanged(plan["input_sha256"])
    save(path("_results.json"), result)
    write_report(result)
    print(json.dumps({"selected": selected, "outer_metrics": measured}, indent=2), flush=True)


def write_report(result):
    selected = result["selection"]["selected"]
    lines = ["# Frozen V3 CatBoost + XGBoost ensemble", "",
        "All blending choices used original training cases only. Main validation is historically reused, not independent confirmation. No held-out test rows/labels, parameter changes, new base-model fits, feature changes or deployment edits.", "",
        "## Complementarity on training-only folds", "",
        "| Fold | Pearson | Spearman | Top-10% shared / k | Shared positive hits | Cat-only positive hits | XGB-only positive hits |", "|---|---:|---:|---:|---:|---:|---:|"]
    for f in result["selection"]["inner_complementarity"]:
        lines.append(f'| {f["fold"]} | {f["pearson_score_correlation"]:.4f} | {f["spearman_rank_correlation"]:.4f} | {f["top10_shared_cases"]}/{f["top10_k_each_model"]} | {f["shared_top10_positive_cases"]} | {f["cat_only_top10_positive_cases"]} | {f["xgb_only_top10_positive_cases"]} |')
    lines += ["", "Top-decile k=ceil(0.1×cohort cases), stable descending order retaining frozen case ordering for ties. Unique positive hits refer to case sets, not event counts. Jaccard, Kendall tau-b, union recall, score distributions and all counts are in JSON.", "",
        "## Prespecified blend comparison", "", "| Method | Cat / XGB | Mean AP | Fold APs | Mean P@10 | Supported unseen AP* | Fold AP wins vs Cat | Eligible |", "|---|---:|---:|---|---:|---:|---:|---|"]
    for c in result["selection"]["candidates"]:
        aps='/'.join(f'{f["overall"]["average_precision"]:.4f}' for f in c["folds"])
        unseen=f'{c["supported_unseen_mean_ap"]:.4f}' if c["supported_unseen_mean_ap"] is not None else "none"
        lines.append(f'| {c["method"]} | {c["cat_weight"]:.2f}/{c["xgb_weight"]:.2f} | {c["mean_ap"]:.5f} | {aps} | {c["mean_p10"]:.5f} | {unseen} | {c["fold_ap_wins_vs_cat"]} | {c["eligible"]} |')
    lines += ["", "*Only fold 1 has >=200 cases and >=20 positives/negatives among unseen resources: 413 cases/35 positives. Folds 2/3 have 464/13 and 94/1; their metrics are descriptive only. No claim of replicated robust unseen performance.", "",
        result["plan"]["selection_rule"], "",
        "Raw blends are convex sums of uncalibrated raw scores. Rank blends use (average rank−0.5)/n separately for each model over the complete fixed evaluation cohort, with midranks for ties. Rank normalization uses no labels. It is batch-relative and cannot be interpreted as a calibrated probability or stable standalone case score. Inner normalization is within each fold; outer normalization uses all 42,532 validation cases together, before subgroup analysis. No alternative weights are evaluated on main validation.", "",
        f'Selected before loading main-validation scores: **{selected["method"]}, {selected["cat_weight"]:.0%} CatBoost / {selected["xgb_weight"]:.0%} XGBoost**.', "",
        "## Single selected main-validation comparison", "",
        "| Model | AP | ROC-AUC | P@5% | P@10% | Recall@10% | Seen resource-1 AP | Unseen resource-1 AP |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in result["outer_metrics"].items():
        metrics=row["overall"]
        values=' | '.join(f'{metrics[k]:.6f}' for k in ("average_precision", "roc_auc", "precision_top5", "precision_top10", "recall_top10"))
        lines.append(f'| {name} | {values} | {row["resource1"]["seen"]["average_precision"]:.6f} | {row["resource1"]["unseen"]["average_precision"]:.6f} |')
    pair=result["outer_base_model_complementarity"]
    lines += ["", f'Base-model outer top-decile overlap: {pair["top10_shared_cases"]}/{pair["top10_k_each_model"]} ({pair["top10_overlap_fraction"]:.2%}); Jaccard {pair["top10_jaccard"]:.4f}. Shared positives {pair["shared_top10_positive_cases"]}; Cat-only positives {pair["cat_only_top10_positive_cases"]}; XGB-only positives {pair["xgb_only_top10_positive_cases"]}. Positive coverage of the union is descriptive: the union reviews more cases than a single top decile.', "",
        "## Protocol and reproduction", "",
        "Frozen CatBoost: 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced, seed 42, has_time=True. Frozen XGBoost: depth 4, 500 trees, learning rate 0.04, L2=10, min_child_weight=5, subsample=0.8, colsample_bytree=0.9, square-root class weighting, seed 42. All 27 original V3 features and native training-only category handling are unchanged.", "",
        "Reuse verified saved predictions from the same three label-mature temporal folds: March 16–22, March 22–28 and March 28–April 2 (end exclusive). Fit sets contain 3,162/6,403/10,367 cases with labels mature strictly before evaluation starts. Evaluation windows contain 4,144/3,860/2,652 cases and never overlap. Original case IDs, labels, groups, 60-day maturity, column order, raw prefix source and cached prediction hashes are checked. Macro means do not pool incomparable raw score scales from different fitted folds.", "",
        "No refit was necessary: both complete-original-training prediction sets already existed and their configurations, source hashes, IDs/labels/timestamps and overall AP were verified. No calibration or main-validation fitting occurred. Selection was persisted before loading main-validation score rows. Only the chosen blend was evaluated, along with the two frozen endpoints for reference and requested complementarity.", "",
        "Run Python 3.12 with requirements-catboost.txt (this score-only code requires no PyTorch/XGBoost runtime): python -B -m src.models.ensemble_cat_xgb_v3 --stage inner, then --stage final. Required frozen input paths and SHA-256 values are recorded in the plan. Outputs refuse overwrite; rerun in a fresh output location/checkout. Research per-case output is under data/processed/v3_cat_xgb_ensemble/, which is Git-ignored.", "",
        "The small January fit sets/March inner windows cannot reproduce later resource churn. Main validation covers June–August only; no September/October shift evaluation is claimed. Validation has been repeatedly reused and the historical test was inspected previously. These are exploratory point estimates, not independent confirmation, statistical significance or probability calibration. No commits/pushes or edits to existing artifacts, source data, feature builders, dashboards or Aslı's files."]
    with path("_report.md").open("x") as stream:
        stream.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["inner", "final"], required=True)
    args=parser.parse_args()
    inner() if args.stage == "inner" else final()
