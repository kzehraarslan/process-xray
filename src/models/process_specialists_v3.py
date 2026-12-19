"""Two process specialists, fixed CatBoost, training-only routing selection.

Python 3.12 + requirements-catboost.txt:
  python -B -m src.models.process_specialists_v3 --stage inner
  python -B -m src.models.process_specialists_v3 --stage final
Uses frozen global predictions. Only new specialist models/artifacts are written.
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
from src.models.optimize_catboost_v3 import (
    ROOT, case_hash, identity_status, load_training_only, native_context, score_metrics, sha, temporal_folds,
)
from src.models.train_catboost_v2 import CONFIG, load_train_validation
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context

OUT = ROOT/"data/processed/v3_process_specialists"
PREFIX = ROOT/"reports/v3_process_specialists"
MIN_CASES, MIN_POSITIVES, MIN_NEGATIVES = 200, 20, 20
CONSERVATIVE_SHARE = .25
TOL = 1e-12


def path(suffix):
    return PREFIX.with_name(PREFIX.name+suffix)


def read(file):
    return json.loads(Path(file).read_text())


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def supported(y):
    y = np.asarray(y)
    return bool(len(y) >= MIN_CASES and np.sum(y == 1) >= MIN_POSITIVES and np.sum(y == 0) >= MIN_NEGATIVES)


def balanced_ratio(y):
    y = np.asarray(y)
    if not np.isin(y, [0, 1]).all() or not 0 < y.sum() < len(y):
        raise ValueError("Both binary classes required for weight normalization")
    return float((len(y)-y.sum())/y.sum())


def normalize_specialist(scores, global_ratio, specialist_ratio):
    """Map weighted-loss odds to the frozen GLOBAL weighting reference.

    Ideal weighted logloss has odds w1/w0 times unweighted odds. Thus specialist
    odds multiply by global_ratio/specialist_ratio. No eval labels/distributions,
    clipping epsilon, calibration model or validation-derived parameters. Real
    CatBoost scores remain uncalibrated: this corrects a known weighting effect,
    not every calibration error or temporal distribution shift.
    """
    p = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Scores must be finite within [0,1]")
    if not np.isfinite([global_ratio, specialist_ratio]).all() or min(global_ratio, specialist_ratio) <= 0:
        raise ValueError("Class-weight ratios must be finite and positive")
    ratio = global_ratio/specialist_ratio
    return ratio*p/(1-p+ratio*p)


def routed_scores(global_scores, normalized_specialists, transitions, share):
    if not 0 <= share <= 1:
        raise ValueError("Specialist share outside [0,1]")
    result = np.asarray(global_scores, dtype=np.float64).copy()
    transitions = np.asarray(transitions)
    for transition, scores in normalized_specialists.items():
        mask = transitions == transition
        values = np.asarray(scores, dtype=np.float64)
        if values.shape != (int(mask.sum()),) or not np.isfinite(values).all():
            raise ValueError("Specialist predictions do not align with cohort")
        result[mask] = (1-share)*result[mask]+share*values
    return result


def prefix_events(base):
    return pd.read_parquet(ROOT/"data/processed/events_clean.parquet",
        columns=["case_id", "event_order", "event_time", "resource", "cum_net_worth_eur"],
        filters=[("event_order", "<=", 2), ("case_id", "in", base.case_id.tolist())])


def training_data(reference):
    base = load_training_only(ROOT/"data/processed/prefix_features_v2.parquet", reference["results"]["V2"]["feature_columns"]).reset_index(drop=True)
    if len(base) != 53408 or int(base.label_future_event.sum()) != 2835 or case_hash(base) != reference["partition_hashes"]["train"]:
        raise ValueError("Original training cases/labels differ")
    events = prefix_events(base)
    v3 = build_context_v3(base, events)
    pd.testing.assert_frame_equal(v3[list(base)], base, check_exact=True)
    X = native_context(base, v3, reference["results"]["V2"]["feature_columns"])
    if list(X) != reference["results"]["V3-event-context"]["feature_columns"]:
        raise ValueError("Original 27-feature schema differs")
    return base, events, X


def identify_cohorts(base):
    """Derive transition text from actual frozen feature values, never aliases."""
    counts = base.featB_last2_transition.value_counts()
    result = {}
    for name, activity in (("invoice", "Vendor creates invoice"), ("goods_receipt", "Record Goods Receipt")):
        mask = base.featA_first_activity.eq("Create Purchase Order Item") & base.featA_last_activity.eq(activity)
        values = base.loc[mask, "featB_last2_transition"].unique().tolist()
        if len(values) != 1:
            raise ValueError("Ambiguous or absent observed transition: "+name)
        transition = str(values[0])
        result[name] = {"transition": transition, **cohort_counts(base.label_future_event[mask]),
                        "training_frequency_rank": int(list(counts.index).index(transition)+1)}
    if sorted(c["training_frequency_rank"] for c in result.values()) != [1, 2]:
        raise ValueError("Requested invoice/goods cohorts are not the two dominant observed transitions")
    return result


def cohort_counts(y):
    y = np.asarray(y)
    return {"cases": len(y), "positives": int(y.sum()), "negatives": int(len(y)-y.sum()),
            "positive_prevalence": float(y.mean()) if len(y) else None, "specialist_supported": supported(y)}


def fit_specialist(A, y):
    if not supported(y):
        raise ValueError("Specialist lacks prespecified class support")
    model = catboost.CatBoostClassifier(**CONFIG)
    start = perf_counter()
    model.fit(A, y, cat_features=categorical_columns(A.columns))
    return model, perf_counter()-start


def evaluate(y, scores, fit_X, eval_X, transitions, cohorts):
    status = identity_status(fit_X.ctxV3_resource_1, eval_X.ctxV3_resource_1)
    return {"overall": score_metrics(y, scores),
            "resource1": {name: score_metrics(y[status == name], scores[status == name])
                          for name in ("seen", "unseen", "missing") if (status == name).any()},
            "cohorts": {name: score_metrics(y[np.asarray(transitions) == cohort["transition"]], scores[np.asarray(transitions) == cohort["transition"]])
                        for name, cohort in cohorts.items()}}


def summarize(name, share, records):
    aps = [r["overall"]["average_precision"] for r in records]
    stable = [r["resource1"]["unseen"] for r in records if "unseen" in r["resource1"] and not r["resource1"]["unseen"]["unstable"]]
    return {"name": name, "specialist_share": share, "folds": records,
            "mean_ap": float(np.mean(aps)), "sd_ap": float(np.std(aps)),
            "mean_p10": float(np.mean([r["overall"]["precision_top10"] for r in records])),
            "supported_unseen_folds": len(stable),
            "supported_unseen_ap": float(np.mean([r["average_precision"] for r in stable])) if stable else None}


def select_candidate(baseline, variants):
    eligible = []
    for candidate in variants:
        candidate["ap_fold_wins"] = sum(a["overall"]["average_precision"] > b["overall"]["average_precision"]+TOL
                                        for a,b in zip(candidate["folds"],baseline["folds"]))
        unseen_ok = candidate["supported_unseen_folds"] >= 1 and baseline["supported_unseen_folds"] >= 1
        unseen_ok = unseen_ok and candidate["supported_unseen_ap"] >= baseline["supported_unseen_ap"]-TOL
        candidate["joint_guard_passed"] = bool(candidate["mean_ap"] > baseline["mean_ap"]+TOL
            and candidate["mean_p10"] >= baseline["mean_p10"]-TOL and candidate["ap_fold_wins"] >= 2 and unseen_ok)
        if candidate["joint_guard_passed"]:
            eligible.append(candidate)
    # One requested process-aware outer check even if no guard passes; then
    # explicitly exploratory, never a claim of a robust winner or deployment.
    return sorted(eligible or variants, key=lambda c: (-c["mean_ap"],-c["mean_p10"],c["sd_ap"],c["specialist_share"]))[0]


def inputs():
    names = ["data/processed/prefix_features_v2.parquet", "data/processed/events_clean.parquet",
        "data/processed/v3_paired_validation_predictions.parquet", "data/processed/best_baseline_model_v2.joblib",
        "data/processed/v3_catboost_optimization/inner_predictions.parquet", "reports/v3_business_context_results.json",
        "reports/v3_catboost_optimization_plan.json", "reports/v3_catboost_optimization_selection.json",
        "src/features/build_context_v3.py", "src/features/build_prefixes_v2.py", "src/models/train_catboost_v2.py",
        "src/models/train_baseline_v2.py", "src/models/optimize_catboost_v3.py"]
    return {name: sha(ROOT/name) for name in names}


def unchanged(hashes):
    for name, digest in hashes.items():
        if sha(ROOT/name) != digest:
            raise ValueError("Existing input changed: "+name)


def inner():
    if OUT.exists() or any(path(s).exists() for s in ("_plan.json","_selection.json","_results.json","_report.md")):
        raise FileExistsError("Specialist outputs exist; refusing overwrite")
    reference = read(ROOT/"reports/v3_business_context_results.json")
    previous_plan = read(ROOT/"reports/v3_catboost_optimization_plan.json")
    previous = read(ROOT/"reports/v3_catboost_optimization_selection.json")
    frozen_global = next(c for c in previous["inner_results"] if c["name"] == "baseline")
    if CONFIG != reference["configuration"] or CONFIG != frozen_global["configuration"] or catboost.__version__ != reference["catboost"]:
        raise ValueError("Frozen global configuration/version differs")
    unchanged(previous_plan["source_and_protected_file_sha256"])
    base, events, X = training_data(reference)
    cohorts = identify_cohorts(base)
    folds = temporal_folds(base)
    if [m for _,_,m in folds] != previous_plan["folds"]:
        raise ValueError("Frozen inner chronological folds differ")
    support = [{"fold": i, "cohorts": {name: cohort_counts(base.label_future_event.iloc[fit].to_numpy()[base.featB_last2_transition.iloc[fit].eq(c["transition"]).to_numpy()])
                 for name,c in cohorts.items()}} for i,(fit,_,_) in enumerate(folds,1)]
    plan = {"configuration": CONFIG, "feature_columns": list(X), "cohorts": cohorts, "inner_cohort_support": support,
        "folds": [m for _,_,m in folds], "minimum_support": {"cases": MIN_CASES,"positives": MIN_POSITIVES,"negatives": MIN_NEGATIVES},
        "variants": {"global": 0.,"specialist_routing": 1.,"conservative": CONSERVATIVE_SHARE},
        "score_normalization": "s = alpha*p/(1-p+alpha*p), alpha=(global_fit_neg/global_fit_pos)/(specialist_fit_neg/specialist_fit_pos). Correct specialist weighted-loss odds to the frozen global Balanced-weight reference; fit counts only. Global scores/fallback unchanged.",
        "normalization_limit": "Removes the known class-weight scale difference under ideal weighted logloss; not empirical probability calibration. Finite-tree shrinkage, in-sample CTR behavior and temporal shift can still cause calibration error. Global ranking metrics below test this fixed normalization, not alternative calibrators.",
        "no_temporal_calibration_leakage": "No Platt/isotonic fit on evaluated fold labels, pooled future folds or main validation. Separate mature nested calibration is sparsely supported given January fit starts and 60-day delay, so only analytical training-count normalization is used.",
        "selection_rule": "Among process-aware variants, prefer higher mean AP, >=2 AP fold wins, no mean P@10 loss and no supported unseen AP loss vs global. Rank passing variants by macro AP, P@10, lower AP SD, lower specialist share. If none passes, freeze the same-ranked best process-aware variant for ONE explicitly exploratory outer comparison; do not promote it as robust.",
        "unseen_support": ">=200 cases, >=20 positives and negatives; only first inner unseen group qualifies (35 positives), later groups 13 and 1 descriptive only. Status is relative to full original fit resources for all models.",
        "fallback": "Non-specialist transitions and unsupported specialist fits use the exact frozen global score.",
        "input_sha256": inputs(), "code_sha256": sha(__file__), "training_case_id_sha256": case_hash(base),
        "outer_validation_loaded_for_selection": False,
        "runtime": {"python": platform.python_version(),"catboost": catboost.__version__,"pandas": pd.__version__}}
    save(path("_plan.json"),plan);OUT.mkdir()
    cache = pd.read_parquet(ROOT/"data/processed/v3_catboost_optimization/inner_predictions.parquet",filters=[("configuration","==","baseline")])
    records = {name: [] for name in plan["variants"]}
    model_records = []
    for i,(fit,val,meta) in enumerate(folds,1):
        A,B=X.iloc[fit],X.iloc[val];y_fit=base.label_future_event.iloc[fit].to_numpy();y=base.label_future_event.iloc[val].to_numpy()
        cached=cache.loc[cache.fold.eq(i)]
        if cached.case_id.tolist()!=base.case_id.iloc[val].tolist() or not np.array_equal(cached.training_label,y):
            raise ValueError("Frozen global scores misaligned")
        g=cached.score.to_numpy()
        if not np.isclose(score_metrics(y,g)["average_precision"],frozen_global["folds"][i-1]["overall"]["average_precision"],atol=TOL,rtol=0):
            raise ValueError("Frozen global inner AP differs")
        normalized={};details={};transitions=base.featB_last2_transition.iloc[val].to_numpy()
        prediction=pd.DataFrame({"case_id":base.case_id.iloc[val].to_numpy(),"training_label":y,"global_score":g})
        for name,c in cohorts.items():
            train_mask=base.featB_last2_transition.iloc[fit].eq(c["transition"]).to_numpy();eval_mask=transitions==c["transition"]
            info={"training":cohort_counts(y_fit[train_mask]),"evaluation":cohort_counts(y[eval_mask])}
            if not supported(y_fit[train_mask]):
                info.update(skipped=True,reason="Insufficient prespecified class/case support; global fallback",fit_seconds=0.)
                details[name]=info;continue
            model,seconds=fit_specialist(A.iloc[np.flatnonzero(train_mask)],y_fit[train_mask])
            raw=model.predict_proba(B.iloc[np.flatnonzero(eval_mask)] )[:,list(model.classes_).index(1)]
            g_ratio,s_ratio=balanced_ratio(y_fit),balanced_ratio(y_fit[train_mask])
            norm=normalize_specialist(raw,g_ratio,s_ratio);normalized[c["transition"]]=norm
            info.update(skipped=False,fit_seconds=seconds,global_weight_ratio=g_ratio,specialist_weight_ratio=s_ratio,
                fitted_class_weights=model.get_all_params().get("class_weights",[]),
                global_same_cases=score_metrics(y[eval_mask],g[eval_mask]),specialist_raw=score_metrics(y[eval_mask],raw),specialist_normalized=score_metrics(y[eval_mask],norm))
            details[name]=info
            prediction[name+"_raw"]=np.nan;prediction[name+"_normalized"]=np.nan
            prediction.loc[eval_mask,name+"_raw"]=raw;prediction.loc[eval_mask,name+"_normalized"]=norm
        for name,share in plan["variants"].items():
            scores=routed_scores(g,normalized,transitions,share)
            records[name].append({"fold":i,**evaluate(y,scores,A,B,transitions,cohorts)})
            prediction[name+"_score"]=scores
        file=OUT/f'fold{i}_predictions.parquet';prediction.to_parquet(file,index=False)
        model_records.append({"fold":i,"specialists":details,"predictions_sha256":sha(file)})
        print(f'fold {i}: '+', '.join(f'{name} AP={rows[-1]["overall"]["average_precision"]:.5f}, P10={rows[-1]["overall"]["precision_top10"]:.5f}' for name,rows in records.items()),flush=True)
    summaries={name:summarize(name,share,records[name]) for name,share in plan["variants"].items()}
    selected=select_candidate(summaries["global"],[summaries["specialist_routing"],summaries["conservative"]])
    save(path("_selection.json"),{"plan_sha256":sha(path("_plan.json")),"strategies":summaries,"inner_specialists":model_records,
        "selected":{k:selected[k] for k in ("name","specialist_share","mean_ap","mean_p10","joint_guard_passed")},
        "selection_used_training_only":True,"main_validation_accessed":False})
    unchanged(plan["input_sha256"])
    print('FROZEN PROCESS-AWARE CHOICE: '+json.dumps(read(path("_selection.json"))["selected"]),flush=True)


def final():
    if path("_results.json").exists() or path("_report.md").exists():
        raise FileExistsError("Process-aware outer evaluation already complete")
    plan,selection=read(path("_plan.json")),read(path("_selection.json"))
    if sha(path("_plan.json"))!=selection["plan_sha256"]:
        raise ValueError("Plan changed after training-only selection")
    unchanged(plan["input_sha256"])
    reference=read(ROOT/"reports/v3_business_context_results.json")
    base,events,X=training_data(reference)
    fitted={};training={}
    for name,c in plan["cohorts"].items():
        mask=base.featB_last2_transition.eq(c["transition"]).to_numpy();y=base.label_future_event.to_numpy()[mask]
        support=cohort_counts(y)
        if not supported(y):
            training[name]={"skipped":True,"training":support};continue
        file,metadata=OUT/f'{name}_specialist.cbm',OUT/f'{name}_specialist.json'
        if metadata.exists():
            info=read(metadata)
            if sha(file)!=info["artifact_sha256"] or info["selection_sha256"]!=sha(path("_selection.json")):
                raise ValueError("Cached specialist changed")
            model=catboost.CatBoostClassifier();model.load_model(str(file))
        else:
            if file.exists():raise FileExistsError("Incomplete specialist checkpoint")
            model,seconds=fit_specialist(X.iloc[np.flatnonzero(mask)],y);model.save_model(str(file))
            info={"skipped":False,"training":support,"fit_seconds":seconds,"artifact_sha256":sha(file),
                "selection_sha256":sha(path("_selection.json")),"fitted_parameters":model.get_all_params(),
                "global_weight_ratio":balanced_ratio(base.label_future_event),"specialist_weight_ratio":balanced_ratio(y),"feature_columns":list(X)}
            save(metadata,info)
        fitted[name]=model;training[name]=info
    # All model/normalizer choices are fixed before first main-validation access.
    train,validation=load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet",reference["results"]["V2"]["feature_columns"])
    train,validation=train.reset_index(drop=True),validation.reset_index(drop=True)
    pd.testing.assert_frame_equal(base,train,check_exact=True)
    aug_train,aug_val=verified_context(train,validation,pd.concat([events,prefix_events(validation)],ignore_index=True),reference["partition_hashes"])
    B=native_context(validation,aug_val,reference["results"]["V2"]["feature_columns"])
    baseline=pd.read_parquet(ROOT/"data/processed/v3_paired_validation_predictions.parquet",columns=["case_id","prediction_time","validation_label","score_v3"])
    y=validation.label_future_event.to_numpy();g=baseline.score_v3.to_numpy();transitions=validation.featB_last2_transition.to_numpy()
    if baseline.case_id.tolist()!=validation.case_id.tolist() or not np.array_equal(baseline.validation_label,y) or not baseline.prediction_time.reset_index(drop=True).equals(validation.prediction_time):
        raise ValueError("Frozen global main-validation predictions differ")
    if not np.isclose(score_metrics(y,g)["average_precision"],reference["results"]["V3-event-context"]["validation_metrics"]["pr_auc"],atol=TOL,rtol=0):
        raise ValueError("Frozen global AP does not reproduce")
    file=OUT/"selected_validation_predictions.parquet";normalized={};cohort_evidence={}
    scored=pd.read_parquet(file) if file.exists() else baseline.copy()
    if file.exists() and (scored.case_id.tolist()!=validation.case_id.tolist() or not np.array_equal(scored.validation_label,y)):
        raise ValueError("Cached process-aware predictions differ")
    for name,c in plan["cohorts"].items():
        mask=transitions==c["transition"];info={"training":training[name]["training"],"validation":cohort_counts(y[mask])}
        if name not in fitted:
            info.update(skipped=True);cohort_evidence[name]=info;continue
        raw_col,norm_col=name+"_raw",name+"_normalized"
        if file.exists():
            raw=scored.loc[mask,raw_col].to_numpy();norm=scored.loc[mask,norm_col].to_numpy()
        else:
            raw=fitted[name].predict_proba(B.iloc[np.flatnonzero(mask)])[:,list(fitted[name].classes_).index(1)]
            norm=normalize_specialist(raw,training[name]["global_weight_ratio"],training[name]["specialist_weight_ratio"])
            scored[raw_col]=np.nan;scored[norm_col]=np.nan;scored.loc[mask,raw_col]=raw;scored.loc[mask,norm_col]=norm
        normalized[c["transition"]]=norm
        info.update(skipped=False,global_same_cases=score_metrics(y[mask],g[mask]),specialist_raw=score_metrics(y[mask],raw),
                    specialist_normalized=score_metrics(y[mask],norm));cohort_evidence[name]=info
    selected=selection["selected"];scores=routed_scores(g,normalized,transitions,selected["specialist_share"])
    if file.exists():
        if not np.array_equal(scores,scored.selected_score):raise ValueError("Cached selected routing differs")
    else:
        scored["selected_score"]=scores;scored["transition"]=transitions;scored.to_parquet(file,index=False)
    outer={"global":evaluate(y,g,X,B,transitions,plan["cohorts"]),"selected":evaluate(y,scores,X,B,transitions,plan["cohorts"])}
    result={"plan":plan,"selection":selection,"full_specialist_training":training,"outer_metrics":outer,"outer_cohort_evidence":cohort_evidence,
        "delta_vs_global":{k:outer["selected"]["overall"][k]-outer["global"]["overall"][k] for k in ("average_precision","roc_auc","precision_top5","precision_top10","recall_top10")},
        "selected_outer_strategy_evaluations":1,"alternative_outer_strategies_evaluated":0,
        "validation_case_id_sha256":case_hash(validation),"prediction_file_sha256":sha(file),
        "selection_sha256":sha(path("_selection.json")),"held_out_test_labels_accessed":False,
        "claim_limit":"Reused historical validation, not independent confirmation; no new variants or parameter changes after outer access."}
    unchanged(plan["input_sha256"]);save(path("_results.json"),result);write_report(result)
    print(json.dumps({"selected":selected,"outer_metrics":outer,"cohort_evidence":cohort_evidence},indent=2),flush=True)


def write_report(r):
    lines=["# V3 process-aware CatBoost specialists", "", "Exact event-2 prediction task, 60-day target, original 27 features, frozen configuration and partitions. No held-out labels, future attributes, hyperparameter search or changes to existing artifacts.","",
        "## Actual cohorts and support", "", "| Cohort / observed transition | Training cases | Training positives | Prevalence |", "|---|---:|---:|---:|"]
    for name,c in r["plan"]["cohorts"].items():lines.append(f'| {name}: {c["transition"]} | {c["cases"]:,} | {c["positives"]:,} | {c["positive_prevalence"]:.5f} |')
    lines += ["", "Both full cohorts support specialists. The earliest inner Goods Receipt fit has 517 cases and only 18 positives, so that specialist was skipped and global scores retained. Invoice inner fits have 43/99/191 positives; later Goods Receipt fits have 52/109. Minimum support was fixed at 200 cases, 20 positives and 20 negatives. Counts/positives for every fit/evaluation are saved.","",
        "## Score comparability", "", r["plan"]["score_normalization"], "", r["plan"]["normalization_limit"], "",
        "The formula follows weighted-logloss optimal odds: weighted odds = class-weight ratio × unweighted odds. Thus the training-derived ratio change removes the known specialist/global weighting discrepancy before routing/blending. Global scores are unchanged; specialists remain uncalibrated. No outcome-derived calibration or quantile fit on evaluated cohorts was performed. No claim of reliable probability calibration is made.","",
        "## Training-only strategy selection", "", "| Strategy | Mean AP | Fold APs | Mean P@10 | Supported unseen AP* | AP fold wins | Joint guard |", "|---|---:|---|---:|---:|---:|---|"]
    for name,c in r["selection"]["strategies"].items():
        aps='/'.join(f'{f["overall"]["average_precision"]:.5f}' for f in c['folds'])
        unseen=f'{c["supported_unseen_ap"]:.5f}' if c['supported_unseen_ap'] is not None else 'none'
        lines.append(f'| {name} | {c["mean_ap"]:.5f} | {aps} | {c["mean_p10"]:.5f} | {unseen} | {c.get("ap_fold_wins","reference")} | {c.get("joint_guard_passed","reference")} |')
    chosen=r['selection']['selected']
    lines += ["", "Global only; normalized specialist routing on the two supported cohorts with global fallback elsewhere; and fixed 75% global + 25% normalized specialist on those cohorts. No other mixture weights or routing gates were tested.","",
        "*Only the first inner unseen-resource subgroup has adequate metric support (413 cases/35 positives); others have 464/13 and 94/1. These are weak robustness evidence, not replicated generalization confirmation.","",
        r['plan']['selection_rule'],"",f'Pre-outer choice: **{chosen["name"]}**, specialist share {chosen["specialist_share"]:.0%}; joint guard passed: **{chosen["joint_guard_passed"]}**.',"",
        "## One chosen main-validation evaluation", "", "| Strategy | AP | ROC-AUC | P@5% | P@10% | Recall@10% | Seen resource-1 AP | Unseen resource-1 AP |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,c in r['outer_metrics'].items():
        vals=' | '.join(f'{c["overall"][k]:.6f}' for k in ('average_precision','roc_auc','precision_top5','precision_top10','recall_top10'))
        lines.append(f'| {name} | {vals} | {c["resource1"]["seen"]["average_precision"]:.6f} | {c["resource1"]["unseen"]["average_precision"]:.6f} |')
    lines += ["", "| Cohort: same validation cases | Cases / positives | Prevalence | Global AP | Specialist AP | Selected AP |", "|---|---:|---:|---:|---:|---:|"]
    for name,e in r['outer_cohort_evidence'].items():
        a=e['validation'];specialist=e.get('specialist_normalized',{}).get('average_precision')
        specialist_text=f'{specialist:.6f}' if specialist is not None else 'skipped'
        global_ap=r['outer_metrics']['global']['cohorts'][name]['average_precision']
        lines.append(f'| {name} | {a["cases"]:,} / {a["positives"]:,} | {a["positive_prevalence"]:.6f} | {global_ap:.6f} | {specialist_text} | {r["outer_metrics"]["selected"]["cohorts"][name]["average_precision"]:.6f} |')
    lines += ["", "Specialist-only cohort AP measures the same raw/normalized within-cohort ordering; selected AP includes the fixed mixture if chosen. Raw/normalized component metrics are descriptive on the already scored component cases, not an additional overall main-validation strategy search. All per-cohort scores/prevalence and resource subgroup counts are in JSON. Missing resources are separate; seen/unseen uses the entire original global training resource vocabulary consistently.","",
        "## Reproduction and limits", "",
        "Python 3.12 + requirements-catboost.txt: python -B -m src.models.process_specialists_v3 --stage inner, then --stage final. Frozen CatBoost 1.2.10 uses 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced, seed 42, has_time=True, Plain boosting, CPU/thread_count=1. Every specialist retains all 27 original features, including cohort-constant columns; class weights/normalizer use that fit's counts only. No eval_set or early stopping.","",
        "Original chronological inner folds are reused: March 16–22, March 22–28, March 28–April 2, end exclusive. All fit labels mature strictly before evaluation starts; cases/groups are isolated. Global baseline scores were reused with exact ID/label and AP checks. Only supported specialist fits are new. Full specialist fits complete before main validation is loaded; only the chosen overall strategy is evaluated. No nested label calibrator is fitted because earlier mature calibration support is scarce; analytical training-count scaling avoids using later inner-fold labels before maturity.","",
        "Native categorical processing and all 27 inputs remain prediction-time-safe under existing V3 provenance checks; inherited V2 trace-field caveats are unchanged. Small specialist fits can overfit; normalization is not a guarantee against distribution drift. Main validation is June–August and does not establish September-shift generalization. Validation has been repeatedly reused and historical test inspected previously; these results are not independent confirmation.","",
        "New private models, metadata and score tables: data/processed/v3_process_specialists/. Source/split/config/code hashes, support decisions, per-fold metrics, class weights and timings are recorded in plan/selection/results JSON. Existing V2/V3/V4 code, models, datasets, dashboard and Aslı handoff are preserved. Outputs refuse overwrite; completed specialist checkpoints can be resumed without retraining. No commit or push."]
    with path('_report.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['inner','final'],required=True)
    args=parser.parse_args();inner() if args.stage=='inner' else final()
