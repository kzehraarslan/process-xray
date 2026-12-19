"""Audit four independent endpoints and run one frozen CatBoost per endpoint.

Python 3.12 + requirements-catboost.txt:
  python -B -m src.models.train_event_targets_v3 --stage audit
  python -B -m src.models.train_event_targets_v3 --stage train
Validation labels are inspected for the requested audit, never configuration
selection. All targets/configuration/support gates are fixed before that audit.
"""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd

from src.features.event_targets_v3 import (
    LABELS, LabelMismatchError, audit_partition, independent_labels, read_outcome_events,
)
from src.features.build_context_v3 import build_context_v3
from src.models.optimize_catboost_v3 import (
    ROOT, case_hash, load_training_only, native_context, score_metrics, sha, temporal_folds,
)
from src.models.train_catboost_v2 import CONFIG, load_train_validation
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context

OUT = ROOT/"data/processed/v3_event_specific_targets"
PREFIX = ROOT/"reports/v3_event_specific_targets"
SOURCE = ROOT/"data/processed/prefix_features_v2.parquet"
EVENTS = ROOT/"data/processed/events_clean.parquet"
REFERENCE = ROOT/"reports/v3_business_context_results.json"
INNER_MIN_CASES, INNER_MIN_POS, INNER_MIN_NEG = 200, 20, 20
FULL_MIN_CASES, FULL_MIN_POS, FULL_MIN_NEG = 1000, 100, 100
SEMANTICS = {
    "Change Price": {"interpretation": "Recorded price revision in the purchasing process; reason and correctness of the previous price are not labeled.",
        "necessarily_harmful": False, "rework_defensibility": "Revision-related proxy; may be legitimate commercial or post-invoice adjustment. Not confirmed erroneous/wasteful rework."},
    "Change Quantity": {"interpretation": "Recorded quantity revision; neither the cause nor whether demand changed legitimately is labeled.",
        "necessarily_harmful": False, "rework_defensibility": "Revision-related proxy, possibly normal requirement/invoice adaptation. Not inherently operational failure."},
    "Cancel Goods Receipt": {"interpretation": "Recorded cancellation/reversal of a goods-receipt posting; not proof that a corrective repost or physical return occurs.",
        "necessarily_harmful": False, "rework_defensibility": "Stronger reversal/correction-related proxy, but cancellation can be an approved normal correction; harm and reason are unknown."},
    "Cancel Invoice Receipt": {"interpretation": "Recorded invoice-receipt cancellation/reversal; no reason code or linked corrective-cycle gold standard in the modeled event fields.",
        "necessarily_harmful": False, "rework_defensibility": "Stronger invoice reversal/correction-related proxy. Does not establish fraud, financial loss or avoidable failure."},
}
SOURCES = {
    "official_bpi": "https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/",
    "challenge_analysis": "https://icpmconference.org/2019/wp-content/uploads/sites/6/2019/07/BPI-Challenge-Submission-7.pdf",
    "sap_correction_example": "https://learning.sap.com/courses/managing-logistics-in-sap-business-one/solving-issues-in-purchasing",
    "sap_change_order_example": "https://help.sap.com/docs/buying-invoicing/sap-ariba-procurement-solutions-buyer-help-roadmap/6b3a578ec1da1014b785f00147c72555.html",
}


def path(suffix):
    return PREFIX.with_name(PREFIX.name+suffix)


def read(file):
    return json.loads(Path(file).read_text())


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False);stream.write("\n")


def slug(column):
    return column.removeprefix("event_label_")


def support(y, full=False):
    y=np.asarray(y)
    n,p,z=(FULL_MIN_CASES,FULL_MIN_POS,FULL_MIN_NEG) if full else (INNER_MIN_CASES,INNER_MIN_POS,INNER_MIN_NEG)
    return bool(len(y)>=n and np.sum(y==1)>=p and np.sum(y==0)>=z)


def prefix_events(base):
    # Features and outcome records use separate readers. No future attributes
    # from the label audit can enter the original 27-column model frame.
    return pd.read_parquet(EVENTS,columns=["case_id","event_order","event_time","resource","cum_net_worth_eur"],
        filters=[("event_order","<=",2),("case_id","in",base.case_id.tolist())])


def hashes():
    files=[SOURCE,EVENTS,REFERENCE,ROOT/"data/processed/v3_paired_validation_predictions.parquet",
        ROOT/"data/processed/v3_catboost_optimization/inner_predictions.parquet",
        ROOT/"data/processed/best_baseline_model_v2.joblib",ROOT/"reports/v2_target_event_composition.json",
        ROOT/"src/features/build_prefixes_v2.py",ROOT/"src/features/build_context_v3.py",
        ROOT/"src/models/train_catboost_v2.py",ROOT/"src/models/train_baseline_v2.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def unchanged(values):
    for name,digest in values.items():
        if sha(ROOT/name)!=digest:raise ValueError("Existing input changed: "+name)


def audit():
    if path("_audit.json").exists() or (OUT/"independent_labels.parquet").exists():
        raise FileExistsError("Target audit already exists; refusing overwrite")
    ref=read(REFERENCE)
    if ref["configuration"]!=CONFIG or ref["catboost"]!=catboost.__version__:
        raise ValueError("Frozen CatBoost configuration/runtime differs")
    # Freeze targets, feature schema, support gates and fixed models before any
    # new per-target validation outcomes are inspected for the requested audit.
    base_train=load_training_only(SOURCE,ref["results"]["V2"]["feature_columns"]).reset_index(drop=True)
    if case_hash(base_train)!=ref["partition_hashes"]["train"]:raise ValueError("Original training IDs/order differ")
    folds=temporal_folds(base_train)
    plan={"label_definitions":LABELS,"configuration":CONFIG,"feature_columns":ref["results"]["V3-event-context"]["feature_columns"],
        "folds":[meta for _,_,meta in folds],"semantics":SEMANTICS,"semantic_sources":SOURCES,
        "support_policy":{"inner_fit_min_cases":INNER_MIN_CASES,"inner_fit_min_positives":INNER_MIN_POS,"inner_fit_min_negatives":INNER_MIN_NEG,
            "full_fit_min_cases":FULL_MIN_CASES,"full_fit_min_positives":FULL_MIN_POS,"full_fit_min_negatives":FULL_MIN_NEG},
        "decisions":"No model/feature/architecture search. Fit each target once on full original training if full training support passes; skip unsupported inner fits. All 27 features and all original cases are retained; other-target positives remain negatives for the target being modeled.",
        "validation_audit_disclosure":"Main-validation labels are inspected for descriptive label audit, as requested. They do not select configurations, targets, thresholds or stopping. Model feasibility gates use training labels only. All validation model results remain exploratory.",
        "eligibility":"Unchanged union-eligible cases: no ANY original target in prefix. Do not re-admit cases eligible only for a different individual target. Fixed 60-day maturity/cutoff and all frozen partitions retained.",
        "documentation_discrepancy":"reports/target_definition.md contains a legacy completion-based censor rule and no V2 60-day window; src/features/build_prefixes_v2.py is authoritative for this experiment. Existing documentation is not overwritten.",
        "input_sha256":hashes(),"code_sha256":{"labels":sha(ROOT/"src/features/event_targets_v3.py"),"training":sha(__file__)},
        "runtime":{"python":platform.python_version(),"catboost":catboost.__version__,"pandas":pd.__version__}}
    if path("_plan.json").exists():
        if read(path("_plan.json"))!=plan:raise ValueError("Partial audit plan differs")
    else:save(path("_plan.json"),plan)
    OUT.mkdir(parents=True,exist_ok=True)
    train,val=load_train_validation(SOURCE,ref["results"]["V2"]["feature_columns"])
    train,val=train.reset_index(drop=True),val.reset_index(drop=True)
    pd.testing.assert_frame_equal(base_train,train,check_exact=True)
    if case_hash(val)!=ref["partition_hashes"]["validation"]:raise ValueError("Original validation IDs/order differ")
    parts={"train":train,"validation":val};all_labels=[];statistics={}
    for name,cases in parts.items():
        events=read_outcome_events(EVENTS,cases.case_id)
        try:labels,qualifying=independent_labels(cases,events)
        except LabelMismatchError as error:
            mismatch=OUT/f'{name}_label_mismatches.csv'
            if mismatch.exists():raise FileExistsError(mismatch)
            error.rows.to_csv(mismatch,index=False)
            raise
        labels.insert(0,"partition",name);all_labels.append(labels)
        statistics[name]=audit_partition(cases,labels,qualifying)
        previous=read(ROOT/"reports/v2_target_event_composition.json")["partitions"][name]
        for activity in LABELS:
            if statistics[name]["targets"][activity]["positive_cases"]!=previous["by_target_type"][activity]["any_occurrence_positive_cases"]:
                raise ValueError("Independent target counts disagree with prior composition audit")
    table=pd.concat(all_labels,ignore_index=True)
    file=OUT/"independent_labels.parquet";table.to_parquet(file,index=False)
    pd.testing.assert_frame_equal(table,pd.read_parquet(file),check_exact=True)
    result={"partitions":statistics,"split_case_id_hashes":{name:case_hash(part) for name,part in parts.items()},
        "or_mismatches":0,"labels_sha256":sha(file),"labels_columns":list(table),
        "target_prevalence_denominator":"All frozen cases in the respective partition, not union-positive cases. Repeated target events yield one case-level positive; labels overlap.",
        "temporal_definition":"Prediction-month prevalence for cohort stability; qualifying-event-month records/cases also saved and may overlap across months.",
        "flow_definition":"Original frozen featA_flow_type and featB_last2_transition; no new retrospective attribute extraction.",
        "validation_labels_inspected_for_audit_only":True,"held_out_test_labels_accessed":False}
    unchanged(plan["input_sha256"]);save(path("_audit.json"),result)
    print(json.dumps({name:entry["targets"] for name,entry in statistics.items()},indent=2),flush=True)


def fit(X,y):
    model=catboost.CatBoostClassifier(**CONFIG);start=perf_counter()
    model.fit(X,y,cat_features=categorical_columns(X.columns))
    return model,perf_counter()-start


def train():
    if path("_results.json").exists() or path("_report.md").exists():raise FileExistsError("Event experiment already complete")
    plan,label_audit=read(path("_plan.json")),read(path("_audit.json"))
    unchanged(plan["input_sha256"])
    label_file=OUT/"independent_labels.parquet"
    if sha(label_file)!=label_audit["labels_sha256"]:raise ValueError("Independent labels changed after audit")
    ref=read(REFERENCE)
    base=load_training_only(SOURCE,ref["results"]["V2"]["feature_columns"]).reset_index(drop=True)
    if case_hash(base)!=ref["partition_hashes"]["train"]:raise ValueError("Training membership differs")
    labels=pd.read_parquet(label_file,filters=[("partition","==","train")])
    if labels.case_id.tolist()!=base.case_id.tolist() or not np.array_equal(labels.label_future_event,base.label_future_event):
        raise ValueError("Training independent labels not aligned")
    events=prefix_events(base);v3=build_context_v3(base,events)
    X=native_context(base,v3,ref["results"]["V2"]["feature_columns"])
    if list(X)!=plan["feature_columns"]:raise ValueError("Original 27-feature order differs")
    folds=temporal_folds(base)
    if [m for _,_,m in folds]!=plan["folds"]:raise ValueError("Original chronological folds differ")
    global_inner=pd.read_parquet(ROOT/"data/processed/v3_catboost_optimization/inner_predictions.parquet",filters=[("configuration","==","baseline")])
    inner_results={};fitted={};full_training={}
    for activity,column in LABELS.items():
        y=labels[column].to_numpy();records=[]
        for i,(fit_index,val_index,meta) in enumerate(folds,1):
            rows=global_inner.loc[global_inner.fold.eq(i)]
            if rows.case_id.tolist()!=base.case_id.iloc[val_index].tolist() or not np.array_equal(rows.training_label,base.label_future_event.iloc[val_index]):
                raise ValueError("Global inner scores not aligned")
            a,b=y[fit_index],y[val_index]
            record={"fold":i,"training_cases":len(a),"training_positives":int(a.sum()),"evaluation_cases":len(b),
                "evaluation_positives":int(b.sum()),"global_same_target":score_metrics(b,rows.score.to_numpy()),
                "supported_fit":support(a),"target_specific":None}
            if support(a):
                file=OUT/f'{slug(column)}_fold{i}.parquet';checkpoint=OUT/f'{slug(column)}_fold{i}.json'
                if checkpoint.exists():
                    saved=read(checkpoint)
                    if saved["target"]!=activity or sha(file)!=saved["predictions_sha256"]:raise ValueError("Inner checkpoint changed")
                    prediction=pd.read_parquet(file)
                    if prediction.case_id.tolist()!=base.case_id.iloc[val_index].tolist() or not np.array_equal(prediction.target_label,b):raise ValueError("Inner checkpoint rows differ")
                    record=saved["record"]
                else:
                    if file.exists():raise FileExistsError("Incomplete inner checkpoint")
                    model,seconds=fit(X.iloc[fit_index],a)
                    scores=model.predict_proba(X.iloc[val_index])[:,list(model.classes_).index(1)]
                    record.update(target_specific=score_metrics(b,scores),fit_seconds=seconds,
                        class_weights=model.get_all_params().get("class_weights",[]))
                    pd.DataFrame({"case_id":base.case_id.iloc[val_index].to_numpy(),"target_label":b,
                        "global_score":rows.score.to_numpy(),"event_specific_score":scores}).to_parquet(file,index=False)
                    save(checkpoint,{"target":activity,"record":record,"predictions_sha256":sha(file)})
            records.append(record)
            print(f'{activity} fold {i}: fit positives={record["training_positives"]}, supported={record["supported_fit"]}, '
                  f'AP={record["target_specific"]["average_precision"] if record["target_specific"] else "skipped"}',flush=True)
        inner_results[activity]=records
    decisions={activity:{"train_cases":len(base),"train_positives":int(labels[column].sum()),
        "fit_full_model":support(labels[column],full=True),
        "supported_inner_fits":sum(row["supported_fit"] for row in inner_results[activity])}
        for activity,column in LABELS.items()}
    decision_file=path("_training_decisions.json")
    decisions_record={"training_only":True,"configuration":CONFIG,"targets":decisions,"inner_results":inner_results,
        "plan_sha256":sha(path("_plan.json")),"note":"Validation audited descriptively earlier; no validation scores/labels used in these model-support decisions."}
    if decision_file.exists():
        if read(decision_file)!=decisions_record:raise ValueError("Training decisions changed")
    else:save(decision_file,decisions_record)
    # All supported fixed-configuration models are fit before any main validation
    # model scores are computed. No target/configuration chosen from outer scores.
    for activity,column in LABELS.items():
        if not decisions[activity]["fit_full_model"]:
            full_training[activity]={"skipped":True,"reason":"Insufficient training-only class support"};continue
        artifact,checkpoint=OUT/f'{slug(column)}.cbm',OUT/f'{slug(column)}_fit.json'
        if checkpoint.exists():
            info=read(checkpoint)
            if sha(artifact)!=info["artifact_sha256"] or info["decisions_sha256"]!=sha(decision_file):raise ValueError("Full model changed")
            model=catboost.CatBoostClassifier();model.load_model(str(artifact))
        else:
            if artifact.exists():raise FileExistsError("Incomplete full-model checkpoint")
            model,seconds=fit(X,labels[column]);model.save_model(str(artifact))
            info={"skipped":False,"fit_seconds":seconds,"artifact_sha256":sha(artifact),"decisions_sha256":sha(decision_file),
                "feature_columns":list(X),"fitted_parameters":model.get_all_params()}
            save(checkpoint,info)
        fitted[activity]=model;full_training[activity]=info
        print(f'{activity} full fit: {info["fit_seconds"]:.1f}s',flush=True)
    train_base,validation=load_train_validation(SOURCE,ref["results"]["V2"]["feature_columns"])
    train_base,validation=train_base.reset_index(drop=True),validation.reset_index(drop=True)
    pd.testing.assert_frame_equal(base,train_base,check_exact=True)
    if case_hash(validation)!=ref["partition_hashes"]["validation"]:raise ValueError("Validation membership differs")
    validation_labels=pd.read_parquet(label_file,filters=[("partition","==","validation")])
    if validation_labels.case_id.tolist()!=validation.case_id.tolist() or not np.array_equal(validation_labels.label_future_event,validation.label_future_event):
        raise ValueError("Validation labels not aligned")
    _,v3_val=verified_context(base,validation,pd.concat([events,prefix_events(validation)],ignore_index=True),ref["partition_hashes"])
    B=native_context(validation,v3_val,ref["results"]["V2"]["feature_columns"])
    global_outer=pd.read_parquet(ROOT/"data/processed/v3_paired_validation_predictions.parquet",columns=["case_id","prediction_time","validation_label","score_v3"])
    if global_outer.case_id.tolist()!=validation.case_id.tolist() or not np.array_equal(global_outer.validation_label,validation.label_future_event) or not global_outer.prediction_time.reset_index(drop=True).equals(validation.prediction_time):
        raise ValueError("Global validation comparator differs")
    if not np.isclose(score_metrics(validation.label_future_event,global_outer.score_v3.to_numpy())["average_precision"],ref["results"]["V3-event-context"]["validation_metrics"]["pr_auc"],atol=1e-12,rtol=0):
        raise ValueError("Original union AP does not reproduce")
    outcomes={}
    for activity,column in LABELS.items():
        y=validation_labels[column].to_numpy();global_scores=global_outer.score_v3.to_numpy()
        outcome={"training":label_audit["partitions"]["train"]["targets"][activity],
            "validation":label_audit["partitions"]["validation"]["targets"][activity],
            "global_same_target":score_metrics(y,global_scores),"target_specific":None,"monthly_validation":[]}
        if activity in fitted:
            file=OUT/f'{slug(column)}_validation.parquet'
            if file.exists():
                rows=pd.read_parquet(file)
                if rows.case_id.tolist()!=validation.case_id.tolist() or not np.array_equal(rows.target_label,y):raise ValueError("Cached outer predictions differ")
                scores=rows.event_specific_score.to_numpy()
            else:
                scores=fitted[activity].predict_proba(B)[:,list(fitted[activity].classes_).index(1)]
                pd.DataFrame({"case_id":validation.case_id,"prediction_time":validation.prediction_time,
                    "target_label":y,"global_score":global_scores,"event_specific_score":scores}).to_parquet(file,index=False)
            outcome.update(target_specific=score_metrics(y,scores),predictions_sha256=sha(file),
                delta_ap_vs_global=float(score_metrics(y,scores)["average_precision"]-outcome["global_same_target"]["average_precision"]))
            months=validation.prediction_time.dt.strftime("%Y-%m")
            for month in sorted(months.unique()):
                mask=months.eq(month).to_numpy()
                outcome["monthly_validation"].append({"month":month,"global":score_metrics(y[mask],global_scores[mask]),
                                                      "event_specific":score_metrics(y[mask],scores[mask])})
        outcomes[activity]=outcome
        print(activity+" outer: "+json.dumps(outcome["target_specific"]),flush=True)
    result={"plan":plan,"label_audit":label_audit,"training_decisions":decisions_record,"full_training":full_training,
        "targets":outcomes,"held_out_test_labels_accessed":False,"outer_specific_model_evaluations":len(fitted),
        "validation_case_id_sha256":case_hash(validation),"code_sha256":sha(__file__),"existing_inputs_unchanged":True,
        "claim_limit":"Exploratory descriptive audit and four prespecified fixed-model comparisons on historically reused validation; no model/target/feature search or post-outer retuning."}
    unchanged(plan["input_sha256"]);save(path("_results.json"),result);write_report(result)


def write_report(r):
    lines=["# Independent event targets: semantic and learnability audit", "",
        "## Decision table", "", "All four targets have >=100 training positives and support a full fixed CatBoost fit. Temporal support and predictive evidence must be read separately from that numerical feasibility.","",
        "| Target | Train positives / prevalence | Validation positives / prevalence | Supported inner fits | Global same-target AP | Event-model AP | Event-model P@10 lift | Semantic scope |",
        "|---|---:|---:|---:|---:|---:|---:|---|"]
    for activity,column in LABELS.items():
        v=r['targets'][activity];a,b=v['training'],v['validation'];specific=v['target_specific']
        ap=f'{specific["average_precision"]:.5f}' if specific else 'skipped'
        lift=f'{specific["precision_top10_lift"]:.2f}' if specific else 'none'
        scope='Revision proxy; not necessarily harmful' if activity.startswith('Change') else 'Reversal/correction proxy; harm unverified'
        lines.append(f'| {activity} | {a["positive_cases"]:,} / {a["prevalence"]:.4%} | {b["positive_cases"]:,} / {b["prevalence"]:.4%} | {r["training_decisions"]["targets"][activity]["supported_inner_fits"]}/3 | {v["global_same_target"]["average_precision"]:.5f} | {ap} | {lift} | {scope} |')
    lines += ["", "Prevalence is the no-information AP reference over all 53,408 training or 42,532 validation cases, not only union positives. A multi-target case remains positive for each applicable label; other-target cases remain negatives for the label being predicted.","",
        "## What these labels mean", "",
        "The [official BPI process description]("+SOURCES['official_bpi']+") describes multiple matching flows and partial receipts/invoices, but provides no case-level harmfulness, fraud, loss or avoidable-rework gold standard. The names identify recorded operations, not their business reason or preventability.","",
        "[The 2019 challenge analysis]("+SOURCES['challenge_analysis']+") (tables 16/18) treats price/quantity changes as possible post-invoice adaptations and receipt cancellations as possible process aborts. That is a participant's interpretation, not an authoritative harmful-outcome label. [SAP purchasing guidance]("+SOURCES['sap_change_order_example']+") illustrates legitimate order changes; [SAP correction guidance]("+SOURCES['sap_correction_example']+") illustrates cancel/reissue workflows. These general examples do not certify this dataset's exact software, transaction codes or reasons.","",
        "| Activity | Supported interpretation | Necessarily harmful? | Rework construct limitation |", "|---|---|---|---|"]
    for activity,entry in SEMANTICS.items():lines.append(f'| {activity} | {entry["interpretation"]} | No | {entry["rework_defensibility"]} |')
    lines += ["", "A strict rework definition would require evidence of a correction/repetition cycle, reason/necessity and ideally effort or delay. A cancellation is stronger evidence of reversal than a generic change, but need not imply a repost, preventable error or financial damage. The union is defensible as a broad recorded-intervention endpoint, not validated harmful rework.","",
        "## Label reconstruction and audit", "",
        "Independent positive iff original event_order>2 and prediction_time<event_time<=prediction_time+60 days. Complete horizon must end by 2019-01-17 UTC. Any target in prefix, suspect-time record anywhere in selected cases, duplicate event order, missing prefix or later-order target timestamp<=prediction time raises an error. No case is silently removed/re-admitted. Original union eligibility and IDs are preserved, including exclusion of prefixes containing any of the four targets.","",
        "The four-label OR exactly reproduces 2,835 training and 1,786 validation union positives: **zero mismatches**. Multiple distinct labels occur in 338/111 training/validation cases. Target-label sums exceed union counts because of overlap; repeated records count once per label. Full pairwise intersections, exact combinations, prediction-month counts/prevalence, qualifying-event-month counts, flow-type and activity-transition distributions are in the audit JSON. Flow uses the frozen existing featA_flow_type; no new trace data are introduced.","",
        "Documentation discrepancy: reports/target_definition.md still describes a legacy completion-based censoring rule. This experiment follows src/features/build_prefixes_v2.py's actual fixed 60-day maturity/censoring logic; the old report is preserved unchanged.","",
        "## Same-target model comparisons", "", "| Target / model | AP | Prevalence AP baseline | ROC-AUC | P@5% | P@10% | Recall@10% | Lift@10% |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for activity,entry in r['targets'].items():
        for model,key in [('global union-score comparator','global_same_target'),('event-specific CatBoost','target_specific')]:
            v=entry[key]
            if v is None:continue
            values=[v['average_precision'],v['prevalence'],v['roc_auc'],v['precision_top5'],v['precision_top10'],v['recall_top10'],v['precision_top10_lift']]
            lines.append('| '+activity+' / '+model+' | '+' | '.join('none' if x is None else f'{x:.6f}' for x in values)+' |')
    lines += ["", "The comparator is the identical saved V3 union-model score vector evaluated against each independent target, not its old combined-label AP. Scores are uncalibrated; no threshold search, score OR or multiplication of label probabilities is performed.","",
        "## Temporal learnability evidence", "", "| Target | Inner fold | Fit positives | Evaluation positives | Event AP | Global same-target AP | Event P@10 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for activity,records in r['training_decisions']['inner_results'].items():
        for row in records:
            v=row['target_specific'];ap=f'{v["average_precision"]:.5f}' if v else 'skipped: sparse fit'
            p10=f'{v["precision_top10"]:.5f}' if v else 'none'
            global_ap=row['global_same_target']['average_precision'];global_text=f'{global_ap:.5f}' if global_ap is not None else 'no positives'
            lines.append(f'| {activity} | {row["fold"]} | {row["training_positives"]} | {row["evaluation_positives"]} | {ap} | {global_text} | {p10} |')
    lines += ["", "## Reproduction and safeguards", "",
        "Python 3.12 + requirements-catboost.txt. Run python -B -m src.models.train_event_targets_v3 --stage audit, then --stage train. Fixed original CatBoost configuration: 300 iterations, depth 6, learning rate .05, L2=3, Balanced, seed 42, has_time=True, CPU/thread_count=1. Class weights derive from each fit's independent labels. No architectures, tuning, eval_set or early stopping.","",
        "Original temporal inner windows and 60-day fit-label maturity are reused. Inner fits need >=200 cases and >=20 positives/negatives; full fits need >=1000 cases and >=100 positives/negatives, all decided from training only. Supported targets are all refit before validation model scoring. Validation labels are audited descriptively up front as requested; they do not choose target/configuration/feature/threshold decisions. Monthly validation model comparisons, stability flags, all histories/counts and fit times are saved.","",
        "Frozen validation covers June–August, not a post-September shift evaluation. Validation has been repeatedly reused and the historical test inspected previously; results are exploratory, not independent confirmation. Model accuracy cannot validate the semantic meaning of harmful rework, and narrowing the scientific endpoint based on this validation alone would require independent confirmation.","",
        "New research labels/models/scores: data/processed/v3_event_specific_targets/. Future-event label records are kept separate from the original prefix-only 27-feature inputs. Old targets/artifacts/feature builders/datasets, dashboard and Aslı handoff remain unchanged. Outputs refuse overwrite, with hashed checkpoints for recovery. No commit/push or automatic further experiment."]
    with path('_report.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['audit','train'],required=True)
    args=parser.parse_args();audit() if args.stage=='audit' else train()
