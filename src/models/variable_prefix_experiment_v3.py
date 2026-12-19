"""Bounded K=2/3/5 CatBoost study, fixed research membership and time safety.

Python 3.12 + requirements-catboost.txt:
  python -B -m src.models.variable_prefix_experiment_v3 --stage prepare
  python -B -m src.models.variable_prefix_experiment_v3 --stage train
No new architectures, target activities, parameter search or held-out case labels.
"""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd

from src.features.variable_prefix_v3 import build_variable_prefix, count_vocabulary, CONTEXT_COLUMNS, CONTEXT_RENAME
from src.features.event_targets_v3 import read_outcome_events
from src.features.build_context_v3 import build_context_v3
from src.models.optimize_catboost_v3 import ROOT, case_hash, native_context, score_metrics, sha, FOLD_WINDOWS
from src.models.train_catboost_v2 import CONFIG, load_train_validation
from src.models.predict_v2 import CATEGORICAL_FEATURES

OUT = ROOT/"data/processed/variable_prefix_v3"
PREFIX = ROOT/"reports/variable_prefix_v3"
KS = [2, 3, 5]


def path(suffix):
    return PREFIX.with_name(PREFIX.name+suffix)


def read(file):
    return json.loads(Path(file).read_text())


def save(file, value):
    with Path(file).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False);stream.write("\n")


def supported(y, full=False):
    y=np.asarray(y)
    return bool(len(y)>=(1000 if full else 200) and y.sum()>=(100 if full else 20)
                and len(y)-y.sum()>=(100 if full else 20))


def matrix(frame, columns):
    X=frame[columns].copy()
    for col in list(CATEGORICAL_FEATURES)+["ctxVP_resource_first","ctxVP_resource_current"]:
        X[col]=X[col].astype(object)
    return X


def fit(frame, columns):
    X=matrix(frame,columns);model=catboost.CatBoostClassifier(**CONFIG)
    cats=[c for c in X if c in CATEGORICAL_FEATURES or c in {"ctxVP_resource_first","ctxVP_resource_current"}]
    start=perf_counter();model.fit(X,frame.label_future_event,cat_features=cats)
    return model,perf_counter()-start


def delay(frame):
    seconds=frame.additional_delay_seconds.to_numpy()
    return {"cases":len(frame),"median_additional_days":float(np.median(seconds)/86400),
            "median_additional_hours":float(np.median(seconds)/3600),
            "q25_q75_additional_days":(np.quantile(seconds,[.25,.75])/86400).tolist(),
            "zero_additional_clock_delay_fraction":float(np.mean(seconds==0))}


def input_hashes():
    names=["data/processed/prefix_features_v2.parquet","data/processed/events_clean.parquet",
        "data/processed/v3_paired_validation_predictions.parquet","data/processed/best_baseline_model_v2.joblib",
        "reports/v3_business_context_results.json","src/features/build_prefixes_v2.py","src/features/build_context_v3.py",
        "src/models/train_catboost_v2.py","src/models/train_baseline_v2.py"]
    return {name:sha(ROOT/name) for name in names}


def unchanged(hashes):
    for name,digest in hashes.items():
        if sha(ROOT/name)!=digest:raise ValueError("Existing input changed: "+name)


def prepare():
    if OUT.exists() or any(path(s).exists() for s in ("_plan.json","_cohorts.json","_results.json","_report.md")):
        raise FileExistsError("Variable-prefix study already exists; refusing overwrite/retraining")
    ref=read(ROOT/"reports/v3_business_context_results.json")
    if CONFIG!=ref["configuration"] or ref["catboost"]!=catboost.__version__:
        raise ValueError("Frozen CatBoost configuration/runtime differs")
    train,val=load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet",ref["results"]["V2"]["feature_columns"])
    train,val=train.reset_index(drop=True),val.reset_index(drop=True)
    for name,frame in [("train",train),("validation",val)]:
        if case_hash(frame)!=ref["partition_hashes"][name]:raise ValueError("Original research IDs differ")
    cases=pd.concat([train,val],ignore_index=True)
    prefix=pd.read_parquet(ROOT/"data/processed/events_clean.parquet",
        columns=["case_id","event_order","activity","event_time","resource","cum_net_worth_eur","time_suspect"],
        filters=[("event_order","<=",5),("case_id","in",cases.case_id.tolist())])
    outcomes=read_outcome_events(ROOT/"data/processed/events_clean.parquet",cases.case_id)
    features=ref["results"]["V2"]["feature_columns"]
    vocabulary=count_vocabulary(prefix.loc[prefix.case_id.isin(train.case_id)],features)
    plan={"Ks":KS,"configuration":CONFIG,"model_columns":features+CONTEXT_COLUMNS,
        "frozen_count_vocabulary":vocabulary,"original_case_hashes":ref["partition_hashes"],
        "research_pool_cases":len(cases),"original_full_v2_eligible_cases_metadata_only":209085,
        "scope":"Eligibility counts refer to the 95,940 original frozen train/validation research cases, never all held-out/gap cases. No labels for original held-out or gap IDs are constructed.",
        "membership":"Original train/validation assignment is immutable. Apply each K's prediction-time and strict label-maturity calendar rule; discard delayed cases crossing their original boundary, do not migrate them.",
        "feature_design":"Same 27-slot first/current-prefix representation. Recompute observed prefix activities/counts/gaps/current timestamp from orders<=K. Frozen ten activity-count columns; unchanged first-case flow/spend values. Context slots are raw event-1 and event-K actor/amount. No new features, architectures or parameter settings.",
        "label_design":"Same union of Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt, with event_order>K and tK<event_time<=tK+60 days. Exclude observed targets, unavailable-prefix timestamps, ambiguous future targets and censored/maturity-unsafe windows.",
        "matched_control":"Separate native-cohort fits plus matched-training-and-validation case-ID controls. Common training/validation intersections contain the exact same cases for every K; each K retains its own label/time. Common K2 must be refit because the matched training population is smaller; native K2 predictions are reused.",
        "inner_windows":FOLD_WINDOWS,
        "inner_design":"Common-training case pool. Fit IDs require ALL K label_available_time < fold start. Evaluation IDs use K2 landmark in [start,end), common eligible cases only. Later K prediction times may be after landmark window end; models remain fixed at window start, labels never cross into fit. Cases/groups disjoint; all records stay inside original training.",
        "support_policy":"Inner matched fold fit: >=200 cases, >=20 positives and negatives for EVERY K, else skip whole matched fold. Full fits: >=1000 cases and >=100 positives/negatives. Low-support evaluation groups flagged, not promoted as stability evidence.",
        "fixed_comparisons":"Run only K2/K3/K5. No validation-tuned configuration or prefix. Recommendation must distinguish timing/window/survivor changes; inconclusive evidence => retain existing V3 K2 and stop.",
        "input_sha256":input_hashes(),"code_sha256":{"builder":sha(ROOT/"src/features/variable_prefix_v3.py"),"training":sha(__file__)},
        "runtime":{"python":platform.python_version(),"catboost":catboost.__version__,"pandas":pd.__version__}}
    save(path("_plan.json"),plan);OUT.mkdir()
    data={};counts={}
    for k in KS:
        data[k]={};counts[str(k)]={}
        for name,original in [("train",train),("validation",val)]:
            frame,statistics=build_variable_prefix(original,prefix,outcomes,k,name,features,vocabulary)
            frame.to_parquet(OUT/f'K{k}_{name}.parquet',index=False)
            data[k][name]=frame;counts[str(k)][name]=statistics
            if k==2:
                if frame.case_id.tolist()!=original.case_id.tolist() or not np.array_equal(frame.label_future_event,original.label_future_event):
                    raise ValueError("New K2 eligibility/labels do not reproduce frozen baseline")
                v3=build_context_v3(original,prefix.loc[prefix.event_order.le(2)])
                old=native_context(original,v3,features).rename(columns=CONTEXT_RENAME)
                pd.testing.assert_frame_equal(matrix(frame,plan["model_columns"]),old,check_dtype=False,check_exact=True)
        print(f'K={k}: '+json.dumps(counts[str(k)]),flush=True)
    common={}
    for partition in ("train","validation"):
        common_set=set.intersection(*(set(data[k][partition].case_id) for k in KS))
        common[partition]=[cid for cid in data[2][partition].case_id if cid in common_set]
        pd.DataFrame({"case_id":common[partition]}).to_csv(OUT/f'common_{partition}_case_ids.csv',index=False)
    summaries={"counts":counts,"common_counts":{n:len(v) for n,v in common.items()},"K2_parity_features_labels_ids":True,
        "delays_validation_native":{str(k):delay(data[k]["validation"]) for k in KS},
        "delays_validation_common":{str(k):delay(data[k]["validation"].set_index("case_id").loc[common["validation"]]) for k in KS},
        "matched_label_comparison":{},"feature_table_hashes":{f'K{k}_{n}.parquet':sha(OUT/f'K{k}_{n}.parquet') for k in KS for n in ["train","validation"]}}
    base_label=data[2]["validation"].set_index("case_id").loc[common["validation"],"label_future_event"].to_numpy()
    for k in KS:
        labels=data[k]["validation"].set_index("case_id").loc[common["validation"],"label_future_event"].to_numpy()
        summaries["matched_label_comparison"][str(k)]={"positive_cases":int(labels.sum()),"prevalence":float(labels.mean()),
            "label_agreement_with_k2":float(np.mean(labels==base_label)),"different_labels_vs_k2":int(np.sum(labels!=base_label))}
    unchanged(plan["input_sha256"]);save(path("_cohorts.json"),summaries)


def get_data(plan,cohorts):
    data={}
    for k in KS:
        data[k]={}
        for partition in ("train","validation"):
            file=OUT/f'K{k}_{partition}.parquet'
            if sha(file)!=cohorts["feature_table_hashes"][file.name]:raise ValueError("Prefix table changed")
            data[k][partition]=pd.read_parquet(file)
    common={n:pd.read_csv(OUT/f'common_{n}_case_ids.csv',dtype={"case_id":"string"},keep_default_na=False).case_id.tolist() for n in ["train","validation"]}
    return data,common


def matched_frame(frame,ids,fit_order=False):
    result=frame.set_index("case_id",drop=False).loc[ids].reset_index(drop=True)
    return result.sort_values(["prediction_time","case_id"],kind="mergesort").reset_index(drop=True) if fit_order else result


def full_fit_predict(name,training,evaluation,plan):
    artifact,checkpoint,scorefile=OUT/f'{name}.cbm',OUT/f'{name}_fit.json',OUT/f'{name}_validation_scores.parquet'
    if not supported(training.label_future_event,full=True):
        return {"skipped":True,"reason":"Insufficient full-training support","train_cases":len(training),"train_positives":int(training.label_future_event.sum())}
    if checkpoint.exists():
        info=read(checkpoint)
        if sha(artifact)!=info["artifact_sha256"] or case_hash(training)!=info["training_case_hash"]:raise ValueError("Cached fit differs")
        model=catboost.CatBoostClassifier();model.load_model(str(artifact))
    else:
        if artifact.exists():raise FileExistsError("Incomplete fit checkpoint")
        model,seconds=fit(training,plan["model_columns"]);model.save_model(str(artifact))
        info={"fit_seconds":seconds,"train_cases":len(training),"train_positives":int(training.label_future_event.sum()),
            "training_case_hash":case_hash(training),"artifact_sha256":sha(artifact),"fitted_parameters":model.get_all_params()}
        save(checkpoint,info)
    if scorefile.exists():
        scored=pd.read_parquet(scorefile)
        if scored.case_id.tolist()!=evaluation.case_id.tolist() or not np.array_equal(scored.label,evaluation.label_future_event):raise ValueError("Cached score rows differ")
        scores=scored.score.to_numpy()
    else:
        scores=model.predict_proba(matrix(evaluation,plan["model_columns"]))[:,list(model.classes_).index(1)]
        pd.DataFrame({"case_id":evaluation.case_id,"prediction_time":evaluation.prediction_time,
            "label":evaluation.label_future_event,"score":scores}).to_parquet(scorefile,index=False)
    print(name+' '+json.dumps(score_metrics(evaluation.label_future_event,scores)),flush=True)
    return {"skipped":False,"training":info,"metrics":score_metrics(evaluation.label_future_event,scores),"predictions_sha256":sha(scorefile)}


def train():
    if path("_results.json").exists() or path("_report.md").exists():raise FileExistsError("Prefix study already complete; no retraining")
    plan,cohorts=read(path("_plan.json")),read(path("_cohorts.json"));unchanged(plan["input_sha256"])
    data,common=get_data(plan,cohorts)
    inner=[];common_train=set(common["train"])
    for i,(start,end) in enumerate(FOLD_WINDOWS,1):
        start,end=pd.Timestamp(start,tz="UTC"),pd.Timestamp(end,tz="UTC")
        fit_ids=common_train.copy()
        for k in KS:
            frame=data[k]["train"];fit_ids &= set(frame.loc[frame.label_available_time.lt(start),"case_id"])
        landmark=data[2]["train"]
        eval_ids=landmark.loc[landmark.case_id.isin(common_train)&landmark.prediction_time.ge(start)&landmark.prediction_time.lt(end),"case_id"].tolist()
        fit_ids=[cid for cid in common["train"] if cid in fit_ids]
        fit_frames={k:matched_frame(data[k]["train"],fit_ids,True) for k in KS}
        eval_frames={k:matched_frame(data[k]["train"],eval_ids) for k in KS}
        info={"fold":i,"landmark_start":start.isoformat(),"landmark_end_exclusive":end.isoformat(),
            "fit_cases":len(fit_ids),"evaluation_cases":len(eval_ids),"Ks":{}}
        viable=bool(eval_ids) and all(supported(f.label_future_event) and set(eval_frames[k].label_future_event.unique())=={0,1} for k,f in fit_frames.items())
        info["supported_fit"]=viable
        for k in KS:
            A,B=fit_frames[k],eval_frames[k]
            if set(A.group_id)&set(B.group_id) or not A.label_available_time.lt(start).all() or not B.prediction_time.ge(start).all():
                raise ValueError("Inner chronology/group leakage")
            record={"fit_positives":int(A.label_future_event.sum()),"evaluation_positives":int(B.label_future_event.sum())}
            if viable:
                file,checkpoint=OUT/f'inner_fold{i}_K{k}.parquet',OUT/f'inner_fold{i}_K{k}.json'
                if checkpoint.exists():
                    saved=read(checkpoint)
                    if sha(file)!=saved["predictions_sha256"]:raise ValueError("Inner checkpoint differs")
                    record=saved["record"]
                else:
                    if file.exists():raise FileExistsError("Incomplete inner checkpoint")
                    model,seconds=fit(A,plan["model_columns"])
                    scores=model.predict_proba(matrix(B,plan["model_columns"]))[:,list(model.classes_).index(1)]
                    record.update(metrics=score_metrics(B.label_future_event,scores),fit_seconds=seconds,
                        fit_case_hash=case_hash(A),eval_case_hash=case_hash(B))
                    pd.DataFrame({"case_id":B.case_id,"label":B.label_future_event,"score":scores}).to_parquet(file,index=False)
                    save(checkpoint,{"record":record,"predictions_sha256":sha(file)})
                print(f'inner fold {i} K{k}: AP={record["metrics"]["average_precision"]:.5f}, P10={record["metrics"]["precision_top10"]:.5f}',flush=True)
            else:record["reason"]="Entire matched fold skipped: any K lacks fit class/case support or evaluation class"
            info["Ks"][str(k)]=record
        inner.append(info)
    decision={"plan_sha256":sha(path("_plan.json")),"inner_folds":inner,"no_validation_metrics_used_for_configuration":True,
        "fits":"All three fixed K values, fixed family/configuration. No candidate/parameter search.",
        "note":"Labels/counts constructed for fixed comparison; later prefixes change prediction times, target windows and eligibility. Native plus matched-training control required."}
    if path("_training_decisions.json").exists():
        if read(path("_training_decisions.json"))!=decision:raise ValueError("Training decisions changed")
    else:save(path("_training_decisions.json"),decision)
    # Native K2 model/predictions are frozen and reused, not retrained.
    baseline=pd.read_parquet(ROOT/"data/processed/v3_paired_validation_predictions.parquet",columns=["case_id","prediction_time","validation_label","score_v3"])
    k2=data[2]["validation"]
    if baseline.case_id.tolist()!=k2.case_id.tolist() or not np.array_equal(baseline.validation_label,k2.label_future_event):raise ValueError("K2 saved predictions differ")
    ref=read(ROOT/"reports/v3_business_context_results.json")
    native={"2":{"skipped":False,"reused":True,"metrics":score_metrics(k2.label_future_event,baseline.score_v3.to_numpy())}}
    if not np.isclose(native["2"]["metrics"]["average_precision"],ref["results"]["V3-event-context"]["validation_metrics"]["pr_auc"],atol=1e-12,rtol=0):raise ValueError("K2 AP does not reproduce")
    native_predictions={2:pd.DataFrame({"case_id":baseline.case_id,"label":baseline.validation_label,"score":baseline.score_v3})}
    for k in (3,5):
        native[str(k)]=full_fit_predict(f'native_K{k}',data[k]["train"],data[k]["validation"],plan)
        if not native[str(k)]["skipped"]:native_predictions[k]=pd.read_parquet(OUT/f'native_K{k}_validation_scores.parquet')
    common_eval_native={str(k):score_metrics(matched_frame(data[k]["validation"],common["validation"]).label_future_event,
        native_predictions[k].set_index("case_id").loc[common["validation"],"score"].to_numpy()) for k in KS if k in native_predictions}
    matched={}
    for k in KS:
        A=matched_frame(data[k]["train"],common["train"],True);B=matched_frame(data[k]["validation"],common["validation"])
        matched[str(k)]=full_fit_predict(f'matched_K{k}',A,B,plan)
    result={"plan":plan,"cohorts":cohorts,"training_decisions":decision,"native_validation":native,
        "common_evaluation_native_training":common_eval_native,"matched_training_and_validation":matched,
        "held_out_test_labels_accessed":False,"new_architectures_or_hyperparameters":False,
        "claim_limit":"Reused validation and changed prediction timing/window/population; not fresh independent confirmation. No improvement claim from larger-K AP alone."}
    unchanged(plan["input_sha256"]);save(path("_results.json"),result);write_report(result)


def write_report(r):
    lines=["# K=2/3/5 variable-prefix CatBoost experiment", "",
        "No completed variable-prefix experiment was present locally. This bounded run uses the frozen CatBoost family/configuration and four-event union, with each 60-day window anchored at event K. Original data/models/integration are unchanged.","",
        "## Eligibility and scope", "",
        "Counts below are within the original 95,940 frozen research cases (53,408 train, 42,532 validation), not the entire 209,085-case V2 table. Original test and maturity-gap IDs were not relabeled. Original partition membership is immutable; delayed cases violating their own maturity/calendar boundary are excluded, never moved into another split.","",
        "| K | Eligible train | Train positives / prevalence | Eligible validation | Validation positives / prevalence |", "|---|---:|---:|---:|---:|"]
    for k in KS:
        a,b=r['cohorts']['counts'][str(k)]['train'],r['cohorts']['counts'][str(k)]['validation']
        lines.append(f'| {k} | {a["eligible_cases"]:,} | {a["positive_cases"]:,} / {a["positive_prevalence"]:.4%} | {b["eligible_cases"]:,} | {b["positive_cases"]:,} / {b["positive_prevalence"]:.4%} |')
    lines += ["", "Exclude not-yet-reached prefixes, any target already observed by K, prefix timestamps later than the prediction point, incomplete windows, original-calendar violations and ambiguous future-target timestamps. Sequential exclusions are in JSON. K2 features/labels/case ordering reproduce the original V3 exactly, and its existing native model scores are reused.","",
        "## Native and common-case validation comparisons", "", "| Comparison / K | Cases | Prevalence | AP | P@10% | Recall@10% | Lift@10% |", "|---|---:|---:|---:|---:|---:|---:|"]
    comparisons=[('Native eligible cohorts',r['native_validation']),('Common eval IDs; native train cohorts',r['common_evaluation_native_training']),('Common train AND eval IDs',r['matched_training_and_validation'])]
    for label,models in comparisons:
        for k,v in models.items():
            m=v.get('metrics',v)
            if v.get('skipped',False):continue
            lines.append(f'| {label} / {k} | {m["cases"]:,} | {m["prevalence"]:.4%} | {m["average_precision"]:.6f} | {m["precision_top10"]:.6f} | {m["recall_top10"]:.6f} | {m["precision_top10_lift"]:.3f} |')
    lines += ["", f'Matched populations: {r["cohorts"]["common_counts"]["train"]:,} training and {r["cohorts"]["common_counts"]["validation"]:,} validation cases for EVERY K. Native cohorts differ. The final matched control also holds training case membership fixed; K2 is refit there solely for this control, not to replace/retrain deployment. Case ordering for common evaluation is canonical K2 order; each model fits in its own prediction-time order.',"",
        "## Additional prediction delay", "", "| K | Native validation median extra days | Common validation median extra days | Common zero-clock-delay share | Changed labels on common cases vs K2 |", "|---|---:|---:|---:|---:|"]
    for k in KS:
        native=r['cohorts']['delays_validation_native'][str(k)];common=r['cohorts']['delays_validation_common'][str(k)];labels=r['cohorts']['matched_label_comparison'][str(k)]
        lines.append(f'| {k} | {native["median_additional_days"]:.6f} | {common["median_additional_days"]:.6f} | {common["zero_additional_clock_delay_fraction"]:.2%} | {labels["different_labels_vs_k2"]:,} |')
    lines += ["", "Delay is tK minus the same case's original t2, not age from case start. Quartiles/hours are in JSON. Identical timestamps can yield extra events with zero wall-clock delay. Later anchors change which future 60-day events count: common case IDs do NOT make labels identical. Common cases are retrospectively selected survivors with no target through K5 and complete later windows, so they do not represent every operational K2 case.","",
        "## Training-only temporal stability", "", "| K2 landmark window | Common fit / eval cases | K | Fit / eval positives | AP | P@10% | Eval unstable |", "|---|---:|---:|---:|---:|---:|---|"]
    for fold in r['training_decisions']['inner_folds']:
        for k,rec in fold['Ks'].items():
            m=rec.get('metrics');ap=f'{m["average_precision"]:.5f}' if m else 'skipped';p10=f'{m["precision_top10"]:.5f}' if m else 'none'
            lines.append(f'| {fold["landmark_start"][:10]} to {fold["landmark_end_exclusive"][:10]} | {fold["fit_cases"]:,} / {fold["evaluation_cases"]:,} | {k} | {rec["fit_positives"]} / {rec["evaluation_positives"]} | {ap} | {p10} | {m["unstable"] if m else "insufficient support"} |')
    lines += ["", "Model fit labels for ALL K mature before each landmark start. Evaluation cases are the same original-training cases selected by t2 in the listed disjoint windows; later-K predictions can happen after the window ends, but models stay fixed at its start. This is a valid delayed-prediction replay, not permission to train on later labels. Every case/group is isolated from its fit set. Unsupported matched folds are skipped wholesale; small evaluation cohorts are flagged.","",
        "## Representation, reproducibility and limits", "",
        "Same frozen 27-slot representation: original ten count-activity vocabulary; first/current activity and last-two transition; observed prefix repeat/unique counts and step-gap summaries; current timestamp hour/weekday; first/current raw actor and recorded amount. Current context means event K, never events after K. Existing flow/spend values are preserved, including empty strings; their inherited V2 provenance caveats remain. No new feature families or actor-role parsing. Old builders/inference validation are not modified.","",
        "Fixed CatBoost 1.2.10: 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced from fit labels only, seed 42, has_time=True, CPU/thread_count=1. No parameter/architecture search, eval_set or early stopping. Category statistics/numeric borders are fit on each training partition only. Scores are uncalibrated.","",
        "Python 3.12 + requirements-catboost.txt: python -B -m src.models.variable_prefix_experiment_v3 --stage prepare, then --stage train. New private tables/models/scores: data/processed/variable_prefix_v3/. Plan/cohort/result JSON records source/config/code/case hashes and exclusions. Outputs refuse overwriting completed runs; hashed checkpoints avoid repeating completed fits.","",
        "Validation has been reused and the historical test inspected previously; no held-out test labels are accessed here. Native-cohort AP gains can reflect survivor selection, label-window shifts and different training cases. Even matched controls cannot prove an improvement for the original event-2 decision: making a prediction later is a different timing trade-off. No production artifact or dataset changed; no commit/push. If temporal/common-case evidence is inconclusive, retain the existing V3 K2 baseline and stop."]
    with path('_report.md').open('x') as f:f.write('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['prepare','train'],required=True)
    args=parser.parse_args();prepare() if args.stage=='prepare' else train()
