"""Frozen paired diagnostic reconstruction; no selection, tuning or test labels.

Run python -B -m src.models.paired_generalization_v3. Reuses validated paired
scores when present; otherwise reconstructs exactly the saved two CatBoost fits.
"""
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models.train_catboost_v2 import load_train_validation, native_features, CONFIG
from src.models.train_context_v3 import categorical_columns
from src.models.train_mlp_context_v3 import verified_context
from src.models.improve_v2 import metrics

ROOT=Path(__file__).resolve().parents[2]
SCORES=ROOT/'data/processed/v3_paired_validation_predictions.parquet'
OUTPUT=ROOT/'reports/v3_paired_generalization.json'
REPORT=ROOT/'reports/v3_paired_generalization.md'
MISSING='<MISSING>'


def normalize(s):
    return s.astype(object).map(lambda v:MISSING if pd.isna(v) or (isinstance(v,str) and (not v.strip() or v=='NONE')) else v)


def status(train,validation):
    known=set(normalize(train))-{MISSING}
    s=normalize(validation)
    return np.where(s.eq(MISSING),'missing',np.where(s.isin(known),'seen','unseen'))


def verify_alignment(paired,validation):
    if paired.case_id.duplicated().any() or paired.case_id.tolist()!=validation.case_id.tolist():
        raise ValueError('Case IDs/order are not identical.')
    if not np.array_equal(paired.validation_label,validation.label_future_event):
        raise ValueError('Validation labels are not aligned.')
    if not paired.prediction_time.reset_index(drop=True).equals(validation.prediction_time.reset_index(drop=True)):
        raise ValueError('Prediction timestamps differ.')
    for c in ['score_v2','score_v3']:
        if not (np.isfinite(paired[c]).all() and paired[c].between(0,1).all()):
            raise ValueError('Invalid paired scores.')


def ap_plan(y,scores):
    order=np.argsort(-scores,kind='stable')
    endpoints=np.r_[np.flatnonzero(np.diff(np.asarray(scores)[order])!=0),len(y)-1]
    return order,endpoints,np.asarray(y)[order]


def weighted_ap(plan,weights):
    """Exact tie-aware weighted average precision, reused for bootstrap speed."""
    order,endpoints,y=plan;w=np.asarray(weights)[order]
    positive=np.cumsum(w*y)[endpoints];total=np.cumsum(w)[endpoints]
    if positive[-1]==0:return None
    precision=np.divide(positive,total,out=np.zeros_like(positive,dtype=float),where=total>0)
    return float(np.sum(np.diff(np.r_[0.,positive])/positive[-1]*precision))


def paired_bootstrap(y,a,b,documents,repetitions=400):
    ids,inverse=np.unique(np.asarray(documents,dtype=str),return_inverse=True)
    if len(y)<200 or np.sum(y)<20 or len(y)-np.sum(y)<20 or len(ids)<30:
        return {'available':False,'reason':'Requires >=200 cases, >=20 positives and negatives, >=30 documents.',
                'documents':len(ids)}
    plans=[ap_plan(y,a),ap_plan(y,b)];rng=np.random.default_rng(42);deltas=[]
    for _ in range(repetitions):
        multiplicity=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)))
        weights=multiplicity[inverse]
        values=[weighted_ap(plan,weights) for plan in plans]
        if all(v is not None for v in values):deltas.append(values[1]-values[0])
    return {'available':True,'documents':len(ids),'repetitions':repetitions,'valid_repetitions':len(deltas),
            'delta_pr_auc_percentile_95':np.quantile(deltas,[.025,.975]).tolist(),
            'method':'Paired purchasing-document cluster bootstrap within subgroup, seed 42. Conditional on frozen fitted models; no refitting or multiplicity adjustment.'}


def summarize(name,frame,repetitions=400):
    y=frame.validation_label.to_numpy();n=len(y);positive=int(y.sum())
    record={'group':name,'cases':n,'positives':positive,'prevalence':positive/n if n else None,
            'unstable':n<1000 or positive<50 or n-positive<50,
            'caution':'Small/rare-positive cohort; descriptive only.' if n<1000 or positive<50 or n-positive<50 else None}
    if not n or positive==0 or positive==n:
        record['metrics_available']=False
        record['reason']='No cases or only one label class; AP comparisons/uncertainty not interpreted.'
        return record
    values={}
    for model in ['v2','v3']:
        m=metrics(y,frame['score_'+model].to_numpy())
        values[model]={'pr_auc':m['pr_auc'],'precision_top10':m['precision_top10'],
                       'precision_top10_lift':m['precision_top10']/record['prevalence'],
                       'top10_cases':max(1,math.ceil(n*.1))}
    record.update(metrics_available=True,**values)
    record['delta_pr_auc']=values['v3']['pr_auc']-values['v2']['pr_auc']
    record['bootstrap']=paired_bootstrap(y,frame.score_v2.to_numpy(),frame.score_v3.to_numpy(),frame.purchase_document_id.to_numpy(),repetitions)
    return record


def subgroup_masks(p):
    groups={'overall':np.ones(len(p),dtype=bool)}
    for order in [1,2]:
        for s in ['seen','unseen','missing']:
            groups[f'resource{order}_{s}']=p[f'resource{order}_status'].eq(s).to_numpy()
    groups['resource2_present']=p.resource2_status.ne('missing').to_numpy()
    counts=p.transition.value_counts()
    for transition,n in counts.items():
        if n>=100:groups['transition: '+str(transition)]=p.transition.eq(transition).to_numpy()
    groups['transitions: pooled <100 cases']=p.transition.map(counts).lt(100).to_numpy()
    for month in sorted(p.month.unique()):groups['month: '+month]=p.month.eq(month).to_numpy()
    return groups


def reconstruct(previous,train,validation,aug_train,aug_val):
    paired=validation[['case_id','prediction_time']].reset_index(drop=True).copy()
    paired['validation_label']=validation.label_future_event.to_numpy()
    timings={}
    for name,train_frame,val_frame,score_name in [('V2',train,validation,'score_v2'),('V3-event-context',aug_train,aug_val,'score_v3')]:
        columns=previous['results'][name]['feature_columns']
        A=native_features(train,previous['results']['V2']['feature_columns'])
        B=native_features(validation,previous['results']['V2']['feature_columns'])
        for column in columns:
            if column not in A:
                A[column],B[column]=train_frame[column].to_numpy(),val_frame[column].to_numpy()
        if list(A)!=columns or list(B)!=columns:raise ValueError('Frozen feature order differs.')
        model=catboost.CatBoostClassifier(**previous['configuration'])
        start=perf_counter();model.fit(A,train.label_future_event,cat_features=categorical_columns(columns))
        timings[name]=perf_counter()-start
        paired[score_name]=model.predict_proba(B)[:,list(model.classes_).index(1)]
        measured=metrics(validation.label_future_event,paired[score_name].to_numpy())
        for key,expected in previous['results'][name]['validation_metrics'].items():
            if not np.isclose(measured[key],expected,rtol=0,atol=1e-12):
                raise ValueError(f'{name} failed frozen metric reproduction: {key}')
        print(f'{name}: reproduced PR-AUC {measured["pr_auc"]:.8f}',flush=True)
    return paired,timings


def run():
    if OUTPUT.exists() or REPORT.exists():raise FileExistsError('Diagnostic reports already exist; refusing overwrite.')
    reference=ROOT/'reports/v3_business_context_results.json'
    previous=json.loads(reference.read_text())
    if previous['configuration']!=CONFIG or previous['catboost']!=catboost.__version__:
        raise ValueError('Frozen CatBoost configuration/version mismatch.')
    train,validation=load_train_validation(ROOT/'data/processed/prefix_features_v2.parquet',previous['results']['V2']['feature_columns'])
    if (len(train),len(validation))!=(previous['train_cases'],previous['validation_cases']):raise ValueError('Case counts differ.')
    events=pd.read_parquet(ROOT/'data/processed/events_clean.parquet',
        columns=['case_id','event_order','event_time','resource','cum_net_worth_eur','purchase_document_id'],
        filters=[('event_order','<=',2),('case_id','in',pd.concat([train.case_id,validation.case_id]).tolist())])
    A,B=verified_context(train,validation,events,previous['partition_hashes'])
    frozen={'comparison_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
            'partition_hashes':previous['partition_hashes'],'catboost':catboost.__version__,'configuration':CONFIG}
    if SCORES.exists():
        paired=pd.read_parquet(SCORES)
        if paired.attrs.get('frozen_reconstruction')!=frozen:raise ValueError('Existing paired score provenance mismatch.')
        timings={};fits=0
    else:
        paired,timings=reconstruct(previous,train,validation,A,B);fits=2
    verify_alignment(paired,validation)
    for score_name,name in [('score_v2','V2'),('score_v3','V3-event-context')]:
        m=metrics(paired.validation_label,paired[score_name].to_numpy())
        for k,v in previous['results'][name]['validation_metrics'].items():
            if not np.isclose(m[k],v,rtol=0,atol=1e-12):raise ValueError('Paired scores failed reproduction.')
    for order in [1,2]:
        column=f'ctxV3_resource_{order}'
        paired[f'resource{order}']=B[column].to_numpy()
        paired[f'resource{order}_status']=status(A[column],B[column])
    paired['transition']=validation.featB_last2_transition.astype(object).to_numpy()
    paired['month']=validation.prediction_time.dt.strftime('%Y-%m').to_numpy()
    docs=events[events.event_order.eq(1)].set_index('case_id').purchase_document_id.reindex(validation.case_id)
    if docs.isna().any():raise ValueError('Missing purchasing-document bootstrap IDs.')
    paired['purchase_document_id']=docs.astype(object).to_numpy()
    paired.attrs['frozen_reconstruction']=frozen
    if not SCORES.exists():paired.to_parquet(SCORES,index=False)
    groups=[summarize(name,paired.loc[mask]) for name,mask in subgroup_masks(paired).items()]
    original_labels_read=False
    result={'scope':'Exploratory paired validation audit; no tuning or selection.',
            'catboost':catboost.__version__,'configuration':CONFIG,'new_fits':fits,'fit_seconds':timings,
            'reconstruction':'Saved V2/full-V3 CatBoost binaries and individual scores were absent. Frozen fits reconstructed; all prior overall metrics reproduced to 1e-12 before subgroup analysis.',
            'frozen_manifest':frozen,'paired_predictions_path':str(SCORES.relative_to(ROOT)),
            'paired_predictions_sha256':hashlib.sha256(SCORES.read_bytes()).hexdigest(),
            'alignment_verified':True,'held_out_test_labels_read':original_labels_read,
            'definitions':{'resource_seen':'Nonmissing identity observed in TRAINING for the same event position.',
               'resource_unseen':'Nonmissing identity absent from TRAINING for that position. Missing rows are a separate group.',
               'missing':'null, blank/whitespace, or exact NONE; diagnostic grouping only, raw feature values unchanged.',
               'pr_auc':'sklearn average precision; not trapezoidal PR area.',
               'precision_top10':'Positives among ceil(0.1*N) highest-scored cases WITHIN each subgroup / ceil(0.1*N); original case order breaks score ties.',
               'lift':'Within-subgroup Precision@Top10 divided by subgroup positive prevalence.',
               'subgroup_thresholds':'All groups shown; unstable if N<1000, positives<50 or negatives<50. Bootstrap requires N>=200, >=20 positives/negatives and >=30 documents.',
               'intervals':'400 paired purchasing-document cluster bootstrap resamples, percentile 95%, seed 42; fixed fits, conditional within-group, not adjusted for multiplicity, training variability or reused validation.'},
            'monthly_coverage':{'available_months':sorted(paired.month.unique().tolist()),
               'missing_requested_months':['2018-09','2018-10'],
               'reason':'Unchanged validation ends with label_available_time < Oct 1 and fixed 60-day maturity, so its last prediction is Aug 1. September is a maturity gap; October is held-out. No September/October labels loaded or split changed.'},
            'groups':groups,
            'limits':['Validation reused repeatedly: intervals are exploratory, not independent confirmation.',
                      'Seen/unseen and transition/month subgroups overlap and differ in case mix; delta AP is not additive and subgroup comparisons are not causal.',
                      'Bootstraps cluster purchasing documents, not resources/time blocks; persistent staff or temporal dependence can still narrow intervals.',
                      'Unknown/missing resource encoding and V3 as-of provenance still need independent verification before promotion.']}
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print('Paired score file and subgroup metrics saved.',flush=True)


if __name__=='__main__':run()
