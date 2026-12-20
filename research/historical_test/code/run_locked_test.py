"""Single frozen historical post-shift replay, no configuration selection/refitting."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from catboost import CatBoostClassifier
from benchmark_fixed_deadline import load_base,build_landmarks,metrics,sha,idhash,TARGET,CAT
from predict_landmark import FEATURES,load_update_model
RULE_ACTIVITIES=['Vendor creates debit memo','Change Approval for Purchase Order','Change Delivery Indicator','Delete Purchase Order Item','Block Purchase Order Item','Set Payment Block']
def main(a):
    protocol=json.loads((a.locked/'protocol.json').read_text())
    parity=json.loads((a.locked/'k2_validation_parity.json').read_text())
    assert parity['passed'] and parity['max_abs_score_difference']<=1e-12
    for p in [a.full,a.events,Path(__file__),Path(__file__).parent/'benchmark_fixed_deadline.py',Path(__file__).parent/'predict_landmark.py',a.inputs/'K2_train.parquet',a.inputs/'K2_validation.parquet']:
        assert sha(p)==protocol['checksums'][p.name],p
    assert json.loads((a.updates/'model_manifest.json').read_text())==protocol['updates_manifest']
    model2=CatBoostClassifier();model2.load_model(str(a.locked/'frozen_k2.cbm'))
    assert model2.feature_names_==FEATURES
    models={2:model2,3:load_update_model(3,a.updates),5:load_update_model(5,a.updates)}
    train=load_base(a.inputs/'K2_train.parquet','train',FEATURES)
    val=load_base(a.inputs/'K2_validation.parquet','validation',FEATURES)
    assert idhash(train)==protocol['training_ids_sha256'] and idhash(val)==protocol['validation_ids_sha256']
    a.out.mkdir(parents=True,exist_ok=False)
    # All estimators and protocol locked above, no test labels opened before here.
    tr0=pd.Timestamp('2018-10-01',tz='UTC');cut=pd.Timestamp('2019-01-17',tz='UTC')
    base=pd.read_parquet(a.full,filters=[('prediction_time','>=',tr0.to_pydatetime()),('label_available_time','<=',cut.to_pydatetime())])
    base=base.sort_values(['prediction_time','case_id'],kind='stable').rename(columns={'prediction_time':'t2','label_available_time':'deadline'})
    assert base.case_id.is_unique and base.group_id.eq(base.case_id).all() and base.prefix_length.eq(2).all()
    assert base[TARGET].isin([0,1]).all() and (base.deadline-base.t2).eq(pd.Timedelta(days=60)).all()
    assert val.deadline.max()<base.t2.min() and train.deadline.max()<base.t2.min()
    assert not set(base.case_id)&(set(train.case_id)|set(val.case_id))
    assert (len(base),int(base[TARGET].sum()))==(protocol['expected_n'],protocol['expected_pos'])
    print('Historical test cases',len(base),'positive',int(base[TARGET].sum()),flush=True)
    base['partition']='test'
    columns=['case_id','event_order','event_time','activity','resource','cum_net_worth_eur','purchase_document_id','time_suspect']
    raw=pq.read_table(a.events,columns=columns).to_pandas()
    research=raw[raw.case_id.isin(set(train.case_id)|set(val.case_id))]
    train_docs=set(research.loc[research.case_id.isin(set(train.case_id)),'purchase_document_id'].astype(str))
    val_docs=set(research.loc[research.case_id.isin(set(val.case_id)),'purchase_document_id'].astype(str))
    raw=raw[raw.case_id.isin(set(base.case_id))].copy()
    raw=raw.sort_values(['case_id','event_order'],kind='stable')
    raw['pos']=raw.groupby('case_id',sort=False).cumcount()+1
    assert not raw.time_suspect.any()
    for i in (1,2):
        x=raw[raw.pos.eq(i)].set_index('case_id').loc[base.case_id]
        assert x.event_time.le(base.t2.to_numpy()).all()
        base[f'ctxV3_resource_{i}']=x.resource.astype(str).to_numpy()
        base[f'ctxV3_amount_{i}']=x.cum_net_worth_eur.to_numpy()
    frames,stats=build_landmarks(base,raw,FEATURES)
    print('Test stage eligibility',[(k,len(frames[k]),int(frames[k][TARGET].sum())) for k in frames],flush=True)
    allpred={}
    for k,q in frames.items():
        p=models[k].predict_proba(q[FEATURES])[:,1]
        assert np.isfinite(p).all()
        allpred[k]=pd.Series(p,index=q.case_id)
    summary={'status':'completed, no model updated','test_is_independent':False,'historic_test_previously_inspected':'V2 RF outcomes and drift inspected; V3 configuration frozen before this run','test_dates':[str(base.t2.min()),str(base.t2.max())],'test_case_id_sha256':idhash(base.rename(columns={'t2':'prediction_time'})),'k2_model_sha256':sha(a.locked/'frozen_k2.cbm'),'stage_model_hashes':{str(k):protocol['updates_manifest']['models'][str(k)]['sha256'] for k in (3,5)},'cohorts':stats,'native':{},'common_eval_native_models':{},'rules':{},'resource1':{},'document_overlap':{},'v2_rf_historical':{'ap':0.1347,'roc_auc':0.6426,'p_at_10':0.1562,'source':'previous V2 reported test, rounded; not rerun; identical reported cohort counts/date bounds'},'no_tuning_after_test':True}
    seen=set(train.ctxV3_resource_1.astype(str))-{'NONE',''}
    for k,q in frames.items():
        d=summary['native'][str(k)]=metrics(q[TARGET],allpred[k].loc[q.case_id],q.case_id)
        d['k2_same_cases']=metrics(q[TARGET],allpred[2].loc[q.case_id],q.case_id)
        r=q.ctxV3_resource_1.astype(str);missing=r.str.strip().eq('')|r.eq('NONE');known=r.isin(seen)&~missing
        summary['resource1'][str(k)]={name:metrics(q.loc[mask,TARGET],allpred[k].loc[q.loc[mask,'case_id']],q.loc[mask,'case_id']) for name,mask in [('seen',known),('unseen',~known&~missing),('missing',missing)]}
        dt=q.document.astype(str);overlap=dt.isin(train_docs)
        summary['document_overlap'][str(k)]={'training_doc_cases':int(overlap.sum()),'validation_doc_cases':int(dt.isin(val_docs).sum()),'train_unseen_document_metrics':metrics(q.loc[~overlap,TARGET],allpred[k].loc[q.loc[~overlap,'case_id']],q.loc[~overlap,'case_id'])}
    common=frames[5]
    for k in (2,3,5):summary['common_eval_native_models'][str(k)]=metrics(common[TARGET],allpred[k].loc[common.case_id],common.case_id)
    q=frames[2]
    prior=train[TARGET].mean()
    t=train.groupby('featA_last_activity')[TARGET].agg(['sum','count']);t['score']=(t['sum']+20*prior)/(t['count']+20)
    for n,s in {'fixed_control_marker':q.featA_last_activity.isin(RULE_ACTIVITIES).astype(float),'train_only_activity_rate':q.featA_last_activity.map(t.score).fillna(prior)}.items():
        summary['rules'][n]=metrics(q[TARGET],s,q.case_id)
    summary['random_expected_hits_at_10']=math.ceil(len(q)*.1)*float(q[TARGET].mean())
    # Diagnostic group and drift measures – no labels used for model adjustment.
    from sklearn.metrics import brier_score_loss
    score=allpred[2].loc[q.case_id].to_numpy()
    summary['calibration_diagnostic']={'mean_raw_score':float(score.mean()),'observed_prevalence':float(q[TARGET].mean()),'raw_brier_if_interpreted_as_probability':float(brier_score_loss(q[TARGET],score)),'training_prior_brier':float(brier_score_loss(q[TARGET],np.full(len(q),prior)))}
    (a.out/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    # Save only aggregate results to handoff; prediction rows stay private and are not delivered.
    print(json.dumps({'native':{k:{l:d[l] for l in ['n','positives','ap','roc_auc','p_at_10','r_at_10','hits_at_10']} for k,d in summary['native'].items()},'common':summary['common_eval_native_models']},indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['inputs','locked','updates','full','events','out']:p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
