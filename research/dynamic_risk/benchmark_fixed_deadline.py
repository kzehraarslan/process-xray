"""Controlled and native landmark replay for Process X-Ray; frozen K2 deadline.
No tuning, no held-out test labels, no modification of original files.
"""
import argparse, hashlib, json, time, math
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

TARGET='label_future_event'
TARGETS={'Change Price','Change Quantity','Cancel Goods Receipt','Cancel Invoice Receipt'}
KS=(2,3,5)
RENAME={'ctxVP_resource_first':'ctxV3_resource_1','ctxVP_resource_current':'ctxV3_resource_2',
        'ctxVP_amount_first':'ctxV3_amount_1','ctxVP_amount_current':'ctxV3_amount_2'}
CAT=['featA_flow_type','featA_spend_area','featA_first_activity','featA_last_activity','featB_last2_transition','ctxV3_resource_1','ctxV3_resource_2']
CONFIG=dict(iterations=300,depth=6,learning_rate=.05,l2_leaf_reg=3,auto_class_weights='Balanced',random_seed=42,has_time=True,thread_count=4,verbose=False,allow_writing_files=False,task_type='CPU')
DAY=86400

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def idhash(d):return hashlib.sha256(json.dumps(d.case_id.tolist()).encode()).hexdigest()
def js(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def load_base(path,partition,features):
    d=pd.read_parquet(path).rename(columns=RENAME)
    assert d.case_id.is_unique and d.case_id.eq(d.group_id).all()
    assert d.partition.eq(partition).all() and d.prefix_length.eq(2).all()
    assert d.prediction_time.is_monotonic_increasing
    assert d.prediction_time.eq(d.prediction_time_k2).all()
    assert (d.label_available_time-d.prediction_time==pd.Timedelta(days=60)).all()
    assert d[TARGET].isin([0,1]).all() and all(c in d for c in features)
    d=d.rename(columns={'prediction_time':'t2','label_available_time':'deadline'})
    return d[['case_id','group_id','partition','t2','deadline',TARGET]+features].copy()

def build_landmarks(base,events,features):
    """Only own-case raw events, bounded by original t2 + 60 days.
    Eligibility at K only depends on events through its prediction instant;
    the common comparison retrospectively restricts all K to K5 survivors.
    """
    b=base.set_index('case_id',drop=False)
    e=events[events.case_id.isin(b.index)].copy()
    assert not e.time_suspect.any() and e.event_time.notna().all()
    e=e.merge(b[['t2','deadline']],left_on='case_id',right_index=True,validate='many_to_one')
    e=e[e.event_time<=e.deadline].sort_values(['case_id','event_order'],kind='stable').copy()
    assert not e.duplicated(['case_id','event_order']).any()
    e['pos']=e.groupby('case_id',sort=False).cumcount()+1
    e['activity']=e.activity.astype(str)
    e['resource']=e.resource.astype(str)
    assert e.groupby('case_id').purchase_document_id.nunique().max()==1
    es=e[e.pos<=5].copy()
    second=es[es.pos==2].set_index('case_id').loc[b.index]
    first=es[es.pos==1].set_index('case_id').loc[b.index]
    assert second.event_time.eq(b.t2).all()
    assert first.event_time.le(b.t2).all()
    assert not es.loc[es.pos<=2,'activity'].isin(TARGETS).any()
    # Whole eligible frozen cohort independently reconciled, not the held-out test.
    targets=e[e.activity.isin(TARGETS)]
    assert not (targets.event_time<=targets.t2).any()
    first_target=targets.groupby('case_id').event_time.min().reindex(b.index)
    assert np.array_equal(first_target.notna().astype(int).to_numpy(),b[TARGET].to_numpy())
    frames={};stats={}
    doc=first.purchase_document_id.astype(str)
    for k in KS:
        current=es[es.pos==k].set_index('case_id').reindex(b.index)
        anchor=current.event_time
        reached=anchor.notna()
        not_deadline=anchor.lt(b.deadline)
        past_target=first_target.notna()&first_target.le(anchor)
        p=es[es.pos<=k].copy()
        max_time=p.groupby('case_id').event_time.max().reindex(b.index)
        bad_order=reached&max_time.ne(anchor)
        eligible=reached&not_deadline&~past_target&~bad_order
        # Preserve original K2 population, including any weird boundary; fail if mismatch.
        if k==2:assert eligible.all()
        ix=b.index[eligible];root=b.loc[ix].copy()
        cur=current.loc[ix];fst=first.loc[ix]
        p=p[p.case_id.isin(ix)].copy()
        p['step']=p.groupby('case_id',sort=False).event_time.diff().dt.total_seconds()
        assert (p.loc[p.pos>1,'step']>=0).all(), 'nonmonotone prefix'
        assert p.groupby('case_id').size().eq(k).all()
        prev=p[p.pos==k-1].set_index('case_id').loc[ix]
        gr=p.groupby('case_id',sort=False)
        x=root.copy()
        x['prediction_time']=cur.event_time
        x['prefix_length']=k
        x['document']=doc.loc[ix]
        x['delay_days']=(x.prediction_time-x.t2).dt.total_seconds()/DAY
        x['remaining_days']=(x.deadline-x.prediction_time).dt.total_seconds()/DAY
        x['featA_first_activity']=fst.activity
        x['featA_last_activity']=cur.activity
        x['featA_elapsed_seconds']=(cur.event_time-fst.event_time).dt.total_seconds()
        x['featA_pred_hour']=cur.event_time.dt.hour
        x['featA_pred_dayofweek']=cur.event_time.dt.dayofweek
        x['featB_unique_activity_count']=gr.activity.nunique().reindex(ix)
        x['featB_repeat_count']=k-x.featB_unique_activity_count
        x['featB_has_repeat']=x.featB_repeat_count.gt(0).astype(int)
        x['featB_mean_step_seconds']=gr.step.mean().reindex(ix)
        x['featB_max_step_seconds']=gr.step.max().reindex(ix)
        x['featB_last2_transition']=prev.activity+' -> '+cur.activity
        counts=pd.crosstab(p.case_id,p.activity)
        for c in features:
            if c.startswith('featB_cnt_'):
                cols=[q for q in counts.columns if 'featB_cnt_'+q.lower().replace(' ','_')==c]
                assert len(cols)<=1
                x[c]=counts[cols[0]].reindex(ix,fill_value=0) if cols else 0
        x['ctxV3_resource_1']=fst.resource;x['ctxV3_resource_2']=cur.resource
        x['ctxV3_amount_1']=fst.cum_net_worth_eur;x['ctxV3_amount_2']=cur.cum_net_worth_eur
        assert x.prediction_time.lt(x.deadline).all()
        y=((first_target.loc[ix]>x.prediction_time)&(first_target.loc[ix]<=x.deadline)).astype(int)
        assert np.array_equal(y.to_numpy(),x[TARGET].to_numpy())
        for c in CAT:x[c]=x[c].astype(str)
        assert not x[features].isna().any().any()
        assert np.isfinite(x[[c for c in features if c not in CAT]].to_numpy(float)).all()
        if k==2:
            for c in features:
                a=b.loc[ix,c]
                equal=np.array_equal(a.astype(str).to_numpy(),x[c].to_numpy()) if c in CAT else np.allclose(a.to_numpy(float),x[c].to_numpy(float),rtol=0,atol=1e-8)
                assert equal, f'K2 feature mismatch: {c}'
        # Sequential exclusive exclusions; an early target may also prevent reaching K.
        reasons={'not_reached_by_deadline':~reached,
                 'at_deadline':reached&~not_deadline,
                 'target_already_observed':reached&not_deadline&past_target,
                 'prefix_timestamp_order':reached&not_deadline&~past_target&bad_order,
                 'eligible':eligible}
        stats[k]={}
        for split in ['train','validation']:
            mask=b.partition.eq(split)
            sel=x[x.partition.eq(split)]
            stats[k][split]={'cases':len(sel),'positives':int(sel[TARGET].sum()),'coverage':len(sel)/int(mask.sum()),
                'positive_coverage':int(sel[TARGET].sum())/int(b.loc[mask,TARGET].sum()),
                'median_delay_days':float(sel.delay_days.median()),'p90_delay_days':float(sel.delay_days.quantile(.9)),
                'zero_delay_share':float(sel.delay_days.eq(0).mean()),'median_remaining_days':float(sel.remaining_days.median()),
                'after_original_last_decision':int(sel.prediction_time.gt(b.loc[mask,'t2'].max()).sum()),
                'exclusions':{n:{'cases':int((m&mask).sum()),'positives':int(b.loc[m&mask,TARGET].sum())} for n,m in reasons.items()}}
            assert sum(v['cases'] for v in stats[k][split]['exclusions'].values())==int(mask.sum())
        frames[k]=x.reset_index(drop=True)
    assert set(frames[5].case_id)<=set(frames[3].case_id)<=set(frames[2].case_id)
    return frames,stats

def metrics(y,score,ids):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float);ids=np.asarray(ids)
    assert len(y)==len(score)==len(ids) and np.isfinite(score).all()
    n=len(y);pos=int(y.sum())
    if n==0 or pos==0 or pos==n:return {'n':n,'positives':pos,'ap':None,'unstable':True}
    r=np.lexsort((ids,-score));k10=math.ceil(.1*n);k5=math.ceil(.05*n);h=int(y[r[:k10]].sum())
    return dict(n=n,positives=pos,prevalence=pos/n,ap=float(average_precision_score(y,score)),roc_auc=float(roc_auc_score(y,score)),p_at_5=float(y[r[:k5]].mean()),p_at_10=h/k10,r_at_10=h/pos,hits_at_10=h,budget=k10,lift_at_10=(h/k10)/(pos/n),f1_at_05=float(f1_score(y,score>=.5,zero_division=0)),unstable=pos<20)

def fit(a,b,fs):
    assert len(a) and len(b) and not set(a.case_id)&set(b.case_id)
    assert a.deadline.max()<b.t2.min()
    assert a[TARGET].nunique()==2
    a=a.sort_values(['prediction_time','case_id'],kind='stable')
    model=CatBoostClassifier(**CONFIG)
    start=time.monotonic()
    model.fit(a[fs],a[TARGET],cat_features=[fs.index(c) for c in CAT])
    p=model.predict_proba(b[fs])[:,1]
    return model,p,time.monotonic()-start

def subset(d,ids):
    x=d.set_index('case_id',drop=False).loc[list(ids)].reset_index(drop=True)
    assert x.case_id.tolist()==list(ids)
    return x

def score_metrics(frame,p):return metrics(frame[TARGET],p,frame.case_id)

def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((args.inputs/'v3_architecture_benchmark_plan.json').read_text())
    fs=plan['feature_columns'];assert len(fs)==27 and len(set(fs))==27
    # Fixed protocol is saved before any outer metrics.
    js(out/'protocol.json',{'hypothesis':'later observed events help rank still-event-free cases, with identical original t2+60d deadline and original K2 labels',
        'model':CONFIG,'features':fs,'folds':plan['folds'],'matched':'K5-eligible IDs held identical at all K for train and eval; retrospective selection only',
        'native':'train on stage-eligible original train cases; evaluate stage-eligible original validation cases; later anchors may extend beyond K2 landmark calendar but never beyond their original deadline',
        'inner':'fixed models at original landmark start, all fit deadlines strictly before evaluation start; no tuning, report matched and native',
        'decision':'no production promotion; optional later update candidate only if matched AP/P10 both improve and stage-native AP/P10 improve on same evaluation cases in at least two inner folds with >=20 eval positives and >=50 fit positives, plus outer improvement; fresh validation still required',
        'data_hashes':{p.name:sha(p) for p in [args.inputs/'K2_train.parquet',args.inputs/'K2_validation.parquet',args.inputs/'v3_architecture_benchmark_plan.json',args.events,args.paired]}})
    a=load_base(args.inputs/'K2_train.parquet','train',fs);b=load_base(args.inputs/'K2_validation.parquet','validation',fs)
    assert (len(a),int(a[TARGET].sum()),len(b),int(b[TARGET].sum()))==(53408,2835,42532,1786)
    assert idhash(a)==plan['training_case_id_sha256'] and not set(a.case_id)&set(b.case_id) and a.deadline.max()<b.t2.min()
    base=pd.concat([a,b],ignore_index=True)
    cols=['case_id','event_order','event_time','activity','resource','cum_net_worth_eur','purchase_document_id','time_suspect']
    # Select only frozen research case IDs before any target extraction.
    raw=pq.read_table(args.events,columns=cols).to_pandas()
    raw=raw[raw.case_id.isin(set(base.case_id))].copy()
    frames,stats=build_landmarks(base,raw,fs);del raw
    js(out/'cohorts.json',stats)
    print('COHORTS',json.dumps({k:{s:{l:x[l] for l in ('cases','positives','median_delay_days')} for s,x in v.items()} for k,v in stats.items()}),flush=True)
    train={k:d[d.partition.eq('train')].copy() for k,d in frames.items()}
    val={k:d[d.partition.eq('validation')].copy() for k,d in frames.items()}
    # Reuse exact historical fold calendars. No model/config selection from outer validation.
    inner=[]
    for i,f in enumerate(plan['folds'],1):
        start=pd.Timestamp(f['evaluation_start']);end=pd.Timestamp(f['evaluation_end_exclusive'])
        A={k:d[d.deadline.lt(start)].copy() for k,d in train.items()}
        B={k:d[d.t2.ge(start)&d.t2.lt(end)].copy() for k,d in train.items()}
        assert idhash(A[2])==f['fit_case_id_sha256'] and idhash(B[2])==f['evaluation_case_id_sha256']
        rec={'fold':i,'start':str(start),'native':{},'matched':{}}
        native_pred={};commonA=A[5].case_id.tolist();commonB=B[5].case_id.tolist()
        for k in KS:
            print('INNER',i,'native',k,len(A[k]),len(B[k]),flush=True)
            if A[k][TARGET].nunique()!=2 or B[k][TARGET].nunique()!=2:
                rec['native'][str(k)]={'skipped':True,'fit_n':len(A[k]),'fit_pos':int(A[k][TARGET].sum())};continue
            _,s,secs=fit(A[k],B[k],fs);native_pred[k]=pd.Series(s,index=B[k].case_id)
            m=score_metrics(B[k],s)
            m.update(fit_n=len(A[k]),fit_pos=int(A[k][TARGET].sum()),seconds=secs)
            if 2 in native_pred:m['k2_same_cases']=score_metrics(B[k],native_pred[2].loc[B[k].case_id])
            rec['native'][str(k)]=m
        for k in KS:
            ca=subset(A[k],commonA);cb=subset(B[k],commonB)
            if ca[TARGET].nunique()!=2 or cb[TARGET].nunique()!=2:
                rec['matched'][str(k)]={'skipped':True,'fit_n':len(ca),'fit_pos':int(ca[TARGET].sum())};continue
            print('INNER',i,'matched',k,len(ca),len(cb),flush=True)
            if k==5 and k in native_pred:
                s=native_pred[5].loc[commonB].to_numpy();secs=0.
            else:_,s,secs=fit(ca,cb,fs)
            m=score_metrics(cb,s);m.update(fit_n=len(ca),fit_pos=int(ca[TARGET].sum()),seconds=secs)
            rec['matched'][str(k)]=m
        inner.append(rec);js(out/'inner.json',inner)
    # Frozen K2 reference scores, exact label/time check.
    pair=pd.read_parquet(args.paired).set_index('case_id').loc[val[2].case_id]
    assert np.array_equal(pair.validation_label,val[2][TARGET]) and np.array_equal(pair.prediction_time.to_numpy(),val[2].t2.to_numpy())
    s2=pd.Series(pair.score_v3.to_numpy(),index=val[2].case_id)
    outer={'native':{},'matched':{},'native_common_eval':{},'common_delay':{},'model_config':CONFIG}
    allpred={2:s2};outer['native']['2']=score_metrics(val[2],s2)
    for k in (3,5):
        print('OUTER native',k,len(train[k]),len(val[k]),flush=True)
        model,s,secs=fit(train[k],val[k],fs);allpred[k]=pd.Series(s,index=val[k].case_id)
        outer['native'][str(k)]=score_metrics(val[k],s)
        outer['native'][str(k)].update(seconds=secs,fit_n=len(train[k]),fit_pos=int(train[k][TARGET].sum()),k2_same_cases=score_metrics(val[k],s2.loc[val[k].case_id]))
        # Research checkpoint, no application wiring.
        model.save_model(str(out/f'native_k{k}.cbm'))
    commonA=train[5].case_id.tolist();commonB=val[5].case_id.tolist();z={}
    for k in KS:
        ca=subset(train[k],commonA);cb=subset(val[k],commonB)
        assert np.array_equal(cb[TARGET],val[5][TARGET]) and np.array_equal(ca[TARGET],train[5][TARGET])
        assert cb.deadline.eq(val[5].deadline.reset_index(drop=True)).all() and ca.deadline.eq(train[5].deadline.reset_index(drop=True)).all()
        print('OUTER matched',k,len(ca),len(cb),flush=True)
        if k==5:s=allpred[k].loc[commonB].to_numpy();secs=0.
        else:_,s,secs=fit(ca,cb,fs)
        z[k]=s;outer['matched'][str(k)]=score_metrics(cb,s)
        outer['matched'][str(k)].update(seconds=secs,fit_n=len(ca),fit_pos=int(ca[TARGET].sum()))
        outer['native_common_eval'][str(k)]=score_metrics(cb,allpred[k].loc[commonB])
        outer['common_delay'][str(k)]={'median_days':float(cb.delay_days.median()),'p90_days':float(cb.delay_days.quantile(.9)),
            'median_remaining_days':float(cb.remaining_days.median()),'zero_delay_share':float(cb.delay_days.eq(0).mean())}
    # Document-cluster paired bootstrap on same cases; exploratory conditional intervals.
    q=val[5].reset_index(drop=True);groups=list(q.groupby('document',sort=False).indices.values());rng=np.random.default_rng(42)
    diffs={3:[],5:[]};y=q[TARGET].to_numpy();ids=q.case_id.to_numpy()
    for _ in range(400):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        if not 0<y[ix].sum()<len(ix):continue
        m=metrics(y[ix],z[2][ix],ids[ix])
        for k in (3,5):
            o=metrics(y[ix],z[k][ix],ids[ix]);diffs[k].append([o['ap']-m['ap'],o['p_at_10']-m['p_at_10']])
    outer['paired_bootstrap_matched']={str(k):{'draws':len(v),'ap_delta_ci95':np.quantile(v,[.025,.975],axis=0)[:,0].tolist(),'p10_delta_ci95':np.quantile(v,[.025,.975],axis=0)[:,1].tolist()} for k,v in diffs.items()}
    # Check pre-defined consistency guard (native K2 on same cases, no tuning).
    for k in (3,5):
        good=[]
        for r in inner:
            m=r['native'][str(k)];c=m.get('k2_same_cases',{})
            if m.get('fit_pos',0)>=50 and m.get('positives',0)>=20 and m.get('ap') is not None and c.get('ap') is not None:
                good.append({'fold':r['fold'],'ap_delta':m['ap']-c['ap'],'p10_delta':m['p_at_10']-c['p_at_10'],'both':m['ap']>c['ap'] and m['p_at_10']>c['p_at_10']})
        m=outer['matched'][str(k)];c=outer['matched']['2'];n=outer['native'][str(k)];b2=n['k2_same_cases']
        outer.setdefault('decision_guard',{})[str(k)]={'adequate_inner_folds':good,'matched_both':m['ap']>c['ap'] and m['p_at_10']>c['p_at_10'],'native_outer_both':n['ap']>b2['ap'] and n['p_at_10']>b2['p_at_10'],
            'candidate':bool(m['ap']>c['ap'] and m['p_at_10']>c['p_at_10'] and n['ap']>b2['ap'] and n['p_at_10']>b2['p_at_10'] and sum(x['both'] for x in good)>=2 and all(x['both'] for x in good))}
    js(out/'final.json',outer)
    print('FINISHED',json.dumps(outer),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--events',type=Path,required=True);ap.add_argument('--paired',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);run(ap.parse_args())
