"""Research inference adapter. No labels, no full traces, no post-anchor features."""
import math
import hashlib
import json
from pathlib import Path
from collections import Counter
import pandas as pd
from catboost import CatBoostClassifier

TARGETS={'Change Price','Change Quantity','Cancel Goods Receipt','Cancel Invoice Receipt'}
ACTIVITIES=['Change Approval for Purchase Order','Create Purchase Order Item','Create Purchase Requisition Item','Delete Purchase Order Item','Receive Order Confirmation','Record Goods Receipt','Record Service Entry Sheet','SRM: Complete','SRM: Created','Vendor creates invoice']
FEATURES=['featA_flow_type','featA_spend_area','featA_first_activity','featA_last_activity','featA_elapsed_seconds','featA_pred_hour','featA_pred_dayofweek','featB_unique_activity_count','featB_repeat_count','featB_has_repeat','featB_mean_step_seconds','featB_max_step_seconds','featB_last2_transition']+['featB_cnt_'+x.lower().replace(' ','_') for x in ACTIVITIES]+['ctxV3_resource_1','ctxV3_amount_1','ctxV3_resource_2','ctxV3_amount_2']

def make_online_features(observed_events,*,flow_type,spend_area,k):
    """Complete observed history through anchor, sorted by authoritative event_order.
    Same-timestamp additional events may be supplied for eligibility; their content is not used for features.
    Accepts only stages 3 and 5, not a stale prefix of an already advanced case.
    """
    if k not in (3,5):raise ValueError('Only 3/5 update stages supported')
    if not isinstance(flow_type,str) or not isinstance(spend_area,str):raise ValueError('As-of flow_type/spend_area strings required')
    q=pd.DataFrame(observed_events)
    req={'event_order','activity','event_time','resource','cum_net_worth_eur'}
    if not req<=set(q.columns) or len(q)<k:raise ValueError('Incomplete observed prefix')
    order=pd.to_numeric(q.event_order,errors='raise')
    if order.isna().any() or order.duplicated().any() or not ((order>=1)&(order%1==0)).all():raise ValueError('Invalid event order')
    q['event_order']=order
    q=q.sort_values('event_order',kind='stable').reset_index(drop=True)
    if any(pd.isna(v) or pd.Timestamp(v).tzinfo is None for v in q.event_time):raise ValueError('Timezone-aware event timestamps required')
    q['event_time']=pd.to_datetime(q.event_time,utc=True,errors='raise')
    if q.event_time.isna().any() or not q.event_time.is_monotonic_increasing:raise ValueError('Invalid event timestamps')
    if 'case_id' in q and q.case_id.nunique(dropna=False)!=1:raise ValueError('Multiple cases')
    if 'time_suspect' in q and q.time_suspect.fillna(True).any():raise ValueError('Suspect timestamps')
    if not q.activity.map(lambda a:isinstance(a,str) and bool(a)).all():raise ValueError('Invalid activities')
    t2=q.event_time.iloc[1];anchor=q.event_time.iloc[k-1];end=t2+pd.Timedelta(days=60)
    if q.event_time.iloc[-1]>anchor:raise ValueError('Observed case has progressed beyond requested stage')
    if anchor>=end:raise ValueError('Original forecast deadline reached')
    if q.activity.isin(TARGETS).any():raise ValueError('Target already observed at/before current timestamp')
    p=q.iloc[:k];a=p.iloc[0];b=p.iloc[-1]
    if not all(isinstance(r,str) for r in (a.resource,b.resource)):raise ValueError('Resource string required; use NONE for source missing category')
    v1,v2=float(a.cum_net_worth_eur),float(b.cum_net_worth_eur)
    if not all(math.isfinite(v) for v in (v1,v2)):raise ValueError('Nonfinite amount')
    steps=p.event_time.diff().dt.total_seconds().iloc[1:]
    counts=Counter(p.activity);unique=len(counts)
    x={'featA_flow_type':flow_type,'featA_spend_area':spend_area,'featA_first_activity':a.activity,'featA_last_activity':b.activity,
       'featA_elapsed_seconds':(anchor-a.event_time).total_seconds(),'featA_pred_hour':anchor.hour,'featA_pred_dayofweek':anchor.dayofweek,
       'featB_unique_activity_count':unique,'featB_repeat_count':k-unique,'featB_has_repeat':int(unique<k),'featB_mean_step_seconds':float(steps.mean()),'featB_max_step_seconds':float(steps.max()),
       'featB_last2_transition':p.activity.iloc[-2]+' -> '+b.activity}
    x.update({'featB_cnt_'+act.lower().replace(' ','_'):counts[act] for act in ACTIVITIES})
    x.update(ctxV3_resource_1=a.resource,ctxV3_amount_1=v1,ctxV3_resource_2=b.resource,ctxV3_amount_2=v2)
    assert list(x)==FEATURES
    return x,{'prefix_length':k,'prediction_time':anchor.isoformat(),'prediction_time_k2':t2.isoformat(),'forecast_deadline':end.isoformat(),'remaining_days':(end-anchor).total_seconds()/86400}

def load_update_model(k,model_dir):
    if k not in (3,5):raise ValueError('Only 3/5 update models are packaged')
    path=Path(model_dir)/f'native_k{k}.cbm'
    manifest=path.parent/'model_manifest.json'
    if manifest.exists():
        expected=json.loads(manifest.read_text())['models'][str(k)]
        if expected['file']!=path.name or hashlib.sha256(path.read_bytes()).hexdigest()!=expected['sha256']:raise ValueError('Model checksum or stage mismatch')
    m=CatBoostClassifier();m.load_model(str(path))
    if m.feature_names_!=FEATURES or list(m.classes_)!=[0,1]:raise ValueError('Model contract mismatch')
    m._process_xray_prefix_length=k
    return m

def predict_risk_update(observed_events,*,flow_type,spend_area,k,model):
    if getattr(model,'_process_xray_prefix_length',None)!=k:raise ValueError('Load the correct stage using load_update_model')
    if model.feature_names_!=FEATURES or list(model.classes_)!=[0,1]:raise ValueError('Model contract mismatch')
    x,meta=make_online_features(observed_events,flow_type=flow_type,spend_area=spend_area,k=k)
    score=float(model.predict_proba(pd.DataFrame([x],columns=FEATURES))[0,1])
    return {**meta,'risk_score':score,'model_version':f'v3_fixed_deadline_k{k}','score_calibrated':False}
