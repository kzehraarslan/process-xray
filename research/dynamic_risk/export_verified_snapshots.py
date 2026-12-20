"""Re-score saved native models, verify against measured results, export label-free replay rows."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from benchmark_fixed_deadline import load_base,build_landmarks,score_metrics,js,TARGET
from predict_landmark import FEATURES,load_update_model,make_online_features,predict_risk_update

def run(args):
    final=json.loads((args.results/'final.json').read_text())
    plan=json.loads((args.inputs/'v3_architecture_benchmark_plan.json').read_text())
    assert FEATURES==plan['feature_columns']
    cols=['case_id','event_order','event_time','activity','resource','cum_net_worth_eur','purchase_document_id','time_suspect']
    b=load_base(args.inputs/'K2_validation.parquet','validation',FEATURES)
    a=load_base(args.inputs/'K2_train.parquet','train',FEATURES)
    raw=pq.read_table(args.events,columns=cols).to_pandas()
    raw=raw[raw.case_id.isin(set(a.case_id)|set(b.case_id))].copy()
    frames,_=build_landmarks(pd.concat([a,b],ignore_index=True),raw,FEATURES)
    pair=pd.read_parquet(args.paired).set_index('case_id')
    out=[];records={}
    for k in (2,3,5):
        q=frames[k][frames[k].partition.eq('validation')].reset_index(drop=True)
        if k==2:s=pair.loc[q.case_id,'score_v3'].to_numpy()
        else:
            m=load_update_model(k,args.results);s=m.predict_proba(q[FEATURES])[:,1]
            # Check real online adapter against offline representation and batch score.
            sample=q.sample(min(120,len(q)),random_state=42)
            by=raw[raw.case_id.isin(set(sample.case_id))].groupby('case_id',sort=False)
            for i,r in sample.iterrows():
                e=by.get_group(r.case_id);e=e[e.event_time<=r.prediction_time].sort_values('event_order').copy()
                x,_=make_online_features(e,flow_type=r.featA_flow_type,spend_area=r.featA_spend_area,k=k)
                for c in FEATURES:
                    if isinstance(x[c],str):assert x[c]==r[c],(c,k)
                    else:assert np.isclose(x[c],r[c],rtol=0,atol=1e-8),(c,k)
                u=predict_risk_update(e,flow_type=r.featA_flow_type,spend_area=r.featA_spend_area,k=k,model=m)
                assert np.isclose(u['risk_score'],s[i],rtol=0,atol=1e-12)
        measured=score_metrics(q,s)
        for key in ['ap','roc_auc','p_at_5','p_at_10','r_at_10','hits_at_10']:
            assert np.isclose(measured[key],final['native'][str(k)][key],rtol=0,atol=1e-12),(key,k)
        z=q[['case_id','prediction_time','t2','deadline']].rename(columns={'t2':'prediction_time_k2','deadline':'forecast_deadline'}).copy()
        z['prefix_length']=k;z['risk_score']=s
        z['model_version']='v3_catboost' if k==2 else f'v3_fixed_deadline_k{k}'
        z['score_calibrated']=False
        out.append(z)
        records[str(k)]={'rows':len(z),'metrics_reproduced':True,'online_examples_verified':0 if k==2 else len(sample)}
    result=pd.concat(out,ignore_index=True)
    assert not result.duplicated(['case_id','prefix_length']).any()
    assert result.prediction_time.lt(result.forecast_deadline).all()
    assert result.risk_score.between(0,1).all() and not result.isna().any().any()
    assert not any('label' in c for c in result.columns)
    args.out.mkdir(parents=True,exist_ok=False);path=args.out/'dynamic_validation_snapshots.csv'
    result.to_csv(path,index=False)
    # CSV roundtrip and score parity.
    saved=pd.read_csv(path,float_precision='round_trip')
    assert np.array_equal(saved.risk_score,result.risk_score) and len(saved)==len(result)
    js(args.out/'snapshot_verification.json',{'stages':records,'total_rows':len(result),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'columns':result.columns.tolist(),'labels_excluded':True,'scores_uncalibrated':True})
    print('VERIFIED',json.dumps(records),'rows',len(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--events',type=Path,required=True);p.add_argument('--paired',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
