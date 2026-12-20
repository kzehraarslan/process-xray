"""Validate the uploaded Mac K2 artifact against every saved validation score before testing."""
import argparse,json,shutil,platform
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier,Pool
from benchmark_fixed_deadline import load_base,sha,idhash,metrics,CAT,TARGET
from predict_landmark import FEATURES,load_update_model
def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    plan=json.loads(a.original_protocol.read_text())
    for p in [a.inputs/'K2_train.parquet',a.inputs/'K2_validation.parquet',a.paired,a.full,a.events,Path(__file__).parent/'run_locked_test.py',Path(__file__).parent/'benchmark_fixed_deadline.py',Path(__file__).parent/'predict_landmark.py']:
        assert sha(p)==plan['checksums'][p.name],p
    assert json.loads((a.updates/'model_manifest.json').read_text())==plan['updates_manifest']
    for k in (3,5):load_update_model(k,a.updates)
    train=load_base(a.inputs/'K2_train.parquet','train',FEATURES)
    b=load_base(a.inputs/'K2_validation.parquet','validation',FEATURES)
    assert idhash(train)==plan['training_ids_sha256'] and idhash(b)==plan['validation_ids_sha256']
    m=CatBoostClassifier();m.load_model(str(a.model))
    assert m.feature_names_==FEATURES and list(m.classes_)==[0,1] and m.tree_count_==300
    params=m.get_all_params()
    for p in ('iterations','depth','learning_rate','l2_leaf_reg','loss_function','random_seed','boosting_type'):
        expected=plan['k2_config'][p];actual=params[p]
        assert np.isclose(actual,expected,rtol=1e-6,atol=1e-8) if isinstance(expected,(int,float)) else actual==expected,(p,actual,expected)
    saved=pd.read_parquet(a.paired,columns=['case_id','prediction_time','validation_label','score_v3']).set_index('case_id').loc[b.case_id]
    assert np.array_equal(saved.validation_label,b[TARGET]) and np.array_equal(saved.prediction_time.to_numpy(),b.t2.to_numpy())
    scores=m.predict_proba(b[FEATURES])[:,1];diff=float(np.max(np.abs(scores-saved.score_v3.to_numpy())))
    check={'artifacts':'Uploaded Mac model, reconstructed with exact original validation scores; no refitting here','uploaded_model_sha256':sha(a.model),'validated_cases':len(b),'max_abs_score_difference':diff,'metrics':metrics(b[TARGET],scores,b.case_id),'passed':diff<=1e-12,'runtime':platform.platform()}
    (a.out/'k2_validation_parity.json').write_text(json.dumps(check,indent=2))
    print('UPLOADED K2 PARITY',diff,'AP',check['metrics']['ap'],flush=True)
    if not check['passed']:raise RuntimeError('PARITY GATE FAILED; NO TEST EVALUATION')
    shutil.copyfile(a.model,a.out/'frozen_k2.cbm')
    assert sha(a.out/'frozen_k2.cbm')==check['uploaded_model_sha256']
    plan['k2_artifact_sha256']=sha(a.model)
    plan['k2_artifact_origin']='Mac reconstruction with every saved validation score matched independently in the test runtime'
    plan['k2_verifier_sha256']=sha(__file__)
    plan['test_labels_opened']=False
    (a.out/'protocol.json').write_text(json.dumps(plan,indent=2))
    # Independently compute exact-model SHAP, on validation data only.
    sample=b[FEATURES].sample(2000,random_state=42)
    values=m.get_feature_importance(Pool(sample,cat_features=[c for c in FEATURES if c in CAT]),type='ShapValues',thread_count=4)
    raw=m.predict(sample,prediction_type='RawFormulaVal')
    err=float(np.max(np.abs(values.sum(axis=1)-raw)))
    assert err<1e-8
    (a.out/'k2_shap.json').write_text(json.dumps({'score_parity_verified':True,'artifact_sha256':sha(a.model),'sample':'2000 random validation cases seed 42','scale':'raw log-odds; predictive association, not causation','max_additivity_error':err,'mean_abs_shap':sorted([{'feature':f,'value':float(v)} for f,v in zip(FEATURES,np.abs(values[:,:-1]).mean(axis=0))],key=lambda x:-x['value'])},indent=2))
    print('K2 exact artifact verified and SHAP computed; no test access',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['model','original-protocol','inputs','paired','updates','out','full','events']:p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
