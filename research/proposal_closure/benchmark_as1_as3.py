"""Process X-Ray: predeclared AS1/H1 & AS3/H2 comparisons, historic validation only."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from catboost import CatBoostClassifier, Pool

TARGET="label_future_event"
TRAIN_HASH="4d8097aae0ca66862b9f6d6d5b4dc69592f051e2c35de53dd83cb3c9d5cd4631"
VALID_HASH="5a615b6c0dcbd8d956560abdbc7c8547eebd5417d033c338f32e29e5f5e30e61"
CONTEXT=["ctxVP_resource_first","ctxVP_amount_first","ctxVP_resource_current","ctxVP_amount_current"]
# A simple, fixed review heuristic: current documented correction / control markers.
# They are not asserted to be errors. Not optimized; prior historical validation has been inspected.
RULE_ACTIVITIES=["Vendor creates debit memo","Change Approval for Purchase Order","Change Delivery Indicator","Delete Purchase Order Item","Block Purchase Order Item","Set Payment Block"]
CB=dict(iterations=300,depth=6,learning_rate=.05,l2_leaf_reg=3,auto_class_weights="Balanced",random_seed=42,has_time=True,thread_count=4,verbose=False,allow_writing_files=False,task_type="CPU")
RF=dict(n_estimators=150,max_depth=18,min_samples_leaf=5,class_weight="balanced_subsample",random_state=42,n_jobs=4)
LR=dict(max_iter=2000,class_weight="balanced",random_state=42)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def idhash(d):return hashlib.sha256(json.dumps(d.case_id.tolist()).encode()).hexdigest()
def metrics(y,s,ids):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float);ids=np.asarray(ids)
    assert len(y)==len(s)==len(ids) and np.isfinite(s).all()
    r=np.lexsort((ids,-s)); n=len(y); p=int(y.sum()); out=dict(n=n,positive=p,prevalence=p/n,ap=float(average_precision_score(y,s)),roc_auc=float(roc_auc_score(y,s)))
    for k in (5,10):
        q=math.ceil(n*k/100); h=int(y[r[:q]].sum())
        cut=s[r[q-1]];above=s>cut;ties=s==cut
        expected=float(y[above].sum())+(q-int(above.sum()))*float(y[ties].mean())
        out[f"budget_{k}"]=q;out[f"hits_{k}"]=h;out[f"precision_{k}"]=h/q;out[f"recall_{k}"]=h/p;out[f"lift_{k}"]=(h/q)/(p/n)
        out[f"tie_expected_hits_{k}"]=expected;out[f"cutoff_tie_count_{k}"]=int(ties.sum())
    return out
def score_diagnostic(y,s):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float)
    bins=[]
    for i in range(10):
        m=(s>=i/10)&((s<(i+1)/10) if i<9 else (s<=1))
        if m.any():bins.append(dict(lower=i/10,upper=(i+1)/10,n=int(m.sum()),mean_score=float(s[m].mean()),observed_rate=float(y[m].mean())))
    return dict(brier_if_scores_interpreted_as_probabilities=float(brier_score_loss(y,s)),mean_score=float(s.mean()),observed_rate=float(y.mean()),bins=bins)
def preprocessor(x):
    n=x.select_dtypes(include="number").columns.tolist(); c=[i for i in x if i not in n]
    return ColumnTransformer([("n",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),n),("c",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),c)])
def validate_split(d,which):
    assert d.case_id.is_unique and d.group_id.eq(d.case_id).all()
    assert d.prefix_length.eq(2).all() and d.partition.eq(which).all()
    assert d[TARGET].isin([0,1]).all()
    assert (d.label_available_time-d.prediction_time).eq(pd.Timedelta(days=60)).all()
    assert d.prediction_time.eq(d.prediction_time_k2).all()
    assert idhash(d)==({"train":TRAIN_HASH,"validation":VALID_HASH}[which])
    assert (len(d),int(d[TARGET].sum()))==({"train":(53408,2835),"validation":(42532,1786)}[which])
    if which=="train":assert d.label_available_time.max()<pd.Timestamp("2018-06-01",tz="UTC")
    else:
        assert d.prediction_time.min()>=pd.Timestamp("2018-06-01",tz="UTC")
        assert d.label_available_time.max()<pd.Timestamp("2018-10-01",tz="UTC")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--inputs",type=Path,required=True);ap.add_argument("--paired",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    tr=pd.read_parquet(args.inputs/"K2_train.parquet")
    validate_split(tr,"train")
    fa=[c for c in tr if c.startswith("featA_")];fb=[c for c in tr if c.startswith("featB_")]
    assert len(fa)==7 and len(fb)==16 and set(CONTEXT)<=set(tr)
    A_strict=[c for c in fa if c!="featA_first_activity"]
    sets={"A":fa,"A_plus_B":fa+fb,"A_strict_current":A_strict,"V3":fa+fb+CONTEXT}
    combos=[(family,fset) for family in ("logistic_regression","random_forest","catboost") for fset in ("A","A_plus_B")]+[("catboost","A_strict_current"),("catboost","V3")]
    plan=dict(goal="AS1/H1 + AS3/H2; V3 reproduction/SHAP + raw score calibration diagnostic",feature_sets=sets,combinations=combos,params=dict(lr=LR,rf=RF,cb=CB),train_hash=TRAIN_HASH,validation_hash=VALID_HASH,train_file_sha=sha(args.inputs/"K2_train.parquet"),validation_file_sha=sha(args.inputs/"K2_validation.parquet"),fixed_rule=RULE_ACTIVITIES,empirical_rule="Training-only last-activity empirical rate, smoothing alpha=20 toward overall training prevalence; unseen -> train prior",ranking="Score descending, case_id ascending; ceil 5% and 10%; report boundary ties and expected hits under random tie-break",no_tuning=True,test_access=False,known_limitation="Historically reused validation, hypothesis checks exploratory; inherited trace attributes not independently as-of audited")
    (args.out/"plan.json").write_text(json.dumps(plan,indent=2,ensure_ascii=False))
    # Fit all configurations before validation evaluation; fixed configurations, no model selection.
    fits={}
    for family,fset in combos:
        fs=sets[fset]; x=tr[fs];t=time.monotonic()
        if family=="catboost":
            model=CatBoostClassifier(**CB);model.fit(x,tr[TARGET],cat_features=[c for c in fs if not pd.api.types.is_numeric_dtype(x[c])])
        else:
            classifier=LogisticRegression(**LR) if family=="logistic_regression" else RandomForestClassifier(**RF)
            model=Pipeline([("prep",preprocessor(x)),("classifier",classifier)]).fit(x,tr[TARGET])
        name=family+"__"+fset;fits[name]=(model,fs,time.monotonic()-t)
        print("FIT",name,round(fits[name][2],2),flush=True)
    va=pd.read_parquet(args.inputs/"K2_validation.parquet")
    validate_split(va,"validation")
    assert not set(tr.case_id)&set(va.case_id) and tr.label_available_time.max()<va.prediction_time.min()
    y=va[TARGET].to_numpy();ids=va.case_id.to_numpy();prior=float(tr[TARGET].mean())
    scores={}
    result={"train":dict(n=len(tr),positive=int(tr[TARGET].sum()),prior=prior),"validation":dict(n=len(va),positive=int(y.sum()),prevalence=float(y.mean())),"models":{},"rules":{}}
    for name,(model,fs,seconds) in fits.items():
        s=model.predict_proba(va[fs])[:,list(model.classes_).index(1)]
        scores[name]=s;result["models"][name]={"features":len(fs),"seconds":seconds,**metrics(y,s,ids)}
        print("EVAL",name,"AP",round(result["models"][name]["ap"],6),"hits@10",result["models"][name]["hits_10"],flush=True)
    rate=tr.groupby("featA_last_activity",dropna=False)[TARGET].agg(["sum","count"]);rate["score"]=(rate["sum"]+20*prior)/(rate["count"]+20)
    rules={"fixed_control_marker":va.featA_last_activity.isin(RULE_ACTIVITIES).astype(float).to_numpy(),"train_last_activity_rate":va.featA_last_activity.map(rate.score).fillna(prior).to_numpy(),"dummy_prior":np.full(len(va),prior)}
    for n,s in rules.items():
        result["rules"][n]=metrics(y,s,ids); print("RULE",n,round(result["rules"][n]["ap"],6),result["rules"][n]["hits_10"],flush=True)
    result["random_expected"]={f"hits_{k}":math.ceil(len(y)*k/100)*float(y.mean()) for k in (5,10)}
    paired=pd.read_parquet(args.paired,columns=["case_id","prediction_time","validation_label","score_v3"])
    assert paired.case_id.is_unique and set(paired.case_id)==set(ids)
    paired=paired.set_index("case_id").loc[ids]
    assert np.array_equal(paired.validation_label.to_numpy(),y)
    assert np.array_equal(pd.to_datetime(paired.prediction_time,utc=True).to_numpy(),va.prediction_time.to_numpy())
    frozen=paired.score_v3.to_numpy();result["frozen_V3"]=metrics(y,frozen,ids)
    s=scores["catboost__V3"];delta=float(np.max(np.abs(s-frozen)))
    result["v3_reproduction"]=dict(max_abs_score_difference=delta,metrics_match=all(abs(result["models"]["catboost__V3"][m]-result["frozen_V3"][m])<1e-10 for m in ["ap","roc_auc","precision_10","recall_10"]))
    # Calibration *diagnostic* on the recorded scores. Not a fitted calibration.
    result["raw_score_diagnostics"]={"frozen_v3":score_diagnostic(y,frozen),"dummy_train_prior":score_diagnostic(y,np.full(len(y),prior))}
    # SHAP for frozen configuration refit, with deterministic random validation sample (no labels sampled by outcome).
    model,fs,_=fits["catboost__V3"];sample=va.sample(n=2000,random_state=42).loc[:,fs]
    pool=Pool(sample,cat_features=[c for c in fs if not pd.api.types.is_numeric_dtype(sample[c])])
    sh=model.get_feature_importance(pool,type="ShapValues",thread_count=4)
    raw=model.predict(sample,prediction_type="RawFormulaVal")
    assert np.allclose(sh.sum(axis=1),raw,rtol=1e-7,atol=1e-7)
    result["shap_refit"]=dict(sample_n=len(sample),seed=42,scale="raw log-odds contribution; not causal; refitted V3 CatBoost",max_additivity_error=float(np.max(np.abs(sh.sum(axis=1)-raw))),mean_abs_shap=sorted([dict(feature=f,value=float(v)) for f,v in zip(fs,np.abs(sh[:,:-1]).mean(axis=0))],key=lambda r:-r["value"]))
    result["paired_file_sha256"]=sha(args.paired);result["test_access"]=False
    result["runtime"]=dict(python=__import__("sys").version.split()[0],catboost=__import__("catboost").__version__,pandas=pd.__version__,numpy=np.__version__,sklearn=__import__("sklearn").__version__)
    (args.out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print("V3 max_abs_score_difference",delta,flush=True);print("COMPLETE",flush=True)
if __name__=="__main__":main()
