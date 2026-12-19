import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

pytest.importorskip('catboost')
from src.models.paired_generalization_v3 import ap_plan,weighted_ap,paired_bootstrap,status,verify_alignment,summarize


def test_weighted_ap_matches_sklearn_with_ties_and_zero_weights():
    y=np.array([0,1,1,0,1]);s=np.array([.8,.8,.3,.2,.2]);w=np.array([2,0,3,0,1])
    assert weighted_ap(ap_plan(y,s),w)==pytest.approx(average_precision_score(y,s,sample_weight=w))
    assert weighted_ap(ap_plan(y,s),np.zeros(5)) is None


def test_cluster_bootstrap_is_paired_and_deterministic():
    y=np.tile([0,1],120);s=np.linspace(0,1,len(y));docs=np.repeat(np.arange(120),2)
    a=paired_bootstrap(y,s,s,docs,repetitions=20)
    assert a['delta_pr_auc_percentile_95']==[0,0]
    assert a==paired_bootstrap(y,s,s,docs,repetitions=20)
    assert not paired_bootstrap(y[:20],s[:20],s[:20],docs[:20])['available']


def test_status_distinguishes_unknown_identities_from_missing():
    assert status(pd.Series(['a','NONE']),pd.Series(['a','b','NONE','',None])).tolist()==['seen','unseen','missing','missing','missing']


def test_alignment_rejects_reordered_cases():
    val=pd.DataFrame({'case_id':['a','b'],'label_future_event':[0,1],
                      'prediction_time':pd.to_datetime(['2018-06-01','2018-06-02'],utc=True)})
    p=val.rename(columns={'label_future_event':'validation_label'}).assign(score_v2=[.2,.8],score_v3=[.1,.9])
    verify_alignment(p,val)
    with pytest.raises(ValueError,match='IDs'):verify_alignment(p.iloc[::-1],val)


def test_lift_and_precision_use_within_subgroup_budget():
    p=pd.DataFrame({'validation_label':[1,0,1]+[0]*17,'score_v2':[.9,.9,.8]+[.1]*17,
                    'score_v3':[.9,.9,.8]+[.1]*17,'purchase_document_id':range(20)})
    result=summarize('tiny',p,repetitions=5)
    assert result['v2']['top10_cases']==2
    assert result['v2']['precision_top10']==.5
    assert result['v2']['precision_top10_lift']==5
    assert result['unstable'] and not result['bootstrap']['available']
