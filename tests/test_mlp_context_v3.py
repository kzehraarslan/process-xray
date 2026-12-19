import numpy as np
import pandas as pd
import pytest

pytest.importorskip("catboost")
from src.models.train_mlp_context_v3 import verified_context, case_hashes, fit_mlp_context, run


def test_context_checks_ids_preserves_v2_and_ignores_future_and_trace():
    train=pd.DataFrame({"case_id":["a"],"prediction_time":pd.to_datetime(["2018-02-02"],utc=True),"label_future_event":[0]})
    val=pd.DataFrame({"case_id":["b"],"prediction_time":pd.to_datetime(["2018-07-02"],utc=True),"label_future_event":[1]})
    events=pd.DataFrame([{"case_id":key,"event_order":i,"event_time":t,"resource":"worker",
                          "cum_net_worth_eur":10.,"vendor":"retrospective"}
                         for key,date in [("a","2018-02-02"),("b","2018-07-02")]
                         for i,t in [(1,pd.Timestamp(date,tz="UTC")-pd.Timedelta(days=1)),
                                     (2,pd.Timestamp(date,tz="UTC")),
                                     (3,pd.Timestamp(date,tz="UTC")+pd.Timedelta(days=90))]])
    hashes=case_hashes(train,val)
    A,B=verified_context(train,val,events,hashes)
    events.loc[events.event_order.eq(3),"cum_net_worth_eur"]=999999.
    events["vendor"]="changed trace"
    A2,B2=verified_context(train,val,events,hashes)
    pd.testing.assert_frame_equal(A,A2)
    pd.testing.assert_frame_equal(B,B2)
    with pytest.raises(ValueError,match="Case IDs"):
        verified_context(val,train,events,hashes)


def test_training_only_scaling_empty_and_unseen_categories():
    X=pd.DataFrame({"featA_elapsed_seconds":np.arange(20,dtype=float),
                    "featA_spend_area":[""]*20,"ctxV3_resource_1":["actor"]*20,
                    "ctxV3_amount_1":np.arange(20,dtype=float)*10})
    labels=pd.Series([0]*16+[1]*4)
    V=pd.DataFrame({"featA_elapsed_seconds":[1000.,2000.],"featA_spend_area":["", "unseen"],
                    "ctxV3_resource_1":["unseen-actor"]*2,"ctxV3_amount_1":[1e6,2e6]})
    model,result=fit_mlp_context(X,labels,V,pd.Series([0,1]),max_iter=2)
    pre=model.named_steps['preprocessor']
    numeric=pre.named_transformers_['numeric']
    np.testing.assert_allclose(numeric.named_steps['scaler'].mean_,[9.5,95.])
    categorical=pre.named_transformers_['categorical'].named_steps['encoder']
    assert '' in categorical.categories_[0]
    assert 'unseen-actor' not in categorical.categories_[1]
    assert categorical.handle_unknown=='ignore'
    assert result['parameters']['hidden_layer_sizes']==(64,)
    assert result['parameters']['early_stopping'] is False
    assert result['parameters']['random_state']==42
    assert result['class_weights']['1'] > result['class_weights']['0']
    assert result['iterations']==2 and not result['converged']
    assert 'f1' in result['validation_metrics']


def test_existing_results_are_protected(tmp_path):
    output=tmp_path/'results.json'
    output.write_text('preserved')
    with pytest.raises(FileExistsError): run(output)
    assert output.read_text()=='preserved'
