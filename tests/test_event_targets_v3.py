"""Independent target labels, exact OR and original temporal protections."""
import numpy as np
import pandas as pd
import pytest

from src.features.event_targets_v3 import LABELS, LabelMismatchError, independent_labels, read_outcome_events
from src.models.train_event_targets_v3 import support


def fixture():
    prediction=pd.Timestamp('2018-01-02',tz='UTC')
    cases=pd.DataFrame([{'case_id':f'case-{i}','prediction_time':prediction,
        'label_available_time':prediction+pd.Timedelta(days=60),'label_future_event':int(i<3)} for i in range(4)])
    rows=[]
    for i in range(4):
        for order in (1,2):
            rows.append({'case_id':f'case-{i}','event_order':order,'activity':'Create Purchase Order Item',
                'event_time':prediction-pd.Timedelta(days=2-order),'time_suspect':False})
    for case,order,name,day in [(0,3,'Change Price',1),(0,4,'Change Price',2),(0,5,'Change Quantity',60),
        (1,3,'Cancel Goods Receipt',59),(1,4,'Cancel Invoice Receipt',61),
        (2,3,'Cancel Invoice Receipt',60),(3,3,'Change Quantity',61)]:
        rows.append({'case_id':f'case-{case}','event_order':order,'activity':name,
            'event_time':prediction+pd.Timedelta(days=day),'time_suspect':False})
    return cases,pd.DataFrame(rows)


def test_independent_labels_overlap_and_reconcile_without_counting_repeats():
    cases,events=fixture();labels,qualifying=independent_labels(cases,events)
    np.testing.assert_array_equal(labels[list(LABELS.values())].to_numpy(),[[1,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,0,0]])
    np.testing.assert_array_equal(labels[list(LABELS.values())].any(axis=1),cases.label_future_event)
    assert len(qualifying)==5 and labels[list(LABELS.values())].sum().sum()==4
    assert labels.case_id.tolist()==cases.case_id.tolist()


def test_prefix_and_equal_timestamp_targets_are_rejected_not_relabelled():
    cases,events=fixture();prefix=events.copy();prefix.loc[0,'activity']='Change Price'
    with pytest.raises(ValueError,match='prefix'):independent_labels(cases,prefix)
    ambiguous=events.copy();ambiguous.loc[ambiguous.activity.eq('Change Price'),'event_time']=cases.prediction_time.iloc[0]
    with pytest.raises(ValueError,match='ambiguity'):independent_labels(cases,ambiguous)


def test_censoring_suspect_case_and_duplicate_order_guards():
    cases,events=fixture();censored=cases.copy()
    censored.loc[0,'prediction_time']=pd.Timestamp('2018-12-01',tz='UTC')
    censored.loc[0,'label_available_time']=censored.prediction_time.iloc[0]+pd.Timedelta(days=60)
    with pytest.raises(ValueError,match='Censored'):independent_labels(censored,events)
    suspect=events.copy();suspect.loc[0,'time_suspect']=True
    with pytest.raises(ValueError,match='suspect'):independent_labels(cases,suspect)
    with pytest.raises(ValueError,match='Duplicate'):independent_labels(cases,pd.concat([events,events.iloc[:1]],ignore_index=True))
    with pytest.raises(ValueError,match='Missing'):independent_labels(cases,events.iloc[1:])


def test_or_mismatch_reports_case_ids_and_both_labels():
    cases,events=fixture();cases.loc[0,'label_future_event']=0
    with pytest.raises(LabelMismatchError) as caught:independent_labels(cases,events)
    assert caught.value.rows.case_id.tolist()==['case-0']
    assert caught.value.rows.independent_label_or.tolist()==[1]


def test_reader_excludes_held_out_cases_and_keeps_any_suspect_record(tmp_path):
    cases,events=fixture()
    extra=pd.DataFrame([{'case_id':'held-out','event_order':3,'activity':'Change Price',
        'event_time':pd.Timestamp('2018-12-01',tz='UTC'),'time_suspect':True},
        {'case_id':'case-0','event_order':9,'activity':'Unrelated','event_time':pd.Timestamp('2018-03-01',tz='UTC'),'time_suspect':True}])
    file=tmp_path/'events.parquet';pd.concat([events,extra],ignore_index=True).to_parquet(file,index=False)
    selected=read_outcome_events(file,cases.case_id)
    assert set(selected.case_id)==set(cases.case_id)
    assert selected.activity.eq('Unrelated').any()
    with pytest.raises(ValueError,match='suspect'):independent_labels(cases,selected)


def test_training_support_gates_do_not_depend_on_validation():
    assert not support(np.array([1]*19+[0]*181))
    assert support(np.array([1]*20+[0]*180))
    assert not support(np.array([1]*99+[0]*1000),full=True)
    assert support(np.array([1]*100+[0]*900),full=True)
