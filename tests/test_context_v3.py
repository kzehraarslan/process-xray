import pandas as pd
import pytest
from src.features.build_context_v3 import build_context_v3, CONTEXT_FEATURES


def fixtures():
    base = pd.DataFrame({"case_id":["a"], "prediction_time":pd.to_datetime(["2018-07-02"],utc=True), "label_future_event":[1], "featA_spend_area":[""]})
    events = pd.DataFrame({"case_id":["a"]*3, "event_order":[1,2,3],
                           "event_time":pd.to_datetime(["2018-07-01","2018-07-02","2018-08-01"],utc=True),
                           "resource":["worker","NONE","future-worker"], "cum_net_worth_eur":[10.,15.,99999.],
                           "vendor":["retrospective"]*3})
    return base,events


def test_future_events_and_trace_values_cannot_change_context():
    base, events = fixtures()
    original = base.copy(deep=True)
    result = build_context_v3(base,events)
    events.loc[2,["resource","cum_net_worth_eur"]] = ["changed",-100.]
    events["vendor"] = "changed trace snapshot"
    pd.testing.assert_frame_equal(result, build_context_v3(base,events))
    pd.testing.assert_frame_equal(base,original)
    pd.testing.assert_frame_equal(result[base.columns],base)
    assert set(result)-set(base) == set(CONTEXT_FEATURES)
    assert result.ctxV3_amount_2.iloc[0] == 15
    assert result.ctxV3_resource_2.iloc[0] == "NONE"


def test_native_string_dtype_and_unseen_actors_are_categorical():
    cb = pytest.importorskip("catboost")
    from src.models.train_context_v3 import categorical_columns, CONFIG
    frame = pd.DataFrame({"ctxV3_resource_1":pd.Series(["worker", "NONE"]*3, dtype="str"),
                          "ctxV3_amount_1":[10.,15.]*3})
    model = cb.CatBoostClassifier(**{**CONFIG, "iterations":3, "depth":2})
    model.fit(frame, [0,1]*3, cat_features=categorical_columns(frame.columns))
    assert model.get_cat_feature_indices() == [0]
    unseen = frame.iloc[[0]].copy()
    unseen["ctxV3_resource_1"] = "previously-unseen-actor"
    assert model.predict_proba(unseen).shape == (1,2)


@pytest.mark.parametrize("problem",["missing","duplicate","late","null_amount","null_resource"])
def test_unverifiable_inputs_stop_without_backfill_or_case_exclusion(problem):
    base,events = fixtures()
    if problem == "missing": events=events[events.event_order.ne(1)]
    elif problem == "duplicate": events=pd.concat([events,events.iloc[[0]]])
    elif problem == "late": events.loc[0,"event_time"]=pd.Timestamp("2018-07-03",tz="UTC")
    elif problem == "null_amount": events.loc[0,"cum_net_worth_eur"]=float("nan")
    else: events.loc[0,"resource"]=None
    with pytest.raises(ValueError): build_context_v3(base,events)
