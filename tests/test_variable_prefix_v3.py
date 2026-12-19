"""Small, dataset-independent checks for delayed-prefix labeling and features."""
import pandas as pd
import pytest

from src.features.variable_prefix_v3 import build_variable_prefix, count_vocabulary
from src.models.predict_v2 import ALL_FEATURES

FEATURES = sorted(ALL_FEATURES)
VOCAB = {c: c.removeprefix('featB_cnt_').replace('_', ' ').title()
         for c in FEATURES if c.startswith('featB_cnt_')}


def fixture():
    t = pd.Timestamp('2018-01-03', tz='UTC')
    cases = pd.DataFrame([dict(case_id=c, group_id=c, prediction_time=t,
                              featA_flow_type='invoice', featA_spend_area='')
                          for c in ['a', 'b']])
    events = pd.DataFrame([dict(case_id=c, event_order=i, activity='Normal',
        event_time=t+pd.Timedelta(days=i-2), resource='' if i == 2 else f'actor-{i}',
        cum_net_worth_eur=float(i), time_suspect=False)
        for c in ['a', 'b'] for i in range(1, 6)])
    targets = pd.DataFrame([dict(case_id=c, event_order=6, activity='Change Price',
        event_time=t+pd.Timedelta(days=d), time_suspect=False)
        for c, d in [('a', 61), ('b', 64)]])
    return cases, events, targets


def build(k, cases=None, events=None, targets=None):
    c, e, t = fixture()
    return build_variable_prefix(c if cases is None else cases,
        e if events is None else events, t if targets is None else targets,
        k, 'train', FEATURES, VOCAB)


def test_horizon_moves_with_prediction_and_includes_day_60_only():
    k2, _ = build(2); k3, _ = build(3); k5, _ = build(5)
    assert k2.label_future_event.tolist() == [0, 0]
    assert k3.label_future_event.tolist() == [1, 0]
    assert k5.label_future_event.tolist() == [1, 0]
    assert k3.additional_delay_seconds.tolist() == [86400, 86400]
    assert (k5.label_available_time-k5.prediction_time).dt.days.tolist() == [60, 60]


def test_context_and_activity_statistics_use_only_observed_prefix():
    c, e, t = fixture()
    e.loc[e.event_order.eq(4), 'activity'] = 'Future distinctive activity'
    k2, _ = build(2, events=e); k3, _ = build(3, events=e)
    assert k2.ctxVP_resource_current.tolist() == ['', '']
    assert k3.ctxVP_resource_current.tolist() == ['actor-3', 'actor-3']
    assert k3.ctxVP_amount_current.tolist() == [3., 3.]
    assert k3.featB_repeat_count.tolist() == [2, 2]
    assert k3.featB_unique_activity_count.tolist() == [1, 1]
    assert k3.featB_last2_transition.tolist() == ['Normal -> Normal'] * 2
    assert k3.featA_spend_area.tolist() == ['', '']


def test_observed_and_ambiguous_targets_exclude_cases_without_relabeling():
    c, e, t = fixture()
    e.loc[e.case_id.eq('a') & e.event_order.eq(3), 'activity'] = 'Change Price'
    t.loc[t.case_id.eq('b'), 'event_time'] = c.prediction_time.iloc[0]+pd.Timedelta(days=1)
    with pytest.raises(ValueError, match='No eligible'):
        build(3, events=e, targets=t)
    k2, _ = build(2, events=e, targets=t)
    assert len(k2) == 2


def test_original_partition_boundary_excludes_without_migrating():
    c, e, t = fixture()
    # Original K2 remains mature before June 1; delayed K5 does not.
    shift = pd.Timedelta(days=88)
    c.loc[c.case_id.eq('a'), 'prediction_time'] += shift
    e.loc[e.case_id.eq('a'), 'event_time'] += shift
    t.loc[t.case_id.eq('a'), 'event_time'] += shift
    k2, _ = build(2, cases=c, events=e, targets=t)
    k5, stats = build(5, cases=c, events=e, targets=t)
    assert set(k2.case_id) == {'a', 'b'}
    assert k5.case_id.tolist() == ['b']
    assert stats['exclusions_sequential_nonoverlapping']['original_partition_maturity_or_calendar_failed'] == 1


def test_future_prefix_timestamp_and_missing_prefix_are_excluded():
    c, e, t = fixture()
    e.loc[e.case_id.eq('a') & e.event_order.eq(1), 'event_time'] += pd.Timedelta(days=20)
    e = e.loc[~(e.case_id.eq('b') & e.event_order.eq(5))]
    with pytest.raises(ValueError, match='No eligible'):
        build(5, events=e)


def test_duplicate_orders_and_suspect_times_fail_closed():
    c, e, t = fixture()
    with pytest.raises(ValueError, match='Duplicate'):
        build(3, events=pd.concat([e, e.iloc[:1]], ignore_index=True))
    t.loc[0, 'time_suspect'] = True
    with pytest.raises(ValueError, match='suspect'):
        build(3, targets=t)


def test_frozen_count_vocabulary_does_not_learn_later_activities():
    records = pd.DataFrame([{'event_order': 1, 'activity': a} for a in VOCAB.values()])
    assert count_vocabulary(records, FEATURES) == VOCAB
    removed = records.iloc[1:].copy()
    removed = pd.concat([removed, records.iloc[:1].assign(event_order=3)], ignore_index=True)
    with pytest.raises(ValueError, match='Cannot resolve'):
        count_vocabulary(removed, FEATURES)
