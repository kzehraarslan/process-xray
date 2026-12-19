"""Prefix-only relationships and training-only selection; tiny synthetic data."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.features.build_context_v3 import build_context_v3
from src.features.build_relations_v4 import build_relations_v4, GROUPS
from src.models.predict_v2 import CATEGORICAL_FEATURES, FLOAT_FEATURES, INTEGER_FEATURES
from src.models.train_relations_v4 import select_representation


def fixture():
    values = {c: "known" for c in CATEGORICAL_FEATURES}
    values.update({c: 1. for c in FLOAT_FEATURES})
    values.update({c: 0 for c in INTEGER_FEATURES})
    values.update(featA_first_activity="Start", featA_last_activity="Next", featB_last2_transition="Start -> Next", featA_spend_area="")
    pred = pd.Timestamp("2018-01-02", tz="UTC")
    base = pd.DataFrame([{**values, "case_id": f"case-{i}", "group_id": f"case-{i}",
                         "prediction_time": pred, "label_future_event": i % 2,
                         "label_available_time": pred+pd.Timedelta(days=60)} for i in range(4)])
    events = []
    for i, (a, b, first, second) in enumerate([(0.,0.,"actor-a","actor-a"), (10.,20.,"actor-a","actor-b"),
                                             (-10.,10.,"NONE","NONE"), (5.,0.,"","actor-b")]):
        for order, amount, resource in [(1,a,first),(2,b,second)]:
            events.append({"case_id": f"case-{i}", "event_order": order,
                           "event_time": pred-pd.Timedelta(days=2-order),
                           "activity": "Start" if order == 1 else "Next",
                           "resource": resource, "cum_net_worth_eur": amount})
    events = pd.DataFrame(events)
    return base, events, build_context_v3(base, events)


def test_v4_relation_is_missing_aware_and_original_values_are_exact():
    base, events, v3 = fixture()
    original = v3.copy(deep=True)
    result = build_relations_v4(v3, events)
    assert result.ctxV4_resource_relation.tolist() == ["same_known", "different_known", "unobserved", "unobserved"]
    assert result.ctxV4_transition_resource_relation.tolist() == ["Start -> Next || "+x for x in result.ctxV4_resource_relation]
    assert result.featA_spend_area.eq("").all()
    pd.testing.assert_frame_equal(result[list(v3)], original, check_exact=True)
    pd.testing.assert_frame_equal(v3, original, check_exact=True)
    assert len(result.columns)-len(v3.columns) == 4


def test_amount_delta_handles_zero_negative_and_relative_units_without_epsilon():
    _, events, v3 = fixture()
    result = build_relations_v4(v3, events, ["amount"])
    np.testing.assert_array_equal(result.ctxV4_amount_delta, [0.,10.,20.,-5.])
    np.testing.assert_allclose(result.ctxV4_amount_relative_delta, [0.,1/3,1.,-1.])
    assert np.isfinite(result[GROUPS["amount"]].to_numpy()).all()
    # Positive linear scaling changes raw delta, but preserves the dimensionless index.
    scaled = events.copy(); scaled.cum_net_worth_eur *= 7
    base = v3.drop(columns=[c for c in v3 if c.startswith("ctxV3_")])
    scaled_v3 = build_context_v3(base, scaled)
    second = build_relations_v4(scaled_v3, scaled, ["amount"])
    np.testing.assert_allclose(second.ctxV4_amount_relative_delta, result.ctxV4_amount_relative_delta)
    np.testing.assert_allclose(second.ctxV4_amount_delta, 7*result.ctxV4_amount_delta)


def test_future_events_trace_attributes_and_target_labels_cannot_change_additions():
    _, events, v3 = fixture()
    original = build_relations_v4(v3, events)
    poisoned = pd.concat([events, pd.DataFrame([{"case_id": "case-0", "event_order": 3,
        "event_time": pd.Timestamp("2019-01-01", tz="UTC"), "activity": "Change Price", "resource": "FUTURE",
        "cum_net_worth_eur": 1e20}])], ignore_index=True)
    poisoned["vendor"] = "RETROSPECTIVE"
    changed_labels = v3.copy(); changed_labels.label_future_event = 1-changed_labels.label_future_event
    result = build_relations_v4(changed_labels, poisoned)
    cols=[c for columns in GROUPS.values() for c in columns]
    pd.testing.assert_frame_equal(result[cols], original[cols], check_exact=True)


def test_provenance_duplicate_and_group_guards_fail_closed():
    _, events, v3 = fixture()
    later = events.copy()
    later.loc[later.event_order.eq(2), "event_time"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="prediction time"):
        build_relations_v4(v3, later)
    with pytest.raises(ValueError, match="Duplicate"):
        build_relations_v4(v3, pd.concat([events,events.iloc[:1]], ignore_index=True))
    tampered = v3.copy(); tampered.loc[0,"ctxV3_resource_1"]="tampered"
    with pytest.raises(AssertionError):
        build_relations_v4(tampered, events)
    with pytest.raises(ValueError, match="requires"):
        build_relations_v4(v3, events, ["transition"])
    with pytest.raises(ValueError, match="Missing"):
        build_relations_v4(v3.drop(columns=["ctxV3_amount_1"]), events)
    with pytest.raises(ValueError, match="overwrite"):
        build_relations_v4(build_relations_v4(v3,events),events)


def candidate(name, aps, p10, unseen):
    return {"name": name, "folds": [{"overall":{"average_precision":ap}} for ap in aps],
            "mean_ap": float(np.mean(aps)), "sd_ap": float(np.std(aps)), "mean_p10": p10,
            "feature_count": 28, "supported_unseen_folds": 1, "supported_unseen_ap": unseen}


def test_joint_selection_and_explicit_exploratory_fallback_are_training_only():
    baseline=candidate("V3",[.1,.1,.3],.15,.1)
    robust=candidate("robust",[.12,.12,.31],.16,.11)
    tempting=candidate("high_ap",[.3,.3,.4],.14,.05)
    assert select_representation(baseline,[robust,tempting]) is robust
    assert robust["joint_guard_passed"] and not tempting["joint_guard_passed"]
    # No silent guard relaxation: the mandated one V4 outer comparison is marked exploratory.
    winner=select_representation(baseline,[tempting])
    assert winner is tempting and winner["joint_guard_passed"] is False
