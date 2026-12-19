"""Fixed-schema K=2/3/5 prefixes inside the frozen, non-test research pool.

Same four target activities and 60-day horizon, anchored at event K. No change
to existing builders/assets. Later-prefix eligibility and labels are NEW study
rows; original train/validation membership never migrates between partitions.
"""
import numpy as np
import pandas as pd

from src.features.build_prefixes_v2 import TARGET_EVENTS, HORIZON_DAYS, CUTOFF_DATE
from src.models.train_baseline_v2 import VALIDATION_START, TEST_START

CONTEXT_COLUMNS = ["ctxVP_resource_first", "ctxVP_amount_first", "ctxVP_resource_current", "ctxVP_amount_current"]
CONTEXT_RENAME = dict(zip(["ctxV3_resource_1", "ctxV3_amount_1", "ctxV3_resource_2", "ctxV3_amount_2"], CONTEXT_COLUMNS))


def count_vocabulary(training_prefix, original_features):
    """Resolve the already frozen count columns, not select new activities."""
    values = training_prefix.loc[training_prefix.event_order.le(2), "activity"].astype(object).unique()
    result = {}
    for feature in original_features:
        if not feature.startswith("featB_cnt_"):
            continue
        matches = [value for value in values if "featB_cnt_"+value.lower().replace(" ", "_") == feature]
        if len(matches) != 1:
            raise ValueError("Cannot resolve frozen activity count column: "+feature)
        result[feature] = str(matches[0])
    return result


def build_variable_prefix(cases, prefix_events, target_events, k, partition, features, vocabulary):
    if k not in (2, 3, 5) or partition not in ("train", "validation"):
        raise ValueError("Expected K=2/3/5 and original train/validation partition")
    if cases.case_id.duplicated().any():
        raise ValueError("Duplicate frozen cases")
    prefix = prefix_events.loc[prefix_events.case_id.isin(cases.case_id) & prefix_events.event_order.le(k)].copy()
    if prefix.duplicated(["case_id", "event_order"]).any():
        raise ValueError("Duplicate prefix event order")
    if prefix.time_suspect.any() or target_events.time_suspect.any():
        raise ValueError("Original suspect-time protection differs")
    prefix = prefix.sort_values(["case_id", "event_order"], kind="mergesort")
    first = prefix.loc[prefix.event_order.eq(1)].set_index("case_id")
    last = prefix.loc[prefix.event_order.eq(k)].set_index("case_id")
    original = cases.set_index("case_id", drop=False)
    remaining = set(cases.case_id)
    exclusions = {}
    def remove(name, bad):
        nonlocal remaining
        affected = remaining & set(bad)
        exclusions[name] = len(affected)
        remaining -= affected
    remove("prefix_not_reached", remaining-set(last.index))
    candidate = prefix.loc[prefix.case_id.isin(remaining)]
    if not candidate.groupby("case_id").event_order.agg(list).map(lambda v: v == list(range(1, k+1))).all():
        raise ValueError("Missing event inside reached prefix")
    remove("target_already_observed", prefix.loc[prefix.activity.isin(TARGET_EVENTS), "case_id"])
    latest = prefix.groupby("case_id").event_time.max()
    available = latest.reindex(last.index).le(last.event_time)
    remove("prefix_timestamp_after_prediction", last.index[~available])
    maturity = last.event_time+pd.Timedelta(days=HORIZON_DAYS)
    remove("window_censored_at_observation_cutoff", last.index[maturity.gt(CUTOFF_DATE)])
    boundary = VALIDATION_START if partition == "train" else TEST_START
    calendar = maturity.lt(boundary)
    if partition == "validation":
        calendar &= last.event_time.ge(VALIDATION_START)
    remove("original_partition_maturity_or_calendar_failed", last.index[~calendar])
    # Never move delayed training cases into validation or validation into test.
    # Outcome checks below operate only on retained research-partition cases.
    future = target_events.loc[target_events.case_id.isin(remaining) & target_events.event_order.gt(k)
        & target_events.activity.isin(TARGET_EVENTS)].copy()
    future["prediction_time"] = future.case_id.map(last.event_time)
    remove("future_target_timestamp_ambiguous", future.loc[future.event_time.le(future.prediction_time), "case_id"])
    ordered = [cid for cid in cases.case_id if cid in remaining]
    if not ordered:
        raise ValueError("No eligible cases for requested prefix")
    first, last = first.reindex(ordered), last.reindex(ordered)
    p = prefix.loc[prefix.case_id.isin(remaining)].copy()
    p["step_seconds"] = p.groupby("case_id").event_time.diff().dt.total_seconds()
    unique = p.groupby("case_id").activity.nunique().reindex(ordered)
    steps = p.groupby("case_id").step_seconds.agg(["mean", "max"]).reindex(ordered).fillna(0.)
    frequencies = p.groupby(["case_id", "activity"], observed=True).size().unstack(fill_value=0).reindex(ordered, fill_value=0)
    frame = pd.DataFrame(index=pd.Index(ordered, name="case_id"))
    frame["group_id"] = original.loc[ordered, "group_id"]
    frame["partition"] = partition
    frame["prefix_length"] = k
    frame["prediction_time"] = last.event_time
    frame["label_available_time"] = last.event_time+pd.Timedelta(days=HORIZON_DAYS)
    frame["prediction_time_k2"] = original.loc[ordered, "prediction_time"]
    frame["additional_delay_seconds"] = (frame.prediction_time-frame.prediction_time_k2).dt.total_seconds()
    if frame.additional_delay_seconds.lt(0).any():
        raise ValueError("Later prefix would imply negative waiting time")
    frame["featA_flow_type"] = original.loc[ordered, "featA_flow_type"].astype(object)
    frame["featA_spend_area"] = original.loc[ordered, "featA_spend_area"].astype(object)
    frame["featA_first_activity"] = first.activity.astype(object)
    frame["featA_last_activity"] = last.activity.astype(object)
    frame["featA_elapsed_seconds"] = (last.event_time-first.event_time).dt.total_seconds()
    frame["featA_pred_hour"] = last.event_time.dt.hour
    frame["featA_pred_dayofweek"] = last.event_time.dt.day_of_week
    frame["featB_unique_activity_count"] = unique
    frame["featB_repeat_count"] = k-unique
    frame["featB_has_repeat"] = (k-unique).gt(0).astype(int)
    frame["featB_mean_step_seconds"] = steps["mean"]
    frame["featB_max_step_seconds"] = steps["max"]
    previous = p.loc[p.event_order.eq(k-1)].set_index("case_id").reindex(ordered)
    frame["featB_last2_transition"] = previous.activity.astype(str)+" -> "+last.activity.astype(str)
    for feature, activity in vocabulary.items():
        frame[feature] = frequencies[activity] if activity in frequencies else 0
    for order, raw in [("first", first), ("current", last)]:
        if not raw.resource.astype(object).map(lambda v: isinstance(v, str)).all():
            raise ValueError("Invalid raw event resource; no backfill")
        frame[f"ctxVP_resource_{order}"] = raw.resource.astype(object)
        frame[f"ctxVP_amount_{order}"] = raw.cum_net_worth_eur.to_numpy(dtype=float)
    future = future.loc[future.case_id.isin(remaining)].copy()
    future["window_end"] = future.case_id.map(frame.label_available_time)
    positives = set(future.loc[future.event_time.gt(future.prediction_time) & future.event_time.le(future.window_end), "case_id"])
    frame["label_future_event"] = frame.index.isin(positives).astype(int)
    frame = frame.reset_index().sort_values(["prediction_time", "case_id"], kind="mergesort").reset_index(drop=True)
    model_columns = list(features)+CONTEXT_COLUMNS
    if set(model_columns)-set(frame) or len(model_columns) != 27:
        raise ValueError("Fixed 27-feature variable-prefix representation differs")
    categorical = {"featA_flow_type", "featA_spend_area", "featA_first_activity", "featA_last_activity", "featB_last2_transition",
                   "ctxVP_resource_first", "ctxVP_resource_current"}
    numeric = [c for c in model_columns if c not in categorical]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite prefix numerical features")
    return frame, {"original_research_cases": len(cases), "eligible_cases": len(frame),
                   "positive_cases": int(frame.label_future_event.sum()), "positive_prevalence": float(frame.label_future_event.mean()),
                   "exclusions_sequential_nonoverlapping": exclusions}
