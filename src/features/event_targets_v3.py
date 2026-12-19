"""Independent event-presence labels on unchanged, already eligible V3 cases.

Outcome-only module. Never call it to construct model features. Preserves union
eligibility, strict timestamp ambiguity exclusions and complete 60-day windows.
"""
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.features.build_prefixes_v2 import TARGET_EVENTS, HORIZON_DAYS, CUTOFF_DATE

LABELS = {
    "Change Price": "event_label_change_price",
    "Change Quantity": "event_label_change_quantity",
    "Cancel Goods Receipt": "event_label_cancel_goods_receipt",
    "Cancel Invoice Receipt": "event_label_cancel_invoice_receipt",
}


class LabelMismatchError(ValueError):
    def __init__(self, rows):
        super().__init__(f"Independent label OR mismatches frozen combined label in {len(rows)} cases")
        self.rows = rows


def read_outcome_events(source, case_ids):
    """Predicate-scope to frozen train/validation IDs before rows enter analysis.

    Read prefix and target records plus any suspect-time record anywhere in the
    selected traces, so case-level time-suspect protection is not weakened.
    No resource, amounts or retrospective trace attributes are projected here.
    """
    dataset = ds.dataset(source, format="parquet")
    predicate = ds.field("case_id").isin(list(case_ids)) & (
        (ds.field("event_order") <= 2) | ds.field("activity").isin(TARGET_EVENTS)
        | ds.field("time_suspect"))
    return dataset.to_table(columns=["case_id", "event_order", "activity", "event_time", "time_suspect"],
                            filter=predicate).to_pandas()


def independent_labels(cases, events):
    if list(LABELS) != TARGET_EVENTS:
        raise ValueError("Established target activity set changed")
    required = {"case_id", "prediction_time", "label_available_time", "label_future_event"}
    if required-set(cases) or cases.case_id.duplicated().any() or cases[list(required)].isna().any().any():
        raise ValueError("Missing/duplicated frozen case metadata")
    if not cases.label_future_event.isin([0, 1]).all():
        raise ValueError("Invalid original combined label")
    if not cases.label_available_time.sub(cases.prediction_time).eq(pd.Timedelta(days=HORIZON_DAYS)).all():
        raise ValueError("Original 60-day maturity protection failed")
    if not cases.label_available_time.le(CUTOFF_DATE).all():
        raise ValueError("Censored window beyond original observation cutoff")
    if set(events.case_id)-set(cases.case_id):
        raise ValueError("Event reader included cases outside the frozen cohort")
    if events.time_suspect.any() or events.event_time.isna().any():
        raise ValueError("Original suspect/invalid timestamp protection failed")
    if events.duplicated(["case_id", "event_order"]).any():
        raise ValueError("Duplicate event-order record")
    prefix = events.loc[events.event_order.isin([1, 2])]
    if len(prefix) != 2*len(cases) or set(prefix.case_id) != set(cases.case_id):
        raise ValueError("Missing first/second event")
    if not prefix.groupby("case_id").event_order.agg(list).map(lambda v: sorted(v) == [1, 2]).all():
        raise ValueError("Invalid prefix event membership")
    if prefix.activity.isin(TARGET_EVENTS).any():
        raise ValueError("Target activity already in observed prefix; eligibility must not be changed")
    for order in (1, 2):
        rows = prefix.loc[prefix.event_order.eq(order)].set_index("case_id").reindex(cases.case_id)
        times = rows.event_time.reset_index(drop=True)
        prediction = cases.prediction_time.reset_index(drop=True)
        if not times.le(prediction).all() or (order == 2 and not times.eq(prediction).all()):
            raise ValueError("Prefix prediction timestamp mismatch")
    future = events.loc[events.event_order.gt(2) & events.activity.isin(TARGET_EVENTS)].merge(
        cases[["case_id", "prediction_time", "label_available_time"]], on="case_id", validate="many_to_one")
    # Original V2 excludes a case if ANY later-order target has timestamp <= t2,
    # even outside the eventual positive window; never silently relabel it here.
    if future.event_time.le(future.prediction_time).any():
        raise ValueError("Original target timestamp ambiguity protection failed")
    qualifying = future.loc[future.event_time.le(future.label_available_time)].copy()
    columns = ["case_id", "prediction_time", "label_available_time", "label_future_event"]
    labels = cases[columns].copy()
    for activity, column in LABELS.items():
        positive_ids = set(qualifying.loc[qualifying.activity.eq(activity), "case_id"])
        labels[column] = labels.case_id.isin(positive_ids).astype("int8")
    union = labels[list(LABELS.values())].any(axis=1).astype(int)
    mismatches = union.ne(labels.label_future_event)
    if mismatches.any():
        rows = labels.loc[mismatches].copy()
        rows["independent_label_or"] = union.loc[mismatches]
        raise LabelMismatchError(rows)
    return labels, qualifying


def target_distribution(frame):
    return {activity: {"positive_cases": int(frame[column].sum()),
                       "prevalence": float(frame[column].mean()) if len(frame) else None}
            for activity, column in LABELS.items()}


def audit_partition(cases, labels, qualifying):
    frame = cases[["case_id", "prediction_time", "featA_flow_type", "featB_last2_transition"]].merge(
        labels[["case_id", "label_future_event", *LABELS.values()]], on="case_id", validate="one_to_one")
    grouped = {}
    for key, values in [("prediction_month", frame.prediction_time.dt.strftime("%Y-%m")),
                        ("flow_type", frame.featA_flow_type.astype(object)),
                        ("activity_transition", frame.featB_last2_transition.astype(object))]:
        rows = []
        for value, sub in frame.groupby(values, sort=True, observed=True):
            rows.append({"value": str(value), "cases": len(sub), "targets": target_distribution(sub)})
        grouped[key] = rows
    targets = labels[list(LABELS.values())].to_numpy(dtype=int)
    patterns = labels[list(LABELS.values())].apply(
        lambda row: " | ".join(activity for activity, column in LABELS.items() if row[column]) or "none", axis=1)
    pairwise = {a: {b: int((labels[LABELS[a]].eq(1) & labels[LABELS[b]].eq(1)).sum()) for b in LABELS} for a in LABELS}
    event_month = []
    q = qualifying.loc[qualifying.case_id.isin(cases.case_id)].copy()
    q["month"] = q.event_time.dt.strftime("%Y-%m")
    for (month, activity), sub in q.groupby(["month", "activity"], observed=True, sort=True):
        event_month.append({"month": month, "activity": str(activity), "event_records": len(sub),
                            "distinct_cases_in_month": int(sub.case_id.nunique())})
    return {"cases": len(labels), "union_positive_cases": int(labels.label_future_event.sum()),
            "targets": target_distribution(labels), "or_mismatches": 0,
            "positive_target_count_distribution": {str(i): int((targets.sum(axis=1) == i).sum()) for i in range(5)},
            "multiple_distinct_target_cases": int((targets.sum(axis=1) >= 2).sum()),
            "pairwise_positive_case_intersections": pairwise,
            "exact_target_combinations": {str(k): int(v) for k,v in patterns.value_counts().items()},
            "distributions": grouped, "qualifying_event_month_distribution": event_month,
            "event_month_note": "Event records retain repeats; a case may appear in multiple event months. These are not mutually exclusive positive-case label counts."}
