"""Experimental prefix-only context; never rebuild V2 labels or eligibility.

Only raw event attributes with event-level provenance are admitted. Trace
attributes copied onto events by prepare_events.py are not as-of snapshots.
"""
import numpy as np
import pandas as pd

EVENT_CONTEXT = {"resource": "resource", "amount": "cum_net_worth_eur"}
CONTEXT_FEATURES = [f"ctxV3_{name}_{order}" for order in (1, 2) for name in EVENT_CONTEXT]


def build_context_v3(base, events):
    """Join the exact first/second recorded actor and amount, retaining all cases.

    No filling, case aggregates, future events, or retrospective trace fields.
    Missing/unverifiable inputs stop the experiment rather than exclude cases.
    """
    if base.case_id.duplicated().any():
        raise ValueError("Duplicate base case IDs.")
    prefix = events.loc[events.event_order.isin([1, 2]) & events.case_id.isin(base.case_id)].copy()
    if prefix.duplicated(["case_id", "event_order"]).any():
        raise ValueError("Duplicate prefix events.")
    out = base.copy()
    for order in (1, 2):
        rows = prefix.loc[prefix.event_order.eq(order)].set_index("case_id").reindex(base.case_id)
        if rows.event_time.isna().any():
            raise ValueError("Missing prefix event timestamp.")
        timestamps = rows.event_time.reset_index(drop=True)
        prediction = base.prediction_time.reset_index(drop=True)
        if not timestamps.le(prediction).all() or (order == 2 and not timestamps.eq(prediction).all()):
            raise ValueError("Prefix event is not available at prediction time.")
        for name, source in EVENT_CONTEXT.items():
            values = rows[source].reset_index(drop=True)
            if name == "resource":
                if not values.astype(object).map(lambda v: isinstance(v, str)).all():
                    raise ValueError("Missing or invalid raw resource; no backfill allowed.")
                values = values.astype(object)
            elif not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError("Missing or invalid raw amount; no backfill allowed.")
            out[f"ctxV3_{name}_{order}"] = values.to_numpy()
    return out
