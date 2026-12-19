"""Experimental within-case event-1/event-2 relations; retain V3 verbatim.

No cross-case fitting, target use, historical label statistics, actor-role parsing,
trace attributes or events after event 2. Missing means null/blank/literal NONE;
missing actors never count as a known same-actor observation.
"""
import numpy as np
import pandas as pd

from src.features.build_context_v3 import build_context_v3, CONTEXT_FEATURES
from src.models.predict_v2 import ALL_FEATURES

GROUPS = {
    "resource": ["ctxV4_resource_relation"],
    "transition": ["ctxV4_transition_resource_relation"],
    "amount": ["ctxV4_amount_delta", "ctxV4_amount_relative_delta"],
}
CATEGORICAL_V4 = {"ctxV4_resource_relation", "ctxV4_transition_resource_relation"}


def missing_resource(values):
    return values.isna() | values.astype(object).map(
        lambda value: isinstance(value, str) and (not value.strip() or value == "NONE"))


def build_relations_v4(v3, events, groups=("resource", "transition", "amount")):
    """Append only requested feature groups to an already verified V3 frame."""
    if len(set(groups)) != len(groups) or set(groups)-set(GROUPS):
        raise ValueError("Unknown or duplicate V4 feature group")
    if "transition" in groups and "resource" not in groups:
        raise ValueError("Transition relation requires the resource relation group")
    required = ALL_FEATURES | set(CONTEXT_FEATURES) | {"case_id", "prediction_time"}
    if required-set(v3):
        raise ValueError(f"Missing original V3 columns: {sorted(required-set(v3))}")
    if any(col in v3 for columns in GROUPS.values() for col in columns):
        raise ValueError("Refusing to overwrite existing V4 columns")
    # This re-join validates source availability and equality of the four V3 raw
    # context scalars. It neither learns transformations nor changes V3 values.
    verified = build_context_v3(v3, events)
    pd.testing.assert_frame_equal(v3, verified, check_exact=True)
    prefix = events.loc[events.case_id.isin(v3.case_id) & events.event_order.isin([1, 2])]
    first = prefix.loc[prefix.event_order.eq(1)].set_index("case_id").reindex(v3.case_id)
    second = prefix.loc[prefix.event_order.eq(2)].set_index("case_id").reindex(v3.case_id)
    if first.activity.astype(object).tolist() != v3.featA_first_activity.astype(object).tolist():
        raise ValueError("First activity does not match the frozen prefix")
    if second.activity.astype(object).tolist() != v3.featA_last_activity.astype(object).tolist():
        raise ValueError("Second activity does not match the frozen prefix")
    transition = first.activity.astype(str).to_numpy()+" -> "+second.activity.astype(str).to_numpy()
    if transition.tolist() != v3.featB_last2_transition.astype(str).tolist():
        raise ValueError("Activity transition does not match the frozen prefix")
    r1, r2 = v3.ctxV3_resource_1, v3.ctxV3_resource_2
    missing1, missing2 = missing_resource(r1), missing_resource(r2)
    observed = ~missing1 & ~missing2
    relation = np.where(~observed, "unobserved",
                        np.where(r1.astype(object).eq(r2.astype(object)), "same_known", "different_known"))
    output = v3.copy(deep=True)
    if "resource" in groups:
        output[GROUPS["resource"][0]] = pd.Series(relation, index=v3.index, dtype=object)
    if "transition" in groups:
        output[GROUPS["transition"][0]] = pd.Series(transition+" || "+relation, index=v3.index, dtype=object)
    if "amount" in groups:
        a = v3.ctxV3_amount_1.to_numpy(dtype=float)
        b = v3.ctxV3_amount_2.to_numpy(dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            delta, denominator = b-a, np.abs(a)+np.abs(b)
        if not np.isfinite(delta).all() or not np.isfinite(denominator).all():
            raise ValueError("Nonfinite derived amount; no clipping or backfilling")
        relative = np.divide(delta, denominator, out=np.zeros_like(delta), where=denominator > 0)
        output[GROUPS["amount"][0]] = delta
        output[GROUPS["amount"][1]] = relative
    pd.testing.assert_frame_equal(output[list(v3)], v3, check_exact=True)
    return output
