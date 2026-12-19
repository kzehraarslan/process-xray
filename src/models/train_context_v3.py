"""Audit procurement context, then compare V2 with verified event-prefix V3.

Run python -B -m src.models.train_context_v3 using requirements-catboost.txt.
No held-out labels or future events are read. Only new audit/results JSON files
are written; no models, prepared V2 tables, or integration files are modified.
"""
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import catboost
import pandas as pd

from src.features.build_context_v3 import build_context_v3, CONTEXT_FEATURES
from src.models.train_catboost_v2 import load_train_validation, native_features, CONFIG
from src.models.improve_v2 import metrics, categorical_shift, numeric_shift
from src.models.predict_v2 import CATEGORICAL_FEATURES

ROOT = Path(__file__).resolve().parents[2]
TRACE_CANDIDATES = ["vendor", "company", "document_type", "item_type", "sub_spend_area",
                    "spend_classification", "source_system", "gr_based_inv_verif",
                    "goods_receipt_flag", "purchase_document_id", "item"]
SOURCES = {"vendor": "Vendor", "company": "Company", "document_type": "Document Type",
           "item_type": "Item Type", "sub_spend_area": "Sub spend area text",
           "spend_classification": "Spend classification text", "source_system": "Source",
           "gr_based_inv_verif": "GR-Based Inv. Verif.", "goods_receipt_flag": "Goods Receipt",
           "purchase_document_id": "Purchasing Document", "item": "Item",
           "user": "User", "resource": "org:resource", "cum_net_worth_eur": "Cumulative net worth (EUR)"}
PROVENANCE = "https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/"


def categorical_columns(columns):
    """Use the declared schema, including pandas StringDtype actor columns."""
    names = CATEGORICAL_FEATURES | {"ctxV3_resource_1", "ctxV3_resource_2"}
    return [column for column in columns if column in names]


def missing(values):
    return values.isna() | values.astype(object).map(lambda v: isinstance(v, str) and (not v.strip() or v == "NONE"))


def audit(events, train_ids, validation_ids):
    rows = []
    for column in TRACE_CANDIDATES + ["user", "resource", "cum_net_worth_eur"]:
        orders = [1] if column in TRACE_CANDIDATES else [1, 2]
        for order in orders:
            prefix = events.loc[events.event_order.eq(order)].set_index("case_id")
            a = prefix.loc[train_ids, column].astype(object)
            b = prefix.loc[validation_ids, column].astype(object)
            row = {"source_column": column, "original_xes_key": SOURCES[column], "event_order": order,
                   "source_scope": "trace" if column in TRACE_CANDIDATES else "event",
                   "missing_definition": "null, blank or literal NONE; no replacement performed",
                   "missing_train": float(missing(a).mean()), "missing_validation": float(missing(b).mean()),
                   "cardinality_train": int(a.mask(missing(a)).nunique()),
                   "cardinality_validation": int(b.mask(missing(b)).nunique()),
                   "raw_cardinality_train": int(a.nunique()), "raw_cardinality_validation": int(b.nunique())}
            if column == "cum_net_worth_eur":
                row["distribution_shift"] = numeric_shift(a.astype(float), b.astype(float))
            else:
                row["distribution_shift"] = {"total_variation": categorical_shift(a, b),
                                              "unseen_validation_rate": float((~b.isin(set(a))).mean())}
            if column in TRACE_CANDIDATES:
                row.update(known_by_event_two="not verified: retrospective trace snapshot has no effective timestamp",
                           selected=False,
                           leakage_risk="Trace values were copied onto every event at extraction. Prefix constancy cannot prove availability or rule out later revisions.")
                if column in ["purchase_document_id", "item"]:
                    row["leakage_risk"] += " Identifier may memorize purchasing-document/item patterns across cases."
                if column == "source_system":
                    row["leakage_risk"] += " Constant source adds no signal."
                if column == "goods_receipt_flag":
                    row["leakage_risk"] += " Schema explicitly marks this field as a leakage concern; do not confuse matching requirement with observed receipt outcome."
            else:
                row.update(known_by_event_two="yes: raw attribute of the observed first/second event",
                           selected=column != "user",
                           leakage_risk="No future aggregation; event timestamp must not exceed prediction time. Actor identity may encode workflow/scheduling shortcuts; anonymized amount is not a real monetary exposure estimate.")
                if column == "user":
                    row["leakage_risk"] += " Excluded as duplicate of resource, verified within prefixes."
            rows.append(row)
    return rows


def run():
    audit_path = ROOT/"reports/v3_business_context_audit.json"
    result_path = ROOT/"reports/v3_business_context_results.json"
    for path in [result_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    reference = json.loads((ROOT/"reports/ml_baseline_metrics_v2.json").read_text())
    features = reference["feature_columns"]
    train, validation = load_train_validation(ROOT/"data/processed/prefix_features_v2.parquet", features)
    if (len(train), len(validation)) != (reference["train_cases"], reference["validation_cases"]):
        raise ValueError("Unexpected temporal partitions.")
    ids = pd.concat([train.case_id, validation.case_id]).tolist()
    columns = ["case_id", "event_order", "event_time", *TRACE_CANDIDATES, "user", "resource", "cum_net_worth_eur"]
    events = pd.read_parquet(ROOT/"data/processed/events_clean.parquet", columns=columns,
                             filters=[("event_order", "<=", 2), ("case_id", "in", ids)])
    # Validate all accepted feature availability before any fit. Do not drop cases.
    v3_train, v3_val = build_context_v3(train, events), build_context_v3(validation, events)
    if not events.user.astype(object).eq(events.resource.astype(object)).all():
        raise ValueError("Actor duplication assumption failed; reassess feature selection.")
    audit_report = {"source_provenance": PROVENANCE,
                    "source_code": "src/data/prepare_events.py: read_xes distinguishes event records from trace attributes",
                    "case_counts": {"train":len(train), "validation":len(validation)},
                    "candidates": audit(events, train.case_id, validation.case_id),
                    "unavailable_candidates": ["material identifier/category beyond item_type", "organizational unit beyond company", "vendor Name and Doc. Category name are not in the cleaned-event schema"],
                    "accepted_features": CONTEXT_FEATURES,
                    "decision": "Use only two raw event amounts and two event actors; no retrospective trace business attributes admitted. No values invented or backfilled.",
                    "availability_limit": "Event log supports recorded event-time attributes, not independent confirmation of source-system ingestion latency or immutable historical trace snapshots."}
    if audit_path.exists():
        if json.loads(audit_path.read_text()) != audit_report:
            raise FileExistsError("Existing audit differs; refusing to overwrite.")
    else:
        with audit_path.open("x") as stream:
            json.dump(audit_report, stream, indent=2)
            stream.write("\n")
    results = {}
    for name in ["V2", "V3-event-context"]:
        A, B = native_features(train, features), native_features(validation, features)
        if name != "V2":
            for column in CONTEXT_FEATURES:
                A[column], B[column] = v3_train[column].to_numpy(), v3_val[column].to_numpy()
        model = catboost.CatBoostClassifier(**CONFIG)
        cats = categorical_columns(A.columns)
        start = perf_counter()
        model.fit(A, train.label_future_event, cat_features=cats)
        elapsed = perf_counter()-start
        scores = model.predict_proba(B)[:,1]
        result = {"feature_count":len(A.columns), "feature_columns":list(A),
                  "training_seconds":elapsed, "validation_metrics":metrics(validation.label_future_event, scores),
                  "cohorts":{}}
        for activity in ["Vendor creates invoice", "Record Goods Receipt"]:
            mask = validation.featB_last2_transition.eq("Create Purchase Order Item -> " + activity)
            result["cohorts"][activity] = {"cases":int(mask.sum()), **metrics(validation.loc[mask,"label_future_event"],scores[mask])}
        results[name] = result
        print(name, json.dumps(result), flush=True)
    report = {"python": platform.python_version(), "catboost": catboost.__version__,
              "train_cases":len(train), "validation_cases":len(validation), "configuration":CONFIG,
              "partition_hashes": {name: hashlib.sha256(json.dumps(d.case_id.tolist()).encode()).hexdigest() for name,d in [("train",train),("validation",validation)]},
              "context_features":CONTEXT_FEATURES, "held_out_test_labels_read":False,
              "safeguards": "All native categorical statistics and numeric borders fitted on training only; unseen categories handled by CatBoost hashing/training CTR priors. No eval_set, tuning, label/eligibility changes, or saved model. Empty strings and NONE retained as observed.",
              "claim_limit": "Single-seed validation exploration after repeated validation/test inspection, not a fresh generalization claim. Vendor/company/document/item-category availability remains unverified.",
              "results":results}
    with result_path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    run()
