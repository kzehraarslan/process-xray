# V3 business-context availability audit and experiment

## Decision and provenance

The cleaned schema and extraction code distinguish retrospective trace attributes from attributes physically recorded on individual events. `prepare_events.py` copies trace attributes onto every event; seeing vendor/company/document/item attributes in prefix rows is therefore not proof of historical availability. No effective-from timestamps or change history exist for those trace fields. They are excluded from the V3 additions, despite plausible business availability at PO creation.

The accepted additions are the original `resource` and `cum_net_worth_eur` values on event_order 1 and 2. These are parsed directly from event records. The builder enforces exactly one first/second event per case, timestamps no later than prediction_time, and event-two time equality. It stops on absent/invalid values instead of dropping cases or backfilling. Literal blank/NONE actor values are retained; NONE represents no recorded actor, not an invented person. User equals resource on all audited prefixes and is omitted as a duplicate.

The [official dataset description](https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/) describes event resources and anonymized event monetary values. Amounts are anonymized measurements, not real monetary exposures. This audit verifies event-log provenance, not independent source-system ingestion latency. Full-case financial totals, completion flags, and future-event values are never used.

## Candidate audit

Only the 53,408 training and 42,532 validation cases are included; events are Parquet-filtered to orders 1 and 2. T/V mean train/validation. Missing means null, blank, or literal NONE; cardinality below excludes those missing tokens (raw cardinality is also saved in JSON). TV compares categorical frequencies including observed missing tokens; PSI uses training-only quantile bins for amounts. Trace fields are audited at event one because extraction broadcasts a single trace snapshot to all events.

| Cleaned source / original XES key | Prefix order | Missing T/V % | Cardinality T/V | Shift | Availability decision |
|---|---:|---:|---:|---:|---|
| vendor / Vendor | 1 | 0.000/0.000 | 1297/1123 | TV 0.1538 | Unverified trace snapshot; excluded |
| company / Company | 1 | 0.000/0.000 | 2/3 | TV 0.0003 | Unverified trace snapshot; excluded |
| document_type / Document Type | 1 | 0.000/0.000 | 3/3 | TV 0.0077 | Unverified trace snapshot; excluded |
| item_type / Item Type | 1 | 0.000/0.000 | 6/6 | TV 0.0258 | Unverified trace snapshot; excluded |
| sub_spend_area / Sub spend area text | 1 | 0.668/0.799 | 127/123 | TV 0.0573 | Unverified trace snapshot; excluded |
| spend_classification / Spend classification text | 1 | 0.668/0.799 | 3/3 | TV 0.0178 | Unverified trace snapshot; excluded |
| source_system / Source | 1 | 0.000/0.000 | 1/1 | TV 0.0000 | Unverified trace snapshot; excluded |
| gr_based_inv_verif / GR-Based Inv. Verif. | 1 | 0.000/0.000 | 2/2 | TV 0.0034 | Unverified trace snapshot; excluded |
| goods_receipt_flag / Goods Receipt | 1 | 0.000/0.000 | 2/2 | TV 0.0003 | Unverified trace snapshot; excluded |
| purchase_document_id / Purchasing Document | 1 | 0.000/0.000 | 16405/13500 | TV 0.9987 | Unverified trace snapshot; excluded |
| item / Item | 1 | 0.000/0.000 | 162/198 | TV 0.0297 | Unverified trace snapshot; excluded |
| user / User | 1 | 1.844/1.453 | 147/142 | TV 0.2151 | Event-time; duplicate, excluded |
| user / User | 2 | 46.868/46.659 | 241/203 | TV 0.1062 | Event-time; duplicate, excluded |
| resource / org:resource | 1 | 1.844/1.453 | 147/142 | TV 0.2151 | Event-time; included |
| resource / org:resource | 2 | 46.868/46.659 | 241/203 | TV 0.1062 | Event-time; included |
| cum_net_worth_eur / Cumulative net worth (EUR) | 1 | 0.000/0.000 | 7851/6965 | PSI 0.0023 | Event-time; included |
| cum_net_worth_eur / Cumulative net worth (EUR) | 2 | 0.000/0.000 | 7922/7027 | PSI 0.0018 | Event-time; included |

Per-candidate leakage risks and unseen-category rates are recorded in `v3_business_context_audit.json`. Vendor has 1.26% unseen validation levels, but is not admitted because temporal provenance is unverified. Company/document/item types have no observed missing values, which does not resolve availability. Source system is constant. Purchasing document/item IDs risk identity shortcuts. The goods-receipt flag is explicitly marked as a leakage concern in the cleaned schema. Material fields and finer organizational units are not present; no replacements were invented.

Actor-1 unseen validation rate is 8.84%, actor-2 0.77%. Native CatBoost hashing and training-only category statistics/priors handle unseen values; no validation target encoding or rare-category frequency fitting is performed. Original empty spend-area categories remain intact.

## Controlled comparison

V2 has the original 23 features; V3 retains all 23 unchanged and adds four fields: ctxV3_resource_1, ctxV3_amount_1, ctxV3_resource_2, ctxV3_amount_2. Labels, eligibility, case IDs, prediction times and chronological partitions are inherited unchanged. Partition ID hashes match the previous V2 CatBoost experiment.

Both models use CatBoost 1.2.10: 300 trees, depth 6, learning rate 0.05, L2=3, seed 42, one CPU thread, Balanced training-only class weights, has_time=True. All native numeric borders/category statistics fit only on training. No eval_set, early stopping, parameter search, model serialization, or inference/dashboard modification. The initial V3 attempt failed before fitting because pandas StringDtype actors were misclassified as numeric; schema-based categorical selection fixed this, and a regression test covers StringDtype plus unseen actors. The successful rerun uses the same fixed model configuration.

PR-AUC is unweighted sklearn average precision. Top-k metrics use stable ranking and ceil(k*N); R10 divides by all positives in that evaluated cohort. Cohort top-k budgets are local to each cohort, not slices of the global review queue. The global positive prevalence remains 4.199%. Threshold P/R are available in JSON at the existing 0.5 evaluation cutoff; no threshold tuning occurred.

| Cohort / model | Cases | Prevalence | PR-AUC | ROC-AUC | P5 | P10 | R10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All validation / V2 | 42532 | 0.0420 | 0.1581 | 0.7058 | 0.2205 | 0.1495 | 0.3561 |
| All validation / V3-event-context | 42532 | 0.0420 | 0.2495 | 0.7604 | 0.2567 | 0.1747 | 0.4160 |
| Vendor creates invoice / V2 | 19189 | 0.0486 | 0.1320 | 0.6804 | 0.2260 | 0.1610 | 0.3315 |
| Vendor creates invoice / V3-event-context | 19189 | 0.0486 | 0.2515 | 0.7285 | 0.2812 | 0.1892 | 0.3895 |
| Record Goods Receipt / V2 | 14531 | 0.0268 | 0.0669 | 0.6131 | 0.0729 | 0.0585 | 0.2185 |
| Record Goods Receipt / V3-event-context | 14531 | 0.0268 | 0.1113 | 0.7155 | 0.1114 | 0.0942 | 0.3522 |

Successful fit times: V2 15.26s; V3 19.39s (data loading excluded). Overall PR-AUC gain: 0.0914. V2 exactly reproduces the saved CatBoost baseline. V3 also exceeds the previously observed best V2 MLP-A validation PR-AUC of 0.1682, but this is not a fresh confirmatory comparison.

## Limits and verification

The result supports the joint usefulness of prefix-time actor/amount context; it does not isolate which of the four fields contributes the gain. Separate amount-only/actor-only ablations would be a next experiment. High-cardinality actors may still encode scheduling/workflow shortcuts; check robustness on a new mature temporal cohort before deployment. Trace-level vendor/company/document/item attributes need historical as-of evidence from the source owner before admission.

Inherited V2 flow_type and spend_area are themselves trace-derived; holding them fixed provides a controlled incremental comparison but does not independently certify their temporal provenance. No extra retrospective trace reliance is introduced by V3. Repeated validation and prior test inspection prevent claims of unbiased final performance. No held-out test labels were read by this experiment. Existing V2 targets, eligibility, prepared tables, model binaries, and Streamlit integration were not changed.

Final verification: 136 tests passed, four existing warnings, including seven V3 tests for unchanged V2 fields, future-event/trace-snapshot invariance, missing/duplicate/late prefixes, no backfill, native string dtype and unseen categories. No commits or pushes.

Reproduce with the pinned CatBoost experiment environment: `python -B -m src.models.train_context_v3`. Results refuse overwrites; an identical existing audit may be reused after an interrupted fit. Files: `src/features/build_context_v3.py`, `src/models/train_context_v3.py`, `tests/test_context_v3.py`, and the two audit/results JSON files.
