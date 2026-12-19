# Focused V3 resource/amount ablation

Exactly two new CatBoost configurations were fitted: V2 plus event-1/event-2 resource, and V2 plus event-1/event-2 recorded amount. V2 and full V3 results are reused from the saved comparison; neither baseline was retrained. All configurations use the same 53,408 training / 42,532 validation case IDs and ordering, checked against saved SHA-256 hashes before training.

## Global validation comparison

| Configuration | Features | PR-AUC | ROC-AUC | P5 | P10 | R10 | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 | 23 | 0.1581 | 0.7058 | 0.2205 | 0.1495 | 0.3561 | 15.26 |
| V3-resource-only | 25 | 0.2364 | 0.7221 | 0.2572 | 0.1584 | 0.3774 | 19.14 |
| V3-amount-only | 25 | 0.1655 | 0.7314 | 0.2228 | 0.1544 | 0.3679 | 14.94 |
| V3-event-context | 27 | 0.2495 | 0.7604 | 0.2567 | 0.1747 | 0.4160 | 19.39 |

V2/full-V3 fit times are historical saved measurements; only resource/amount fits were executed now. PR-AUC is sklearn average precision. Top fractions use ceil(k*N) and stable descending-score ranking; recall denominator is all validation positives. Global prevalence is unchanged at 4.199%.

## Invoice and goods-receipt cohorts

Cohorts are the exact transitions Create Purchase Order Item -> Vendor creates invoice (19,189 cases, prevalence 4.857%) and Create Purchase Order Item -> Record Goods Receipt (14,531 cases, prevalence 2.677%). Ranking budgets and recall denominators below are within each cohort.

| Cohort | Configuration | PR-AUC | ROC-AUC | P5 | P10 | R10 |
|---|---|---:|---:|---:|---:|---:|
| Vendor creates invoice | V2 | 0.1320 | 0.6804 | 0.2260 | 0.1610 | 0.3315 |
| Vendor creates invoice | V3-resource-only | 0.2450 | 0.6963 | 0.2792 | 0.1730 | 0.3562 |
| Vendor creates invoice | V3-amount-only | 0.1415 | 0.6952 | 0.2292 | 0.1548 | 0.3187 |
| Vendor creates invoice | V3-event-context | 0.2515 | 0.7285 | 0.2812 | 0.1892 | 0.3895 |
| Record Goods Receipt | V2 | 0.0669 | 0.6131 | 0.0729 | 0.0585 | 0.2185 |
| Record Goods Receipt | V3-resource-only | 0.1067 | 0.6288 | 0.1032 | 0.0736 | 0.2751 |
| Record Goods Receipt | V3-amount-only | 0.0821 | 0.6956 | 0.1018 | 0.0873 | 0.3265 |
| Record Goods Receipt | V3-event-context | 0.1113 | 0.7155 | 0.1114 | 0.0942 | 0.3522 |

## Interpretation

- Resource-only PR-AUC rises from 0.1581 to 0.2364, while amount-only reaches 0.1655. Resource features are therefore the principal source of the observed PR-AUC gain under this fixed model configuration.
- Full V3 still improves on resource-only by 0.0131 PR-AUC and by 0.0162 Precision@10%; top-decile recall increases from 0.3774 to 0.4160. Thus amounts add useful complementary ranking information in combination, despite a modest standalone PR-AUC gain. This is not an additive or causal decomposition of PR-AUC.
- Invoices show the same pattern: resource-only PR-AUC 0.2450 versus full V3 0.2515, while amount-only is 0.1415. For goods receipts, resource-only 0.1067 and amount-only 0.0821 both exceed V2 0.0669, and full V3 is best at 0.1113.
- Amount-only ROC-AUC (0.7314) exceeds resource-only (0.7221), even though its PR-AUC is lower; the ranking metrics emphasize different parts of performance. Resource-only marginally exceeds full V3 P5, by one positive in the global 2,127-case top-5% budget; do not treat this as significant superiority.

## Fixed configuration and safeguards

CatBoost 1.2.10, 300 trees, depth 6, learning rate 0.05, L2=3, Balanced training-only class weights, seed 42, one CPU thread, has_time=True. The complete parameter dictionary and version are checked against the saved V2/full-V3 run. Native category statistics and numeric borders fit on training only, with no eval_set or internal validation/tuning. The two raw resource or amount values are projected from the unchanged first-two-event V3 builder. Empty strings and NONE remain as observed; unseen resource categories use native CatBoost handling. No full-case aggregates, invented fields, source-table changes, or model serialization.

Only train/validation rows and their first-two-event source records are loaded. Exact IDs, order, and inherited V2 fields are checked by the existing context guard. Existing feature builders, experiment reports, and deployed artifacts are unchanged. The new JSON includes the original comparison-file checksum, partition hashes, every metric, group feature lists and fit times.

Exploratory results pending independent V3 leakage verification. Inherited V2 trace-field availability, resource scheduling/identity shortcuts, event-log vs actual ingestion availability, repeated validation use and prior test inspection remain unresolved. A single seed and fixed tree budget do not establish statistical or causal group contributions, nor fresh temporal generalization. No held-out test labels were inspected.

## Reproduction and tests

With requirements-catboost.txt installed: `python -B -m src.models.ablate_context_v3 --output <new-report.json>`. Existing outputs cannot be overwritten. Targeted tests only: `tests/test_context_ablation_v3.py` plus `tests/test_context_v3.py`: 9 passed. Coverage checks exactly two fits, disjoint 25-feature projections, immutable raw values, native categorical declarations, unchanged parameters, no eval_set, prefix isolation and overwrite protection. No commit or push.
