# Paired V2/V3 generalization audit

**Recommendation: retain full V3 as a provisional candidate, not a promoted/deployed model.** Gains persist across several large observed validation groups, but are attenuated for unseen resource 1, uncertain for unseen resource 2, and unverified after the process shift.

## Reconstruction and alignment

No saved V2/V3 CatBoost binaries or per-case validation scores existed. Exactly two frozen reconstructions were performed: the established 23-feature V2 and 27-feature full V3. CatBoost 1.2.10, 300 trees, depth 6, learning rate 0.05, L2=3, Balanced training-only class weights, seed 42, one CPU thread and has_time=True match the saved run. No tuning, eval_set, feature/split selection or early stopping. Original builders and integration were unchanged.

Ordered case-ID hashes match the prior experiment: 53,408 training and 42,532 validation cases. Source prefix availability and inherited-column invariance were checked by the existing guard. Every saved overall validation metric (including AP, ROC-AUC and queue metrics) reproduced to absolute tolerance 1e-12 BEFORE any subgroup analysis. Aggregate metrics reproduce, but original individual scores were unavailable for byte-level comparison.

New aligned per-case scores are saved at `data/processed/v3_paired_validation_predictions.parquet`: validation case IDs, timestamps, labels, paired scores, raw resource values, training-vocabulary status, transition, month and purchasing-document bootstrap ID. The Parquet carries a frozen reconstruction manifest and its checksum is in the JSON. Existing models, reports and feature tables were not overwritten. No held-out labels were loaded.

## Definitions and uncertainty

- Seen/unseen refer to NONMISSING identities present/absent in training at the same event position. Missing (null/blank/NONE) is separate. Thus resource-1 groups are 38,154 seen + 3,760 unseen + 618 missing; resource-2 groups are 22,360 seen + 327 unseen + 19,845 missing. The additional resource-2-present group includes both seen and unseen identities.
- PR-AUC is sklearn average precision. For each row, Precision@10% selects ceil(0.1*N) cases ranked WITHIN that subgroup; original ordered case positions break score ties. Lift = subgroup Precision@10% / subgroup prevalence, separately for V2 and V3. It is not a probability or an additive contribution to global AP.
- Intervals are paired 95% percentile intervals for delta AP from 400 purchasing-document-cluster bootstrap draws, seed 42. Identical cluster multiplicities weight both models; tie-aware weighted AP was checked against sklearn on fixtures and actual scores. Clustering addresses related line items but not all staff/time dependence. Intervals condition on fixed fits, omit training/seed variability, are unadjusted across overlapping groups and are not independent confirmation after repeated validation reuse.
- Unstable (*) means fewer than 1,000 cases or 50 positives/negatives. Intervals are omitted below 200 cases, 20 positives/negatives or 30 documents. All available descriptive rows are shown; single-class groups are not interpreted. Major transitions have >=500 cases; secondary transitions with 100-499 cases are also shown; smaller ones are pooled.

## Paired subgroup results

| Group | Cases / positives | Prevalence | AP V2 → V3 | ΔAP [95% interval] | P10 V2 → V3 | Lift V2 → V3 |
|---|---:|---:|---:|---:|---:|---:|
| overall | 42,532 / 1,786 | 4.20% | 0.1581 → 0.2495 | +0.0914 [+0.0514, +0.1342] | 0.1495 → 0.1747 | 3.56 → 4.16 |
| resource1_seen | 38,154 / 1,656 | 4.34% | 0.1710 → 0.2568 | +0.0858 [+0.0461, +0.1256] | 0.1564 → 0.1816 | 3.60 → 4.18 |
| resource1_unseen | 3,760 / 95 | 2.53% | 0.0560 → 0.0741 | +0.0181 [+0.0003, +0.0510] | 0.0638 → 0.0665 | 2.53 → 2.63 |
| resource1_missing * | 618 / 35 | 5.66% | 0.4018 → 0.4377 | +0.0358 [-0.0478, +0.1371] | 0.3387 → 0.3387 | 5.98 → 5.98 |
| resource2_seen | 22,360 / 721 | 3.22% | 0.1071 → 0.1571 | +0.0500 [+0.0287, +0.0683] | 0.0993 → 0.1275 | 3.08 → 3.95 |
| resource2_unseen * | 327 / 8 | 2.45% | 0.1090 → 0.1587 | +0.0497 insufficient support | 0.0303 → 0.0606 | 1.24 → 2.48 |
| resource2_missing | 19,845 / 1,057 | 5.33% | 0.1952 → 0.3088 | +0.1136 [+0.0544, +0.1733] | 0.2091 → 0.2343 | 3.93 → 4.40 |
| resource2_present | 22,687 / 729 | 3.21% | 0.1067 → 0.1556 | +0.0490 [+0.0288, +0.0667] | 0.0992 → 0.1252 | 3.09 → 3.90 |
| PO → Vendor creates invoice | 19,189 / 932 | 4.86% | 0.1320 → 0.2515 | +0.1196 [+0.0702, +0.1683] | 0.1610 → 0.1892 | 3.32 → 3.89 |
| PO → Record Goods Receipt | 14,531 / 389 | 2.68% | 0.0669 → 0.1113 | +0.0444 [+0.0242, +0.0681] | 0.0585 → 0.0942 | 2.18 → 3.52 |
| PO → Receive Order Confirmation | 5,394 / 204 | 3.78% | 0.0775 → 0.1077 | +0.0302 [+0.0108, +0.0530] | 0.0981 → 0.1278 | 2.60 → 3.38 |
| PO → Delete Purchase Order Item * | 1,189 / 8 | 0.67% | 0.0514 → 0.0116 | -0.0399 insufficient support | 0.0084 → 0.0084 | 1.25 → 1.25 |
| Vendor creates invoice -> Create Purchase Order Item * | 583 / 21 | 3.60% | 0.1952 → 0.2010 | +0.0058 [-0.0995, +0.0918] | 0.1695 → 0.2203 | 4.71 → 6.12 |
| PO → Record Service Entry Sheet * | 371 / 5 | 1.35% | 0.1549 → 0.2609 | +0.1059 insufficient support | 0.0789 → 0.0789 | 5.86 → 5.86 |
| Create Purchase Requisition Item -> Create Purchase Order Item * | 367 / 66 | 17.98% | 0.3509 → 0.4169 | +0.0660 [-0.0131, +0.1470] | 0.3784 → 0.4324 | 2.10 → 2.40 |
| PO → Vendor creates debit memo * | 252 / 113 | 44.84% | 0.5140 → 0.6384 | +0.1245 [-0.1163, +0.4255] | 0.5000 → 0.4615 | 1.12 → 1.03 |
| SRM: Created -> SRM: Complete * | 209 / 6 | 2.87% | 0.1012 → 0.1007 | -0.0005 insufficient support | 0.0476 → 0.0952 | 1.66 → 3.32 |
| PO → Change Delivery Indicator * | 106 / 0 | 0.00% | not interpreted | — | — | — |
| transitions: pooled <100 cases * | 341 / 42 | 12.32% | 0.3001 → 0.3782 | +0.0781 [-0.0702, +0.1640] | 0.1714 → 0.3429 | 1.39 → 2.78 |
| 2018-06 | 21,615 / 864 | 4.00% | 0.1188 → 0.2254 | +0.1067 [+0.0648, +0.1464] | 0.1388 → 0.1605 | 3.47 → 4.02 |
| 2018-07 | 20,203 / 898 | 4.44% | 0.2229 → 0.3156 | +0.0928 [+0.0444, +0.1327] | 0.1633 → 0.1925 | 3.67 → 4.33 |
| 2018-08 * | 714 / 24 | 3.36% | 0.0833 → 0.0727 | -0.0106 [-0.1693, +0.0573] | 0.0972 → 0.0556 | 2.89 → 1.65 |

## What the paired evidence supports

- Overall AP improves 0.1581 → 0.2495 (delta +0.0914, document-bootstrap interval +0.0514 to +0.1342). Gains occur in both June (+0.1067) and July (+0.0928), not only one earlier month.
- Resource-1 seen identities gain +0.0858 AP; unseen identities gain only +0.0181 (interval approximately +0.0003 to +0.0510). Their P10 increases by just one retrieved positive (24 → 25 among 376 top-ranked unseen cases). Unseen prevalence is lower (2.53% vs 4.34% seen), and case mixes differ. This is evidence of attenuation, not proof of memorization or robust unseen-resource generalization.
- Resource-2 missing cases gain +0.1136, but present cases also gain +0.0490. A gain in a missing-resource cohort cannot establish that missingness caused it: resource 1 and amounts still vary. Resource-2 unseen has only 8 positives among 327 cases; its apparent improvement is unstable and no interval is reported.
- Positive large-cohort gains occur for invoice (+0.1196), goods receipt (+0.0444), and order confirmation (+0.0302). The effect is therefore not confined to a single transition, although the invoice/missing-resource-2 and familiar-identity cohorts show the largest AP deltas. These groups overlap and AP is nonadditive; the table is not a decomposition of overall gain.
- Early August has only 714 cases and 24 positives: delta AP -0.0106 with a wide interval crossing zero. PO deletion has only 8 positives; its negative delta is similarly not reliable. Secondary/rare cohorts must not be treated as model-selection evidence.

## September and October cannot be evaluated here

The unchanged validation predicate requires label_available_time < October 1, 2018 and a fixed 60-day window. Its actual predictions end on August 1. September cases are outside this validation partition (maturity-gap period); October cases belong to the existing held-out partition. No September/October labels or scores were loaded for this audit. Evaluating those months would require relaxing at least one explicit constraint. Prior label-free resource-drift statistics do not establish predictive performance. Earlier repeated inspection also means the historical test set is not fresh confirmation.

## Technical recommendation and next evidence

**Retain full V3 as a provisional candidate.** The paired results do not justify rejecting it: major observed cohorts show consistent directional gains. They also do not justify promotion: unseen-resource gains are weaker, rare unseen groups remain unresolved, early-August evidence is unstable, and no post-shift performance is available under the fixed split.

Before promotion, independently verify historical event/ingestion provenance and inherited V2 trace-field availability; investigate more robust identity representations and resource/document-disjoint evaluation in a separately authorized, prespecified study; and confirm on a fresh mature temporal cohort. Do not tune features, thresholds or parameters using this audit. Confidence intervals here are exploratory conditional descriptions, not significance claims or independent generalization validation.

Five focused tests passed. No full-suite run, hyperparameter tuning, commit, push or Streamlit changes. Frozen configuration, hashes, all subgroup metrics, support flags, cluster counts and interval methods are in `v3_paired_generalization.json`. The reconstruction/analysis implementation is `src/models/paired_generalization_v3.py`; its default outputs intentionally refuse overwrite. A validated saved paired score file permits subsequent analyses without retraining.
