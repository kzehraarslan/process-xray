# Independent event targets: semantic and learnability audit

## Decision table

All four targets have >=100 training positives and support a full fixed CatBoost fit. Temporal support and predictive evidence must be read separately from that numerical feasibility.

| Target | Train positives / prevalence | Validation positives / prevalence | Supported inner fits | Global same-target AP | Event-model AP | Event-model P@10 lift | Semantic scope |
|---|---:|---:|---:|---:|---:|---:|---|
| Change Price | 975 / 1.8256% | 440 / 1.0345% | 3/3 | 0.07308 | 0.19335 | 4.00 | Revision proxy; not necessarily harmful |
| Change Quantity | 1,273 / 2.3835% | 915 / 2.1513% | 3/3 | 0.11931 | 0.19245 | 4.53 | Revision proxy; not necessarily harmful |
| Cancel Goods Receipt | 312 / 0.5842% | 196 / 0.4608% | 3/3 | 0.01002 | 0.03388 | 4.08 | Reversal/correction proxy; harm unverified |
| Cancel Invoice Receipt | 623 / 1.1665% | 349 / 0.8206% | 3/3 | 0.11228 | 0.18837 | 4.58 | Reversal/correction proxy; harm unverified |

Prevalence is the no-information AP reference over all 53,408 training or 42,532 validation cases, not only union positives. A multi-target case remains positive for each applicable label; other-target cases remain negatives for the label being predicted.

## What these labels mean

The [official BPI process description](https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/) describes multiple matching flows and partial receipts/invoices, but provides no case-level harmfulness, fraud, loss or avoidable-rework gold standard. The names identify recorded operations, not their business reason or preventability.

[The 2019 challenge analysis](https://icpmconference.org/2019/wp-content/uploads/sites/6/2019/07/BPI-Challenge-Submission-7.pdf) (tables 16/18) treats price/quantity changes as possible post-invoice adaptations and receipt cancellations as possible process aborts. That is a participant's interpretation, not an authoritative harmful-outcome label. [SAP purchasing guidance](https://help.sap.com/docs/buying-invoicing/sap-ariba-procurement-solutions-buyer-help-roadmap/6b3a578ec1da1014b785f00147c72555.html) illustrates legitimate order changes; [SAP correction guidance](https://learning.sap.com/courses/managing-logistics-in-sap-business-one/solving-issues-in-purchasing) illustrates cancel/reissue workflows. These general examples do not certify this dataset's exact software, transaction codes or reasons.

| Activity | Supported interpretation | Necessarily harmful? | Rework construct limitation |
|---|---|---|---|
| Change Price | Recorded price revision in the purchasing process; reason and correctness of the previous price are not labeled. | No | Revision-related proxy; may be legitimate commercial or post-invoice adjustment. Not confirmed erroneous/wasteful rework. |
| Change Quantity | Recorded quantity revision; neither the cause nor whether demand changed legitimately is labeled. | No | Revision-related proxy, possibly normal requirement/invoice adaptation. Not inherently operational failure. |
| Cancel Goods Receipt | Recorded cancellation/reversal of a goods-receipt posting; not proof that a corrective repost or physical return occurs. | No | Stronger reversal/correction-related proxy, but cancellation can be an approved normal correction; harm and reason are unknown. |
| Cancel Invoice Receipt | Recorded invoice-receipt cancellation/reversal; no reason code or linked corrective-cycle gold standard in the modeled event fields. | No | Stronger invoice reversal/correction-related proxy. Does not establish fraud, financial loss or avoidable failure. |

A strict rework definition would require evidence of a correction/repetition cycle, reason/necessity and ideally effort or delay. A cancellation is stronger evidence of reversal than a generic change, but need not imply a repost, preventable error or financial damage. The union is defensible as a broad recorded-intervention endpoint, not validated harmful rework.

## Label reconstruction and audit

Independent positive iff original event_order>2 and prediction_time<event_time<=prediction_time+60 days. Complete horizon must end by 2019-01-17 UTC. Any target in prefix, suspect-time record anywhere in selected cases, duplicate event order, missing prefix or later-order target timestamp<=prediction time raises an error. No case is silently removed/re-admitted. Original union eligibility and IDs are preserved, including exclusion of prefixes containing any of the four targets.

The four-label OR exactly reproduces 2,835 training and 1,786 validation union positives: **zero mismatches**. Multiple distinct labels occur in 338/111 training/validation cases. Target-label sums exceed union counts because of overlap; repeated records count once per label. Full pairwise intersections, exact combinations, prediction-month counts/prevalence, qualifying-event-month counts, flow-type and activity-transition distributions are in the audit JSON. Flow uses the frozen existing featA_flow_type; no new trace data are introduced.

Documentation discrepancy: reports/target_definition.md still describes a legacy completion-based censoring rule. This experiment follows src/features/build_prefixes_v2.py's actual fixed 60-day maturity/censoring logic; the old report is preserved unchanged.

## Same-target model comparisons

| Target / model | AP | Prevalence AP baseline | ROC-AUC | P@5% | P@10% | Recall@10% | Lift@10% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Change Price / global union-score comparator | 0.073080 | 0.010345 | 0.751563 | 0.055947 | 0.039022 | 0.377273 | 3.772018 |
| Change Price / event-specific CatBoost | 0.193345 | 0.010345 | 0.761042 | 0.066761 | 0.041373 | 0.400000 | 3.999248 |
| Change Quantity / global union-score comparator | 0.119313 | 0.021513 | 0.768817 | 0.141044 | 0.095205 | 0.442623 | 4.425397 |
| Change Quantity / event-specific CatBoost | 0.192454 | 0.021513 | 0.799280 | 0.142924 | 0.097555 | 0.453552 | 4.534666 |
| Cancel Goods Receipt / global union-score comparator | 0.010021 | 0.004608 | 0.701398 | 0.012694 | 0.013869 | 0.301020 | 3.009638 |
| Cancel Goods Receipt / event-specific CatBoost | 0.033877 | 0.004608 | 0.781834 | 0.027739 | 0.018806 | 0.408163 | 4.080865 |
| Cancel Invoice Receipt / global union-score comparator | 0.112277 | 0.008206 | 0.749834 | 0.059238 | 0.036906 | 0.449857 | 4.497721 |
| Cancel Invoice Receipt / event-specific CatBoost | 0.188366 | 0.008206 | 0.753079 | 0.061589 | 0.037612 | 0.458453 | 4.583665 |

The comparator is the identical saved V3 union-model score vector evaluated against each independent target, not its old combined-label AP. Scores are uncalibrated; no threshold search, score OR or multiplication of label probabilities is performed.

## Temporal learnability evidence

| Target | Inner fold | Fit positives | Evaluation positives | Event AP | Global same-target AP | Event P@10 |
|---|---:|---:|---:|---:|---:|---:|
| Change Price | 1 | 22 | 61 | 0.03521 | 0.03324 | 0.02651 |
| Change Price | 2 | 59 | 66 | 0.02668 | 0.03820 | 0.02591 |
| Change Price | 3 | 102 | 35 | 0.07910 | 0.03155 | 0.04135 |
| Change Quantity | 1 | 50 | 108 | 0.03236 | 0.05932 | 0.04096 |
| Change Quantity | 2 | 103 | 79 | 0.05120 | 0.04328 | 0.05440 |
| Change Quantity | 3 | 187 | 44 | 0.07215 | 0.04211 | 0.06015 |
| Cancel Goods Receipt | 1 | 20 | 19 | 0.00777 | 0.00496 | 0.00723 |
| Cancel Goods Receipt | 2 | 42 | 23 | 0.05541 | 0.00827 | 0.02591 |
| Cancel Goods Receipt | 3 | 62 | 20 | 0.01305 | 0.02188 | 0.01128 |
| Cancel Invoice Receipt | 1 | 52 | 42 | 0.00901 | 0.01875 | 0.00482 |
| Cancel Invoice Receipt | 2 | 75 | 12 | 0.00431 | 0.00846 | 0.00259 |
| Cancel Invoice Receipt | 3 | 140 | 51 | 0.34109 | 0.31328 | 0.09398 |

## Reproduction and safeguards

Python 3.12 + requirements-catboost.txt. Run python -B -m src.models.train_event_targets_v3 --stage audit, then --stage train. Fixed original CatBoost configuration: 300 iterations, depth 6, learning rate .05, L2=3, Balanced, seed 42, has_time=True, CPU/thread_count=1. Class weights derive from each fit's independent labels. No architectures, tuning, eval_set or early stopping.

Original temporal inner windows and 60-day fit-label maturity are reused. Inner fits need >=200 cases and >=20 positives/negatives; full fits need >=1000 cases and >=100 positives/negatives, all decided from training only. Supported targets are all refit before validation model scoring. Validation labels are audited descriptively up front as requested; they do not choose target/configuration/feature/threshold decisions. Monthly validation model comparisons, stability flags, all histories/counts and fit times are saved.

Frozen validation covers June–August, not a post-September shift evaluation. Validation has been repeatedly reused and the historical test inspected previously; results are exploratory, not independent confirmation. Model accuracy cannot validate the semantic meaning of harmful rework, and narrowing the scientific endpoint based on this validation alone would require independent confirmation.

New research labels/models/scores: data/processed/v3_event_specific_targets/. Future-event label records are kept separate from the original prefix-only 27-feature inputs. Old targets/artifacts/feature builders/datasets, dashboard and Aslı handoff remain unchanged. Outputs refuse overwrite, with hashed checkpoints for recovery. No commit/push or automatic further experiment.

## Final decision and verification

See v3_event_specific_targets_decision.md for the concise support/signal/semantic decision table and recommendation. All four models show same-target predictive signal, but the composite is a broad intervention proxy rather than verified harmful rework. Keep changes as separately named revision outcomes; consider cancellations as a narrower reversal/correction research scope, not as automatically harmful events. No production target/model was replaced and no further experiment was launched.

194 tests passed, with four existing warnings. Independent checks reproduced all four labels from raw event records, zero OR mismatches, frozen IDs/labels/maturity, all 12 inner comparisons and four full-model comparisons, original 27-feature schemas and fixed parameters. Verification: v3_event_specific_targets_verification.json.
