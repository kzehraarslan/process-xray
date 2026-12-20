# Process X-Ray — Locked historical post-shift evaluation (20 December 2026)

## Decision and evidence provenance

The original V3 K2 CatBoost was reconstructed on Zehra's Mac using its original data, exact configuration and CatBoost 1.2.10. Every one of the 42,532 validation scores matched on the Mac (reported max difference 0.0). The uploaded artifact was independently loaded and verified in the test runtime: max absolute error 1.1102230246251565e-16, AP 0.24953325425058392. The previous Linux refit failed exact parity and was not used. Both native K3/K5 artifacts were verified by their existing SHA-256 checksums. No model was fitted or tuned during the test evaluation. The protocol was recorded before opening the test labels.

This is a **historical post-shift test, previously inspected during V2**, not a new independent confirmatory test. It is the first frozen V3/dynamic test under this workflow. Original target: one or more of Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt strictly after event 2 and within 60 days. These are intervention proxies, not verified failures, harm or fraud.

The original test comprises 33,086 cases, 2,817 positives (8.514%), prediction dates 2018-10-01 03:12 UTC – 2018-11-17 23:27 UTC. Windows mature by 2019-01-17 UTC. Train and validation case IDs are disjoint from the test; the original split hashes and all 33,086 original labels were verified against the cleaned event log. Sixteen cases share a purchasing-document identifier with training; document-excluded K2 AP 0.174039 is virtually unchanged. This is case-level separation, not universally document-level separation.

## K2: test result

| Metric | Historical V2 RF test (not rerun) | Exact V3 CatBoost K2 test |
|---|---:|---:|
| Average Precision | 0.134686 | **0.174340** |
| ROC-AUC | 0.642585 | **0.680244** |
| P@10% | 15.62% | **18.25%** |

The old RF report uses the same reported split count and prevalence but does not store a test case-ID hash. Treat its comparison as a historical reference, not a paired refit. V3 AP improved by 0.03965 (29.44% relative to that V2 AP), yet fell from its original validation AP 0.24953. No high-accuracy claim.

Top-decile budget is 3,309 cases, with 604 genuine target cases caught (recall 21.44%), 2,705 false alerts and 2,213 other positive cases missed. Uniform random selection expects 281.73 positives at the same budget; the actual lift is 2.1439x (not the validation lift 4.16x).

| Method, same budget | Hits | P@10% |
|---|---:|---:|
| Random selection (expectation) | 281.73 | 8.51% |
| Fixed control-marker heuristic (case-ID tie break) | 250 | 7.56% |
| Training-only last-activity smoothed rate (case-ID tie break) | 317 | 9.58% |
| V3 K2 | 604 | 18.25% |

The training-only empirical rule uses 20 pseudocounts toward the overall training prior; exact rule activities and logic are in code. Rule ties may be affected by case-ID ordering. There is no threshold or rule adjustment after the test.

## Dynamic risk: native stage populations

The deadline remains t2 + 60 days; a later stage is eligible only when reached before that original deadline and no target event has occurred through the prediction timestamp. Existing K3/5 models were not retrained. Stage-native K2 comparators below use exactly the same cases and original labels as each update.

| Stage | Cases | Positives | AP (old K2 → update) | Hits@10% (old K2 → update) | P@10% (old K2 → update) | R@10% (old K2 → update) |
|---|---:|---:|---:|---:|---:|---:|
| K2 | 33,086 | 2,817 | 0.17434 → 0.17434 | 604 → 604 | 18.25% → 18.25% | 21.44% → 21.44% |
| K3 | 29,049 | 963 | 0.07428 → 0.12404 | 191 → 262 | 6.57% → 9.02% | 19.83% → 27.21% |
| K5 | 20,907 | 449 | 0.05148 → 0.16107 | 54 → 188 | 2.58% → 8.99% | 12.03% → 41.87% |

K3 native stage improves by 71 positives at the same 2,905-case quota (+37.17% vs K2 hits), median delay 2.62 days. K5 improves by 134 at the same 2,091-case quota (+248.15% vs K2 hits), median delay 21.04 days. Both beat their earlier scores on identical eligible cases in post-shift testing, but absolute performance is lower than earlier validation.

### Common evaluation cohort, native training models

Same 20,907 test cases and 449 positives on all rows; all use the original K2 deadline and label. Native training cohorts differ across stages; this is common evaluation, not common-training-model comparison.

| Stage | AP | ROC-AUC | P@10% | R@10% | Hits/2,091 |
|---|---:|---:|---:|---:|---:|
| K2 | 0.05148 | 0.48366 | 2.58% | 12.03% | 54 |
| K3 | 0.12198 | 0.63296 | 5.88% | 27.39% | 123 |
| K5 | 0.16107 | 0.79112 | 8.99% | 41.87% | 188 |

Population coverage: K3 87.80% of all original test cases, 34.19% of original positives; K5 63.19% of cases, **15.94% of original positives**. K3 excludes 1,854 already-observed positives; K5 excludes 2,060 already-observed positives, and 308 positives that did not reach K5 by the deadline. The improvement is a later conditional ranking result, not detection of all 2,817 positives or proof that waiting is better. There is no cumulative operational alert-budget study. Median remaining time at K3 is 57.38 days; K5 38.96 days. More observations and a shorter remaining horizon both change information available.

## Drift, robustness and calibration

- K2 resource-1 unseen in training: 19,496 / 33,086 cases (58.93%). Seen: 13,128 cases, AP 0.22042; unseen: 19,496 cases, AP 0.13399. Missing: 462 cases, AP 0.80536, only 47 positives; small subgroup, descriptive only. Subgroup prevalences differ; this does not isolate causal effect of resource identity. The drift concern is corroborated.
- Test prevalence 8.51% versus validation 4.20%; raw scores are not calibrated probabilities. On the test, mean K2 score 0.47692; if interpreted as probabilities Brier 0.25926, worse than constant training-prior Brier 0.07892. No calibration fitted.
- Exact uploaded K2 CatBoost now has model-specific native SHAP values from 2,000 randomly sampled validation cases (seed 42). Additivity verified against raw log-odds. Top mean absolute SHAP: resource at event 1 0.39496, amount at event 2 0.24439, transition 0.24396, amount at event 1 0.18227, resource at event 2 0.13543. These explain predictive associations, not business causes. This supersedes the earlier non-parity SHAP diagnostic for the exact model claim.
- Prior validation/test reuse and trace-attribute as-of provenance limitations remain. New independent data and operational evaluation required before production.

## Reproduce (no model training)

Inputs are intentionally not included: original private V2 table, clean events, frozen K2 train/validation inputs, V3 paired validation scores, exact Mac model, original dynamic model directory (with model manifest). Use the original failed-parity protocol from the earlier locked attempt or the included verified protocol; source hashes are checked. All substantive configuration remains unchanged.

```sh
python -m pip install -r requirements.txt
python -B code/test_fixed_deadline.py
python -B code/verify_uploaded_k2.py \
 --model /path/to/verified_original_v3_k2.cbm \
 --original-protocol results/protocol.json \
 --inputs /path/to/frozen_K2_tables \
 --paired /path/to/v3_paired_validation_predictions.parquet \
 --updates /path/to/dynamic_model_directory \
 --out new_verified_models \
 --full /path/to/prefix_features_v2.parquet \
 --events /path/to/events_clean.parquet
python -B code/run_locked_test.py \
 --inputs /path/to/frozen_K2_tables --locked new_verified_models \
 --updates /path/to/dynamic_model_directory \
 --full /path/to/prefix_features_v2.parquet \
 --events /path/to/events_clean.parquet --out new_test_results
```

The second command reproduces the already completed locked historical evaluation; do not use it to tune alternatives. Only aggregates are delivered. No labels or predictions per case, data or model binaries are in this archive. No original file, model, repository or dashboard changed; no Git actions performed.
