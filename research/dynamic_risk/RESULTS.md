# Fixed-deadline dynamic risk: measured results

## 1. Matched comparison: same cases, labels, and deadline

All K use the same 32,013 training cases (814 positives) and 22,723 validation cases (427 positives, 1.8792%). These are retrospectively selected K5 survivors, not all operational cases. The original deadline is event-2 time + 60 days for every K.

| K | AP | ROC-AUC | Precision@10% | Recall@10% | Positives found / 2,273 | Lift@10% | Median additional wait |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.150589 | 0.710660 | 7.44% | 39.58% | 169 | 3.96× | 0.00 days |
| 3 | 0.308213 | 0.815037 | 10.56% | 56.21% | 240 | 5.62× | 1.43 days |
| 5 | 0.404087 | 0.931511 | 15.22% | 81.03% | 346 | 8.10× | 24.18 days |

## 2. Native stage comparison: deployment-relevant populations

| Update stage | Validation n | Positives | Prevalence | AP, K2 on same cases | AP, stage model | P@10 K2 → stage | R@10 K2 → stage | Hits K2 → stage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 42,532 | 1,786 | 4.20% | 0.249533 | 0.249533 | 17.47% → 17.47% | 41.60% → 41.60% | 743 → 743 |
| 3 | 37,730 | 1,061 | 2.81% | 0.177249 | 0.209953 | 11.24% → 12.93% | 39.96% → 45.99% | 424 → 488 |
| 5 | 22,723 | 427 | 1.88% | 0.151709 | 0.404087 | 7.70% → 15.22% | 40.98% → 81.03% | 175 → 346 |

Stage populations differ; comparing AP across the native rows directly would be misleading. Compare each update model to the K2 score on the same eligible cases. The three stage-specific review budgets are not a joint operational review budget.

## 3. Time and population cost

| K | Eligible validation cases | Eligible positives / 1,786 | Median wait after K2 | Median time left |
|---|---:|---:|---:|---:|
| 2 | 42,532 (100.00%) | 1,786 (100.00%) | 0.00 days | 60.00 days |
| 3 | 37,730 (88.71%) | 1,061 (59.41%) | 1.44 days | 58.56 days |
| 5 | 22,723 (53.43%) | 427 (23.91%) | 24.18 days | 35.82 days |

At K5, 1,155 positive cases are excluded because a target already occurred through the K5 timestamp; another 204 original positives did not reach K5 within the original deadline. K5 captures 346 of its 427 eligible positives, not 81% of all 1,786 original positives. Retain K2 as early warning.

## 4. Robustness within training-only temporal folds

| Fold | Stage | Fit positives | Eval positives | AP update − K2 | P@10 update − K2 |
|---|---:|---:|---:|---:|---:|
| 1 | 3 | 97 | 123 | +0.011316 | +1.66 pp |
| 2 | 3 | 189 | 115 | +0.016965 | +2.41 pp |
| 3 | 3 | 322 | 102 | +0.159241 | +4.17 pp |
| 1 | 5 | 64 | 68 | +0.134951 | +10.08 pp |
| 2 | 5 | 115 | 45 | +0.049284 | +3.86 pp |
| 3 | 5 | 196 | 66 | +0.153283 | +17.65 pp |

All three adequately supported folds improved in both metrics for K3 and K5. Both stages passed the predeclared candidate guard. Document-cluster paired bootstrap, 400 draws (conditional on matched validation sample):
- K3 vs K2: ΔAP 95% interval [+0.0329, +0.2430], ΔP@10 [+1.32, +5.68] percentage points.
- K5 vs K2: ΔAP 95% interval [+0.1607, +0.3219], ΔP@10 [+5.68, +10.58] percentage points.

## 5. Decision

K2 → K3 → K5 is a justified experimental **dynamic risk ranking** design without moving the original deadline. K3 is the more prompt update; K5 gives stronger later ranking for its still-eligible cases. The increase can reflect both extra observations and a shorter remaining window. Fresh independent evaluation and an end-to-end time-dependent alert budget / intervention utility study are required before production. Scores are not calibrated probabilities. No held-out test labels were accessed. The original dashboard/repository were not modified.
