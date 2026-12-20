# Process X-Ray — AS1/H1 and AS3/H2: proposal closure experiments

Date: 20 December 2026. All scores in this report refer to the historically reused **validation set**, not the October–November test set. These are retrospective exploratory checks of the original proposal's research questions, not independently confirmed findings.

## Protocol

The proposal's AS1/H1 concerns the contribution of past-event features; AS3/H2 concerns the benefit relative to a fixed heuristic and random selection at a constant review budget. We performed eight fixed-configuration fits, with no outer-validation hyperparameter selection, using the original V3 K=2 training and validation IDs. Case hashes, prediction timestamps, labels, 60-day maturity and disjointness were checked. Training: 53,408 cases, 2,835 positives; validation: 42,532 cases, 1,786 positives (4.199%). The target remains the union of four future intervention events within 60 days. No held-out test data were accessed. Inherited V2 trace attributes still require independent as-of verification.

The existing feature contract defines A as 7 features (including first activity); A+B as 23 features, and V3 as 27 features. Because A already includes first activity and elapsed duration, this is an incremental representation comparison rather than a clean separation of entirely static from entirely historical features. An additional strict-current CatBoost sensitivity removes first activity from A.

## AS1: Does adding B consistently improve ranking?

| Architecture | A AP | A+B AP | Difference | A hits@10% | A+B hits@10% |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.12269 | 0.12415 | +0.00147 | 614 | 620 |
| Random forest | 0.16621 | 0.16611 | -0.00009 | 627 | 640 |
| CatBoost | 0.16649 | 0.14822 | -0.01827 | 640 | 643 |

Every model is compared with its own fixed configuration. CatBoost A without first activity: AP 0.16447; 646 hits at top 10%. A+B yields modest extra top-decile hits in the paired comparison, but not a consistent AP increase. Consequently, H1 is not consistently supported under K=2. B contains partly overlapping information, e.g. the single step duration is equivalent to total elapsed time at K=2. Do not infer that historical data are generally useless.

## AS3: Equal review budget

Budget = ceil(42,532 × 10%) = 4,254 cases. All comparisons use the same labels and cases.

| Ranking method | AP | Hits@10% | Precision@10% | Recall@10% |
|---|---:|---:|---:|---:|
| Uniform random (expectation) | — | 178.63 | 4.20% | 10.00% |
| Fixed control-marker heuristic | 0.04482 | 315 | 7.40% | 17.64% |
| Training-only last-activity rate | 0.08619 | 448 | 10.53% | 25.08% |
| Recorded V3 CatBoost | 0.24953 | 743 | 17.47% | 41.60% |

The fixed heuristic gives score 1 to selected current control/correction markers from the existing process vocabulary, 0 otherwise (exact list in plan.json). These markers are not proven harmful. The empirical baseline ranks by the smoothed training-only label rate for last activity, with 20 pseudocounts at the training prior, and defaults to that prior for unseen categories. No model or threshold was selected against validation. Score ties are resolved by ascending case ID for reproducibility; this can correlate with purchasing-document groups, so the tie-randomized expected hits are also recorded: 238.52 for the fixed rule and 367.19 for the empirical rule. Uniform selection's expectation is 178.63; deterministic constant-score selection is not equivalent to random selection. V3 is better than both simple rules even using their deterministic results, with 4.16× lift over uniform selection, while still producing 3,511 false alerts. H2 is supported descriptively on this validation cohort, not confirmed on new data.

## Brier and calibration diagnostic

The saved V3 scores have mean 0.31780, whereas the observed event prevalence is 0.04199. Their Brier score **if treated as probabilities** is 0.13456, versus 0.04035 for a constant training-prior probability. Smaller is better for this proper scoring rule. The class-balanced model's outputs are not calibrated probabilities. Keep them as review scores/ranks; calibration is a separate training-only task. No calibration was fitted here. Equal-width reliability bins (with counts) are in results.json.

## Explainability: separate refitted V3 model

A CatBoost refit of the 27-feature representation, using a documented fixed setup, obtains AP 0.24511 and 724 top-decile hits, **not** the previously recorded 0.24953 and 743. Max absolute score difference 0.28119 means exact model parity is not established. Do not replace the frozen model or label this SHAP plot as the explanation of the original saved artifact.

Native CatBoost SHAP values were computed for a seed-42 random sample of 2,000 validation cases, on the raw log-odds scale. Additivity error ≤ 6.3e-15. Top mean absolute SHAP values: event-1 resource 0.40157, last-two transition 0.24331, event-2 amount 0.22841, event-1 amount 0.20250, spend area 0.13498, event-2 resource 0.12502. These are model associations, not business causes. The original model remains unchanged. For an exact production-model SHAP claim, recover the original fitted artifact and verify scores first.

## Reproduce

Inputs are the private K2_train.parquet and K2_validation.parquet from the frozen research handoff, and v3_paired_validation_predictions.parquet (original saved validation scores). They are intentionally absent from this archive. Input hashes and exact features are in results/plan.json. Use a fresh output directory; existing runs are not overwritten.

```sh
python -m pip install -r requirements.txt
python benchmark_as1_as3.py --inputs /path/to/K2_tables --paired /path/to/v3_paired_validation_predictions.parquet --out new_results
```

Runtime recorded in results.json: Python 3.12.16, CatBoost 1.2.10, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0. New results are saved separately from prior artifacts. There is no commit, push, model promotion, or UI change. A single locked post-shift test remains a separate next milestone; the previously inspected historical test cannot provide a new independent confirmation.
