# Frozen V3 CatBoost + XGBoost ensemble

**Outcome:** no interior blend met the prespecified training-only AP, P@10,
temporal-consistency and supported-unseen guards. The selected fallback is
100% CatBoost; its main-validation metrics are unchanged. No 25/50/75% interior
blend was evaluated on main validation, and no new ensemble improvement is claimed.

All blending choices used original training cases only. Main validation is historically reused, not independent confirmation. No held-out test rows/labels, parameter changes, new base-model fits, feature changes or deployment edits.

## Complementarity on training-only folds

| Fold | Pearson | Spearman | Top-10% shared / k | Shared positive hits | Cat-only positive hits | XGB-only positive hits |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.1429 | 0.2384 | 68/415 | 9 | 42 | 36 |
| 2 | 0.6351 | 0.4757 | 211/386 | 26 | 12 | 19 |
| 3 | 0.6746 | 0.5372 | 167/266 | 39 | 8 | 11 |

Top-decile k=ceil(0.1×cohort cases), stable descending order retaining frozen case ordering for ties. Unique positive hits refer to case sets, not event counts. Jaccard, Kendall tau-b, union recall, score distributions and all counts are in JSON.

## Prespecified blend comparison

| Method | Cat / XGB | Mean AP | Fold APs | Mean P@10 | Supported unseen AP* | Fold AP wins vs Cat | Eligible |
|---|---:|---:|---|---:|---:|---:|---|
| raw | 1.00/0.00 | 0.14364 | 0.0893/0.0868/0.2548 | 0.13268 | 0.0901 | 0 | True |
| raw | 0.75/0.25 | 0.14934 | 0.1004/0.1021/0.2455 | 0.13054 | 0.0786 | 2 | False |
| raw | 0.50/0.50 | 0.15403 | 0.1002/0.1121/0.2498 | 0.13055 | 0.0760 | 2 | False |
| raw | 0.25/0.75 | 0.15236 | 0.0967/0.1186/0.2417 | 0.13644 | 0.0754 | 2 | False |
| raw | 0.00/1.00 | 0.14421 | 0.0817/0.1215/0.2294 | 0.13766 | 0.0754 | 1 | False |
| rank | 1.00/0.00 | 0.14364 | 0.0893/0.0868/0.2548 | 0.13268 | 0.0901 | 0 | True |
| rank | 0.75/0.25 | 0.15185 | 0.0964/0.1009/0.2583 | 0.12823 | 0.0890 | 3 | False |
| rank | 0.50/0.50 | 0.15168 | 0.0966/0.1077/0.2508 | 0.12957 | 0.0867 | 2 | False |
| rank | 0.25/0.75 | 0.14998 | 0.0906/0.1129/0.2464 | 0.13124 | 0.0850 | 2 | False |
| rank | 0.00/1.00 | 0.14421 | 0.0817/0.1215/0.2294 | 0.13766 | 0.0754 | 1 | False |

*Only fold 1 has >=200 cases and >=20 positives/negatives among unseen resources: 413 cases/35 positives. Folds 2/3 have 464/13 and 94/1; their metrics are descriptive only. No claim of replicated robust unseen performance.

Cat-only is fallback. Other candidates require higher macro mean AP than Cat-only, AP wins in >=2/3 folds, no macro mean P@10 loss versus Cat-only, no AP loss on adequately supported unseen folds. Rank eligible candidates by mean AP, mean P@10, minimum fold AP; exact ties prefer raw then higher Cat weight. No main-validation weight selection.

Raw blends are convex sums of uncalibrated raw scores. Rank blends use (average rank−0.5)/n separately for each model over the complete fixed evaluation cohort, with midranks for ties. Rank normalization uses no labels. It is batch-relative and cannot be interpreted as a calibrated probability or stable standalone case score. Inner normalization is within each fold; outer normalization uses all 42,532 validation cases together, before subgroup analysis. No alternative weights are evaluated on main validation.

Selected before loading main-validation scores: **raw, 100% CatBoost / 0% XGBoost**.

## Single selected main-validation comparison

| Model | AP | ROC-AUC | P@5% | P@10% | Recall@10% | Seen resource-1 AP | Unseen resource-1 AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| catboost | 0.249533 | 0.760405 | 0.256700 | 0.174659 | 0.416013 | 0.256795 | 0.074069 |
| xgboost | 0.256673 | 0.728714 | 0.252468 | 0.167137 | 0.398096 | 0.267966 | 0.061078 |
| selected | 0.249533 | 0.760405 | 0.256700 | 0.174659 | 0.416013 | 0.256795 | 0.074069 |

Base-model outer top-decile overlap: 3062/4254 (71.98%); Jaccard 0.5622. Shared positives 640; Cat-only positives 103; XGB-only positives 71. Positive coverage of the union is descriptive: the union reviews more cases than a single top decile.

## Protocol and reproduction

Frozen CatBoost: 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced, seed 42, has_time=True. Frozen XGBoost: depth 4, 500 trees, learning rate 0.04, L2=10, min_child_weight=5, subsample=0.8, colsample_bytree=0.9, square-root class weighting, seed 42. All 27 original V3 features and native training-only category handling are unchanged.

Reuse verified saved predictions from the same three label-mature temporal folds: March 16–22, March 22–28 and March 28–April 2 (end exclusive). Fit sets contain 3,162/6,403/10,367 cases with labels mature strictly before evaluation starts. Evaluation windows contain 4,144/3,860/2,652 cases and never overlap. Original case IDs, labels, groups, 60-day maturity, column order, raw prefix source and cached prediction hashes are checked. Macro means do not pool incomparable raw score scales from different fitted folds.

No refit was necessary: both complete-original-training prediction sets already existed and their configurations, source hashes, IDs/labels/timestamps and overall AP were verified. No calibration or main-validation fitting occurred. Selection was persisted before loading main-validation score rows. Only the chosen blend was evaluated, along with the two frozen endpoints for reference and requested complementarity.

Run Python 3.12 with requirements-catboost.txt (this score-only code requires no PyTorch/XGBoost runtime): python -B -m src.models.ensemble_cat_xgb_v3 --stage inner, then --stage final. Required frozen input paths and SHA-256 values are recorded in the plan. Outputs refuse overwrite; rerun in a fresh output location/checkout. Research per-case output is under data/processed/v3_cat_xgb_ensemble/, which is Git-ignored.

The small January fit sets/March inner windows cannot reproduce later resource churn. Main validation covers June–August only; no September/October shift evaluation is claimed. Validation has been repeatedly reused and the historical test was inspected previously. These are exploratory point estimates, not independent confirmation, statistical significance or probability calibration. No commits/pushes or edits to existing artifacts, source data, feature builders, dashboards or Aslı's files.

## Interpretation and decision

The raw 50/50 blend had the highest mean inner AP, 0.154030 versus CatBoost's
0.143644 (+0.010386), but mean P@10 declined from 0.132676 to 0.130553 and
supported unseen AP declined from 0.090144 to 0.075957. Raw 25/75 improved mean
P@10 but still reduced supported unseen AP. The rank 75/25 blend improved AP in
all three folds, yet reduced mean P@10 to 0.128231 and unseen AP to 0.088986.
These are trade-offs, not evidence that the models contain no complementary
information. In particular, unseen support is only 35 positives in one usable
fold; small differences are not statistical proof of harm. The fixed guards
were not relaxed after seeing results.

Outer raw-score Pearson correlation is 0.811400; Spearman rank correlation is
0.764006. The models share 3,062 of 4,254 top-decile cases (71.98%). CatBoost
identifies 743 positives there, XGBoost 711: 640 shared, 103 CatBoost-only and
71 XGBoost-only. The union identifies 814 positives but reviews 5,446 cases
(12.80% of validation), so it is not an improvement at the same 10% review budget.
Overlap alone does not establish that a convex blend can prioritize those
exclusive positives within a fixed budget.

Retain the existing CatBoost reference for this comparison. **Stop additional
weight searches, calibrators or stacks of this same pair on these reused data.**
The study has not demonstrated an acceptable blend under its stated objectives;
it has not proven that every possible combination would fail. No interior
main-validation blend metrics were generated or used to choose another weight.

## Next substantive modeling direction

Prioritize richer **prediction-time-safe information**, rather than more mixing
of these two score vectors. At the unchanged event-2 decision point, a separate
feature experiment can test recorded amount changes/ratios between events 1/2
(with explicit zero handling) and same/different nonmissing actor, without
inferring roles from identifier strings. These are proposed derived features,
not measured improvements, and the current 27-feature schema was not changed.
Larger gains may require genuinely new event-time business context. Vendor,
organizational or purchasing attributes need verified as-of snapshots; current
retrospective trace values must not be admitted or backfilled merely because
they are available in the final log.

Variable prefix lengths could supply substantially more process history than
event 2, but they define a **different decision-time problem**. A separate event-k
benchmark (for example k=3 or 5) should anchor its 60-day outcome window at event k,
exclude interventions already observed by that point, apply label maturity, and
keep every prefix of a case in the same chronological/group partition. Report
the accuracy-versus-earliness trade-off and cohort eligibility differences.
Appending event-3/5 information while keeping the original event-2 target would
be future leakage, not a valid improvement. No such target/prefix modification
was made here. These information-expanding directions are more substantive next
experiments than further weight tuning; actual gains remain to be measured.

## Verification

**178 tests passed**, with four existing MLP/V1 pandas warnings. Independent
checks reproduced all 30 inner-fold metric sets, outer AP/ROC/top-k/resource
metrics, positive-case overlap, frozen ID/label ordering and original split hashes.
All recorded input hashes, the previous benchmark code/models and Aslı handoff
checksums remained unchanged. The selected output is exactly the original
CatBoost score vector. Zero new base fits; one selected endpoint evaluation;
zero interior blends evaluated on main validation. Evidence:
`v3_cat_xgb_ensemble_verification.json`.
