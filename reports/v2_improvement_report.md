# V2 diagnostic-led improvement study

Validation-only exploratory results: 53,408 training cases (2,835 positives, 5.308%) and 42,532 validation cases (1,786 positives, 4.199%). Every model uses identical chronologically ordered cases. Seed 42; one CPU thread. Existing model artifacts and the 23-feature source table were not modified.

## Comparison

PR-AUC is sklearn average precision. P5/P10 use ceil(5%/10% of cases), stable descending score order; R10 divides top-decile positives by all validation positives. P/R use the existing 0.5 reporting threshold. Scores are uncalibrated. Prevalence is 0.041992 in every row. Fit time includes fitted preprocessing/native categorical processing, excluding data loading and evaluation.

| Model | Features | PR-AUC | ROC-AUC | P5 | P10 | R10 | P@0.5 | R@0.5 | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 23 | 0.1243 | 0.6888 | 0.1711 | 0.1457 | 0.3471 | 0.0860 | 0.5263 | 0.41 |
| Random Forest | 23 | 0.1657 | 0.7079 | 0.2177 | 0.1497 | 0.3567 | 0.1310 | 0.4009 | 6.59 |
| MLP-A | 23 | 0.1682 | 0.6914 | 0.2167 | 0.1403 | 0.3343 | 0.0881 | 0.4927 | 12.76 |
| MLP-B | 23 | 0.1593 | 0.6439 | 0.2045 | 0.1354 | 0.3225 | 0.0883 | 0.4295 | 19.74 |
| CatBoost-balanced | 23 | 0.1581 | 0.7058 | 0.2205 | 0.1495 | 0.3561 | 0.0964 | 0.5118 | 14.80 |
| CatBoost-unweighted | 23 | 0.1436 | 0.7022 | 0.2144 | 0.1542 | 0.3673 | 0.2700 | 0.0151 | 14.38 |
| RF-no-transition | 22 | 0.1627 | 0.7009 | 0.2017 | 0.1502 | 0.3578 | 0.1377 | 0.3751 | 3.59 |
| RF-no-activity-identities | 20 | 0.1233 | 0.6910 | 0.1772 | 0.1331 | 0.3169 | 0.1348 | 0.3085 | 3.31 |
| RF-no-calendar | 21 | 0.1437 | 0.6954 | 0.1942 | 0.1453 | 0.3460 | 0.1198 | 0.4143 | 6.15 |

All five baseline PR-AUC values reproduce their saved experiment results exactly. RF fits use separate training-only imputation/encoding/scaling pipelines, with the original 150 trees, depth 18, leaf size 5, balanced_subsample weights. MLPs retain the saved architectures/configurations and balanced training-sample weights; MLP-B again reaches its 200-epoch cap. CatBoost uses 300 trees, depth 6, learning rate 0.05, L2=3, seed 42, native categoricals, chronological has_time=True, no eval_set or early stopping. Balanced/unweighted is the only CatBoost difference.

## Evidence and bottlenecks

- Low prevalence and changing conditional rates: overall positives decrease from 5.308% to 4.199%. PO -> invoice has 932/19,189 positives (4.857%), 2,897 FP and 546 FN. PO -> goods receipt has 389/14,531 positives (2.677%), 948 FP and 313 FN. Together these two transitions account for 81.0% of RF false positives and 80.3% of false negatives. Their large sizes explain much of the error count; cohort error rates, not counts alone, are saved in the JSON.
- Flow drift: invoice-after-GR prevalence falls from 7.01% (3,436 training cases) to 4.014% (2,591 validation cases); validation has 477 FP/45 FN and FPR 19.18%. Invoice-before-GR dominates validation (37,060 cases, prevalence 4.269%, 4,155 FP/958 FN). Small two-way-match cohorts are too small for robust conclusions.
- Monthly validation errors: June 21,615 cases, prevalence 3.997%, FP/FN 2,443/526; July 20,203, 4.445%, 2,243/526; August 714, 3.361%, 63/18. August is a small maturity-boundary fragment, not a complete month. Training errors are in-sample and are not generalization estimates. Full training/validation cohort tables are in the JSON.
- Potential scheduling shortcut: hour total variation is 0.4945, vs transition 0.0525, flow 0.0145, spend area 0.0366 and weekday 0.0236. Training peaks at hour 22 (42.09%); validation peaks at hour 21 (46.69%). This is consistent with scheduling/timezone effects, but cause is not established. Elapsed-time quantile PSI is 0.052. Quantile bins collapse for sparse integer-count features, so their zero PSI values are uninformative and must not be read as proof of stability.
- Representation redundancy: mean/max step seconds each equal elapsed seconds in every training case; together their three RF impurity importances sum to 37.47%. Impurity importance is biased and is not a causal measure. At two events, first/last/transition and repetition/count features also encode overlapping information. All features being prefix-safe does not make them independent signals.
- The existing top-ten activity vocabulary was derived from the full eligible cohort (without labels). This is a transductive preprocessing concern; retain the established baseline here, and freeze any future vocabulary on training data only.

## Controlled interventions

- A1: remove only last2_transition. PR-AUC decreases 0.1657 -> 0.1627. P10 improves by two positives in the same 4,254-case review budget. This is a small ranking-budget tradeoff, not primary-metric improvement.
- A2: additionally remove first_activity and last_activity. PR-AUC falls to 0.1233. Activity identities retain substantial signal; counts remain possible proxies, so this is not a complete removal of all activity information.
- B: remove CatBoost balancing. PR-AUC falls 0.1581 -> 0.1436. P10 increases 0.1495 -> 0.1542 (20 more positives in the top 4,254); R10 increases 0.3561 -> 0.3673. Its threshold precision rises to 0.2700 but recall collapses to 0.0151. Neither threshold precision nor the queue-budget gain establishes a PR-AUC improvement.
- C: remove prediction hour and weekday as a calendar group, selected from the preceding drift diagnostic. RF PR-AUC falls to 0.1437. Distribution shift alone does not justify deleting those useful features.
No tested intervention improves the primary metric. MLP-A remains the strongest observed validation PR-AUC, without evidence of statistically significant superiority.

## Post-September temporal backtest and scientific limits

With the unchanged Jan 17, 2019 00:00 UTC observation cutoff and 60-day maturity, the latest mature prediction is Nov 18, 2018 00:00 UTC. A chronological October-to-mid-November backtest is mathematically feasible with training labels restricted to availability before the training origin. However, all eligible post-September cases are already in the Oct 1-starting held-out partition. Repeated prior inspection means that partition is not fresh confirmation, and this study does not load its labels for diagnosis or selection. Later predictions cannot mature under the current cutoff. September-only checks would not evaluate post-September behavior. Fresh post-shift confirmation needs newly observed later cases and a later observation snapshot, retaining the 60-day target rule.

Repeated validation-driven experimentation also creates winner selection bias. These are descriptive, single-seed, validation-only comparisons, not deployment/test performance claims. No threshold search or hyperparameter grid was run; the fixed 0.5 reporting cutoff cannot change PR-AUC.

## Three most promising next improvements

1. Add prediction-time context at the same second-event decision point: vendor/company/document/item type and verified prefix-time amounts if available. Fit category vocabulary/any encodings on training only; exclude case-completion flags and future aggregates. This targets weak within-transition discrimination without changing the target.
2. Test a compact, robust temporal representation in one prospective experiment: deduplicate the three duration copies and investigate timezone/batch-scheduling effects before encoding hour. Retain activity identities, which these ablations show are useful. This is a hypothesis, not a validated gain.
3. Define the operational review budget before selection. If top-decile retrieval is the objective, unweighted CatBoost merits a preregistered comparison; if PR-AUC remains primary, retain the current best validation configuration. Confirm on a newly collected mature temporal cohort, with paired/time-block uncertainty estimates and document-level grouping checks, before making final performance claims.

## Reproduction and verification

Install requirements-catboost.txt and run `python -B -m src.models.improve_v2 --output <new-report.json>`. The output is created exclusively; no model binary is written. The raw result file includes all 23 feature names, dropped groups, configuration, ID hashes, distribution diagnostics and cohort error counts. Full pytest suite run once after implementation: 129 passed, four pre-existing warnings. Existing earlier experiment files remain intact.
