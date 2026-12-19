# V3 CatBoost: bounded training-only temporal optimization

Selection used original training data only. Existing validation is historically reused and is not independent confirmation. No held-out test labels were read.

## Inner folds

| Evaluation window (UTC; end exclusive) | Fit cases / positives | Evaluation cases / positives |
|---|---:|---:|
| 2018-03-16 to 2018-03-22 | 3,162 / 137 | 4,144 / 214 |
| 2018-03-22 to 2018-03-28 | 6,403 / 267 | 3,860 / 170 |
| 2018-03-28 to 2018-04-02 | 10,367 / 467 | 2,652 / 136 |

Expanding fit sets require label_available_time strictly before evaluation start. Evaluation windows are disjoint and stay within the original training cases; every label uses the existing 60-day maturity. Cases/groups do not overlap between fit and evaluation. Early folds are infeasible because almost all eligible training cases start in January 2018; even these folds train on substantially fewer cases than the final fit.

## Eight configurations, three folds each

| Configuration | Depth / iterations / learning rate / L2 / weights | Mean AP ± fold SD | Fold APs | Mean P@10 | Mean unseen resource-1 AP* | Fit seconds |
|---|---|---:|---|---:|---:|---:|
| baseline | 6 / 300 / 0.05 / 3.0 / Balanced | 0.1436 ± 0.0786 | 0.0893 / 0.0868 / 0.2548 | 0.1327 | 0.0901 | 8.9 |
| shallow_regularized | 4 / 500 / 0.03 / 10.0 / Balanced | 0.1527 ± 0.0747 | 0.0998 / 0.0999 / 0.2583 | 0.1271 | 0.1697 | 9.2 |
| medium_strong_l2 | 5 / 500 / 0.03 / 30.0 / Balanced | 0.1541 ± 0.0810 | 0.0981 / 0.0955 / 0.2687 | 0.1266 | 0.1171 | 11.5 |
| regularized_balanced | 6 / 400 / 0.04 / 10.0 / Balanced | 0.1511 ± 0.0881 | 0.0915 / 0.0861 / 0.2756 | 0.1296 | 0.0913 | 11.5 |
| regularized_sqrt_balanced | 6 / 400 / 0.04 / 10.0 / SqrtBalanced | 0.1487 ± 0.0808 | 0.0884 / 0.0947 / 0.2630 | 0.1232 | 0.1027 | 11.5 |
| regularized_unweighted | 6 / 400 / 0.04 / 10.0 / None | 0.1563 ± 0.0768 | 0.0983 / 0.1059 / 0.2649 | 0.1326 | 0.1509 | 11.4 |
| identity_mask_20 | 6 / 400 / 0.04 / 10.0 / None | 0.1524 ± 0.0712 | 0.0935 / 0.1111 / 0.2525 | 0.1393 | 0.1772 | 11.2 |
| identity_mask_40 | 6 / 400 / 0.04 / 10.0 / None | 0.1524 ± 0.0730 | 0.0881 / 0.1145 / 0.2545 | 0.1401 | 0.1923 | 11.3 |

*Macro mean across folds with >=200 cases, >=20 positives and >=20 negatives. Seen/unseen groups use original, unmasked fit identities; missing/blank/NONE is separate. Complete per-fold resource-1/resource-2 counts, metrics, masking rates and fitted class weights are in the results JSON. Top-k is ceil(fraction × subgroup size), with stable descending score order; AP is sklearn average_precision_score.

Settings 4–6 compare Balanced, SqrtBalanced and no weighting at identical tree parameters. Six fixed settings include the original baseline. The two masking variants use the phase-1 mean-AP winner and mask 20%/40% of whole nonmissing identities by seeded SHA-256, consistently across both resource columns; training rows only. No actor roles are inferred and evaluation values are untouched. Category-uniform masking can produce very different row masking rates when identities are concentrated; actual rates are recorded.

[CatBoost has_time documentation](https://catboost.ai/docs/en/references/training-parameters/common#has_time) confirms that input order is used instead of random permutations in categorical conversion/tree construction. All fits preserve stable prediction_time/case_id ordering, use native categories and fit numeric borders only on fit rows. No eval_set, early stopping, or validation-fitted transforms. This ordering does not implement delayed-label online CTRs: all fit labels are available before each held-out fold begins. All settings retain Plain boosting, seed 42, CPU/thread_count=1 and other frozen baseline parameters.

## Frozen choice and one outer evaluation

Require higher mean AP than baseline, AP wins in >=2/3 folds, >=2 stable unseen-resource1 folds and no drop in their mean AP. Eligible candidates ranked by mean AP, P@10, lower AP std, name. No eligible result => retain baseline, skip outer evaluation.

Chosen solely before outer access: **None**. Phase-2 base: regularized_unweighted. The selection JSON was saved before loading outer validation features or labels.

No configuration passed the prespecified ranking/robustness gate. Retain the baseline; no final model was trained and no new outer evaluation was performed.

## Limits and reproduction

Inner folds span only March and use small January fit sets, so they cannot reproduce the later resource churn or September process shift. Macro-fold uncertainty is not a statistical confidence interval. Single-seed selection across eight configurations can still overfit the original training partition. Resource-identity masking models generic identity absence, not a validated mechanism for real staff turnover; missingness still encodes activity patterns. Existing event-1/event-2 provenance and inherited V2 field limitations are unchanged. The prior test was inspected historically; neither it nor reused validation is fresh independent confirmation.

No deployed model, existing V2/V3 artifact, feature builder, dashboard integration or Aslı handoff file was modified. Candidate models and per-case predictions, if present, are new Git-ignored research files under data/processed/v3_catboost_optimization/. No commit or push.

Code: src/models/optimize_catboost_v3.py; environment: Python 3.12 plus requirements-catboost.txt (CatBoost 1.2.10). Run python -B -m src.models.optimize_catboost_v3 in a checkout with no existing optimization outputs; existing outputs are never overwritten. The saved plan, selection and results JSON files preserve fixed settings, folds, original case-ID hashes, input hashes, per-fold measurements and the frozen pre-outer selection.
