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

Only the first fold qualifies for this supported-unseen column: unseen resource-1
cohorts contain 413/35, 464/13 and 94/1 cases/positives respectively. It is a
single-fold diagnostic, not a three-fold robustness estimate. The unweighted
candidate's unseen APs were 0.1509 / 0.2192 / 0.5000 versus baseline
0.0901 / 0.2015 / 0.0182; the last figure is based on just one positive.

Settings 4–6 compare Balanced, SqrtBalanced and no weighting at identical tree parameters. Six fixed settings include the original baseline. The two masking variants use the phase-1 mean-AP winner and mask 20%/40% of whole nonmissing identities by seeded SHA-256, consistently across both resource columns; training rows only. No actor roles are inferred and evaluation values are untouched. Category-uniform masking can produce very different row masking rates when identities are concentrated; actual rates are recorded.

[CatBoost has_time documentation](https://catboost.ai/docs/en/references/training-parameters/common#has_time) confirms that input order is used instead of random permutations in categorical conversion/tree construction. All fits preserve stable prediction_time/case_id ordering, use native categories and fit numeric borders only on fit rows. No eval_set, early stopping, or validation-fitted transforms. This ordering does not implement delayed-label online CTRs: all fit labels are available before each held-out fold begins. All settings retain Plain boosting, seed 42, CPU/thread_count=1 and other frozen baseline parameters.

## Frozen choice and one outer evaluation

Higher mean AP, >=2/3 fold AP wins and no resource1-unseen AP decrease in any inner fold; rank by mean AP, P@10, lower AP SD, name. Low-support unseen folds are exploratory, not evidence of robust generalization.

Chosen solely before outer access: **regularized_unweighted**. Phase-2 base: regularized_unweighted. The selection JSON was saved before loading outer validation features or labels.

**Protocol deviation documented before outer access:** the original unseen-support gate required two stable folds, but the original three unseen subgroups contained only 35, 13 and 1 positives. All configurations were rejected on support alone. The original plan, measurements and rejection remain unchanged. A separate pre-outer addendum permits the highest mean-AP candidate with >=2 fold wins and no AP loss in any of the three natural unseen subgroups; low-support subgroup estimates remain explicitly exploratory. This is an adaptive training-only selection rule, not a fully prespecified robustness validation. No new hyperparameter configurations were added.

| Cohort | Cases / positives | Baseline AP | Candidate AP | Delta AP | Baseline P@10 | Candidate P@10 |
|---|---:|---:|---:|---:|---:|---:|
| overall | 42,532 / 1,786 | 0.2495 | 0.2553 | +0.0058 | 0.1747 | 0.1695 |
| resource1_seen | 38,154 / 1,656 | 0.2568 | 0.2640 | +0.0072 | 0.1816 | 0.1758 |
| resource1_unseen | 3,760 / 95 | 0.0741 | 0.0632 | -0.0109 | 0.0665 | 0.0771 |
| resource1_missing | 618 / 35 | 0.4377 | 0.4797 | +0.0420 | 0.3387 | 0.3548 |
| transition: Create Purchase Order Item -> Vendor creates invoice | 19,189 / 932 | 0.2515 | 0.2826 | +0.0310 | 0.1892 | 0.1756 |
| transition: Create Purchase Order Item -> Record Goods Receipt | 14,531 / 389 | 0.1113 | 0.1067 | -0.0045 | 0.0942 | 0.0963 |
| transition: Create Purchase Order Item -> Receive Order Confirmation | 5,394 / 204 | 0.1077 | 0.1182 | +0.0105 | 0.1278 | 0.1111 |
| transition: Create Purchase Order Item -> Delete Purchase Order Item | 1,189 / 8 | 0.0116 | 0.0111 | -0.0004 | 0.0084 | 0.0084 |
| transition: Vendor creates invoice -> Create Purchase Order Item | 583 / 21 | 0.2010 | 0.2271 | +0.0261 | 0.2203 | 0.2373 |
| transition: Create Purchase Order Item -> Record Service Entry Sheet | 371 / 5 | 0.2609 | 0.2478 | -0.0131 | 0.0789 | 0.0789 |
| transition: Create Purchase Requisition Item -> Create Purchase Order Item | 367 / 66 | 0.4169 | 0.4447 | +0.0277 | 0.4324 | 0.4865 |
| transition: Create Purchase Order Item -> Vendor creates debit memo | 252 / 113 | 0.6384 | 0.6014 | -0.0370 | 0.4615 | 0.5000 |
| transition: SRM: Created -> SRM: Complete | 209 / 6 | 0.1007 | 0.0957 | -0.0050 | 0.0952 | 0.0952 |
| month: 2018-06 | 21,615 / 864 | 0.2254 | 0.1926 | -0.0329 | 0.1605 | 0.1489 |
| month: 2018-07 | 20,203 / 898 | 0.3156 | 0.3172 | +0.0016 | 0.1925 | 0.1950 |
| month: 2018-08 | 714 / 24 | 0.0727 | 0.1570 | +0.0842 | 0.0556 | 0.0833 |

| Overall validation metric | Saved baseline | Frozen candidate |
|---|---:|---:|
| average_precision | 0.249533 | 0.255326 |
| roc_auc | 0.760405 | 0.751628 |
| precision_top5 | 0.256700 | 0.259050 |
| precision_top10 | 0.174659 | 0.169488 |
| recall_top10 | 0.416013 | 0.403695 |

Final training: exact fit timer unavailable after a post-fit index-check exception; the original fitted model was resumed without retraining (see fit_metadata in JSON), on all 53,408 original training cases. Exactly one candidate predict_proba call on the unchanged 42,532 validation cases. Saved baseline scores reproduce all original ranking metrics within 1e-12; baseline was not refit. Subgroup rankings are computed within each subgroup. Cohorts with fewer than 200 cases or 20 positives/negatives are flagged unstable in JSON. Rare transitions <100 cases are not displayed. No threshold or parameter was changed after outer access.

The candidate does not improve both overall and unseen-resource-1 AP on the reused validation set. Do not replace the V3 baseline on this evidence; report the ranking/robustness trade-off rather than selecting another configuration using outer results.

The overall AP gain is +0.005792, accompanied by lower ROC-AUC, P@10 and Recall@10.
Seen resource-1 AP improves by +0.007196 while unseen AP declines by -0.010894.
Invoice-transition AP improves but goods-receipt AP declines, and June AP drops
by -0.032888. Hence this is not a broadly distributed improvement. Masking improved
inner P@10 (0.1393/0.1401 versus baseline 0.1327), but had lower mean AP than the
unmasked winner and was not tried on outer validation. No alternative will be
chosen from these outer results. All model scores remain uncalibrated.

The eight configurations took 86.4 seconds of summed inner fit/masking time
(24 fits). The one final fit's exact timer was lost at the post-fit reader-index
assertion. Selection-file creation to model-file completion was 27.4 seconds,
including data loading/preparation; this is not reported as isolated fit time.
The already fitted model was resumed, with identical artifact SHA-256 and frozen
configuration. Only incidental DataFrame indexes were ignored; case order,
features, labels and values were still checked exactly before the sole validation
prediction call. No fit or evaluation was repeated to recover timing.

## Limits and reproduction

Inner folds span only March and use small January fit sets, so they cannot reproduce the later resource churn or September process shift. Macro-fold uncertainty is not a statistical confidence interval. Single-seed selection across eight configurations can still overfit the original training partition. Resource-identity masking models generic identity absence, not a validated mechanism for real staff turnover; missingness still encodes activity patterns. Existing event-1/event-2 provenance and inherited V2 field limitations are unchanged. The prior test was inspected historically; neither it nor reused validation is fresh independent confirmation.

The unchanged outer validation contains June, July and August predictions only.
It has no September/October cohort under the strict 60-day label-maturity rules.
Neither these inner folds nor this outer comparison can establish performance
through the known September process shift. Further robustness claims require
new, independently reserved, label-mature temporal data; this run did not reuse
held-out test labels to fill that gap.

No deployed model, existing V2/V3 artifact, feature builder, dashboard integration or Aslı handoff file was modified. Candidate models and per-case predictions, if present, are new Git-ignored research files under data/processed/v3_catboost_optimization/. No commit or push.

Code: src/models/optimize_catboost_v3.py; environment: Python 3.12 plus requirements-catboost.txt (CatBoost 1.2.10). Run python -B -m src.models.optimize_catboost_v3 in a checkout with no existing optimization outputs; existing outputs are never overwritten. The saved plan, selection and results JSON files preserve fixed settings, folds, original case-ID hashes, input hashes, per-fold measurements and the frozen pre-outer selection.

To reproduce the complete two-stage workflow in a fresh output location/checkout:

```sh
python -B -m src.models.optimize_catboost_v3
python -B -m src.models.evaluate_optimized_catboost_v3
```

The second command records the training-only support addendum before fitting the
candidate and performing the one outer comparison. The first command's original
strict-gate rejection, plan, selection and results were retained unchanged. This
run's initial implementation and pre-index-fix implementation snapshots, plus a
hashed resume checkpoint, are stored in the new ignored experiment directory.
`--resume-fitted-candidate` is only for the documented pre-prediction checkpoint;
it refuses to overwrite completed result/prediction files. No third command or
post-validation parameter selection is part of the protocol.

Final verification: **164 tests passed**, with four existing warnings (small-test
MLP batch-size clipping and legacy V1 pandas deprecations). All 24 inner AP values
and the paired outer AP/ROC-AUC were independently recomputed from saved predictions.
The fitted model's 27-feature schema, class-weight setting, parameters, artifact
hash, frozen validation IDs/labels/order, original protected files and Aslı handoff
checksums passed. See `v3_catboost_optimization_verification.json`.
