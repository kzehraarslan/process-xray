# V4 prediction-time relationship feature experiment

**Result:** no meaningful joint improvement. The training-selected 31-feature
V4 raises reused-validation AP by 0.003737 to 0.253270, but lowers ROC-AUC,
P@10, Recall@10 and unseen-resource AP. Retain V3; no alternative V4 was tested
after this result.

Unchanged event-2 prefix, 60-day target, original case IDs and labels. All 27 V3 features are preserved verbatim; only the following justified additions are considered.

## Feature definitions and feasibility

| Feature | Definition |
|---|---|
| ctxV4_resource_relation | same_known/different_known if both raw event resources are recorded; otherwise unobserved. Missing is null, whitespace-only/empty or literal NONE; do not treat two missing actors as same. |
| ctxV4_transition_resource_relation | Exact frozen activity transition + ' || ' + resource_relation; no actor identifiers or string-derived roles in the new category. |
| ctxV4_amount_delta | Raw recorded event-2 Cumulative net worth (EUR) minus event-1 value for the same item/case, in anonymized value units; not a loss/exposure estimate. |
| ctxV4_amount_relative_delta | (a2-a1)/(|a1|+|a2|), with zero if both values are zero. Bounded [-1,1], no arbitrary epsilon or denominator imputation. |

Raw sources are the event-level resource, Cumulative net worth (EUR), activity and event timestamp on orders 1/2. The builder checks timestamp availability, exact agreement with original V3 context values and frozen first/last/transition activity fields; later events and trace attributes are ignored.

[Official dataset semantics](https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/) document zero-preserving linear value anonymization. Within-case arithmetic and dimensionless relative differences compare recorded values in the same field. They do not imply actual monetary exposure, loss, balance, price variance or an accounting mismatch between potentially different activity meanings.

Training-only feasibility: resource states {'unobserved': 25964, 'different_known': 22877, 'same_known': 4567}; actor relation varies within 10 transitions. Missing patterns are deterministic in all 30 transitions, so standalone missingness flags were excluded. Amounts differ in 407/53,408 cases and agree in 53001; nonzero absolute differences range from 9 to 966,242 recorded anonymized units, rather than floating rounding noise.

No duplicate new columns or constants were admitted. Extra elapsed/time-gap copies, monotone copies of raw amount levels, duplicate user fields, actor-pair identifiers and retrospective vendor/company/document/item attributes were excluded. Inherited V2 columns, including existing redundant timing fields, remain unchanged.

## Training-only controlled ablations

| Representation | Features | Mean AP ± fold SD | Fold APs | Mean P@10 | Supported unseen AP* | AP fold wins | Joint guard |
|---|---:|---:|---|---:|---:|---:|---|
| V3 | 27 | 0.14364 ± 0.07862 | 0.0893/0.0868/0.2548 | 0.13268 | 0.09014 | reference | reference |
| V4-resource | 28 | 0.14142 ± 0.08090 | 0.0833/0.0851/0.2558 | 0.11825 | 0.09522 | 1 | False |
| V4-resource-transition | 29 | 0.14607 ± 0.09149 | 0.0870/0.0759/0.2753 | 0.12109 | 0.10516 | 1 | False |
| V4-amount | 29 | 0.14703 ± 0.08183 | 0.0904/0.0880/0.2627 | 0.12951 | 0.09263 | 3 | False |
| V4-all | 31 | 0.14763 ± 0.08411 | 0.0815/0.0951/0.2663 | 0.12373 | 0.07948 | 2 | False |

resource adds the three-state actor relation; resource-transition also adds its activity-transition interaction; amount adds the two recorded-value differences; all adds all four. Every ablation retains the original 27 features. V3 baseline scores were reused and reproduced, not refit.

*Only fold 1 meets >=200 cases and >=20 positive/negative unseen-resource support: 413 cases/35 positives. Other folds have 464/13 and 94/1; full group metrics are saved but not treated as reliable robustness evidence.

First consider V4 variants with higher macro AP, >=2/3 AP fold wins, no macro P@10 loss and no AP loss on supported unseen folds versus V3. Rank passing variants by mean AP, P@10, lower AP SD, fewer features, name. If none passes, freeze the same-ranked best V4 for one explicitly exploratory outer comparison; do not claim robustness or replace V3.

Chosen before main-validation access: **V4-all, 31 features**, joint guard passed: **False**.

## One selected main-validation evaluation

| Model | AP | ROC-AUC | P@5% | P@10% | Recall@10% | Seen resource-1 AP | Unseen resource-1 AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 | 0.249533 | 0.760405 | 0.256700 | 0.174659 | 0.416013 | 0.256795 | 0.074069 |
| V4 | 0.253270 | 0.751786 | 0.257170 | 0.168312 | 0.400896 | 0.262857 | 0.059552 |

V4 minus V3: average_precision +0.003737, roc_auc -0.008619, precision_top5 +0.000470, precision_top10 -0.006347, recall_top10 -0.015118.

Seen-resource AP changes from 0.256795 to 0.262857 (+0.006061), while unseen AP
falls from 0.074069 to 0.059552 (-0.014517). The small overall AP increase does
not establish better review-budget performance or generalization to new actors.
These are point estimates on historically reused validation, without an
independent performance claim.

Full-training fit: 25.2s on 53,408 original training cases. Exactly one selected V4 score vector on 42,532 validation cases; no alternate representation was tried on main validation. Scores are uncalibrated. Seen/unseen identities use the original raw training resources; missing is separate. Subgroup top-k is ceil(0.1×subgroup size) with stable descending scores. AP is sklearn average_precision_score.

## Protocol, limitations and reproduction

All fits use frozen CatBoost 1.2.10: 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced, seed 42, Plain boosting, CPU/thread_count=1, has_time=True. Native category statistics, numeric borders and class weights fit only on each chronological fit subset; no eval_set, early stopping or hyperparameter search. Pure per-case additions require no cross-case fitting.

Three original inner evaluation windows: March 16–22, March 22–28, March 28–April 2 (end exclusive). Expanding fit sets contain 3,162/6,403/10,367 cases, with labels mature strictly before evaluation starts. Evaluation sets contain 4,144/3,860/2,652 cases; case/group isolation and original hashes are checked. Main validation is June–August; there is no September-shift confirmation. Only 407 training cases have an observed amount change; many proposed relationships carry no information beyond raw V3 values, only a more direct inductive representation.

Reused validation and historically inspected prior test are not independent confirmation. New V4 relations are verified prefix-only, but inherited V2 trace-field caveats remain. No claim of monetary harm, causal mechanism, calibrated risk percentages or deployment readiness follows from point metric gains.

Run Python 3.12 with requirements-catboost.txt: python -B -m src.models.train_relations_v4 --stage inner, then --stage final. Training-only plan/selection, exact definitions, provenance/runtime/code hashes, per-fold metrics and new artifact metadata are saved. New private model/scores: data/processed/v4_relational_features/. Existing V2/V3 code/artifacts, reports, data, dashboard and Aslı handoff are unchanged. Outputs refuse overwrite; completed final-fit checkpoints can be reused without refitting. No commit or push.

## Technical assessment

All four additions are valid prediction-time relationships, but they reorganize
information already present in V3 rather than supply new business observations.
Actor relation alone reduced mean inner AP. Its explicit transition interaction
recovered some AP and improved supported unseen AP, but lost mean P@10. Amount-only
improved AP in all three inner folds, yet also lost mean P@10. The combination
had the highest mean AP (0.147633), narrowly ahead of amount-only (0.147027),
while failing both P@10 and supported-unseen guards. The documented fallback
therefore selected it for one **exploratory** comparison, not as a robust winner.
The amount-only variant was not subsequently tried on main validation.

No missingness-proxy duplicates, actor-string roles, retrospective attributes,
full-case outcomes, arbitrary extra feature groups or model retuning were added
to chase the final result. A worthwhile next information gain would require
verified event-time business context; re-expressing these same two-event values
has not solved the observed ranking/identity-generalization limitations here.

Twelve new inner fits took 41.7 seconds in total; the single full fit took
25.2 seconds. A transient initial Parquet read failed before any model fit;
the original source checksum/footer matched, a read retry succeeded, and no
source repair or rewriting occurred.

Final verification: **183 tests passed**, with four existing small-fixture MLP
and legacy V1 pandas warnings. All 12 new inner metric sets and the selected
outer AP/ROC/top-k/resource metrics reproduced from saved predictions. Both
partitions' original V3 values were checked exactly; frozen case-ID hashes,
labels, timestamps, model parameters and source/model/Aslı package checksums
matched. No existing tracked/staged diff. Evidence:
`v4_relational_features_verification.json`.
