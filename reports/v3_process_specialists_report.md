# V3 process-aware CatBoost specialists

**Decision: do not replace the global model.** The training-selected 75% global /
25% specialist mixture raises validation AP by only 0.000288, while P@10 and
Recall@10 decline. The Invoice specialist has a measured same-cohort AP advantage;
the Goods Receipt specialist does not. Stop this process-aware experiment without
trying new weights, invoice-only routing or additional specialist variants.

Exact event-2 prediction task, 60-day target, original 27 features, frozen configuration and partitions. No held-out labels, future attributes, hyperparameter search or changes to existing artifacts.

## Actual cohorts and support

| Cohort / observed transition | Training cases | Training positives | Prevalence |
|---|---:|---:|---:|
| invoice: Create Purchase Order Item -> Vendor creates invoice | 24,196 | 1,257 | 0.05195 |
| goods_receipt: Create Purchase Order Item -> Record Goods Receipt | 15,632 | 591 | 0.03781 |

Both full cohorts support specialists. The earliest inner Goods Receipt fit has 517 cases and only 18 positives, so that specialist was skipped and global scores retained. Invoice inner fits have 43/99/191 positives; later Goods Receipt fits have 52/109. Minimum support was fixed at 200 cases, 20 positives and 20 negatives. Counts/positives for every fit/evaluation are saved.

## Score comparability

s = alpha*p/(1-p+alpha*p), alpha=(global_fit_neg/global_fit_pos)/(specialist_fit_neg/specialist_fit_pos). Correct specialist weighted-loss odds to the frozen global Balanced-weight reference; fit counts only. Global scores/fallback unchanged.

Removes the known class-weight scale difference under ideal weighted logloss; not empirical probability calibration. Finite-tree shrinkage, in-sample CTR behavior and temporal shift can still cause calibration error. Global ranking metrics below test this fixed normalization, not alternative calibrators.

The formula follows weighted-logloss optimal odds: weighted odds = class-weight ratio × unweighted odds. Thus the training-derived ratio change removes the known specialist/global weighting discrepancy before routing/blending. Global scores are unchanged; specialists remain uncalibrated. No outcome-derived calibration or quantile fit on evaluated cohorts was performed. No claim of reliable probability calibration is made.

## Training-only strategy selection

| Strategy | Mean AP | Fold APs | Mean P@10 | Supported unseen AP* | AP fold wins | Joint guard |
|---|---:|---|---:|---:|---:|---|
| global | 0.14364 | 0.08930/0.08681/0.25482 | 0.13268 | 0.09014 | reference | reference |
| specialist_routing | 0.13987 | 0.09282/0.08080/0.24597 | 0.13088 | 0.09534 | 1 | False |
| conservative | 0.14592 | 0.09185/0.08833/0.25759 | 0.13667 | 0.09063 | 3 | True |

Global only; normalized specialist routing on the two supported cohorts with global fallback elsewhere; and fixed 75% global + 25% normalized specialist on those cohorts. No other mixture weights or routing gates were tested.

*Only the first inner unseen-resource subgroup has adequate metric support (413 cases/35 positives); others have 464/13 and 94/1. These are weak robustness evidence, not replicated generalization confirmation.

Among process-aware variants, prefer higher mean AP, >=2 AP fold wins, no mean P@10 loss and no supported unseen AP loss vs global. Rank passing variants by macro AP, P@10, lower AP SD, lower specialist share. If none passes, freeze the same-ranked best process-aware variant for ONE explicitly exploratory outer comparison; do not promote it as robust.

Pre-outer choice: **conservative**, specialist share 25%; joint guard passed: **True**.

## One chosen main-validation evaluation

| Strategy | AP | ROC-AUC | P@5% | P@10% | Recall@10% | Seen resource-1 AP | Unseen resource-1 AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| global | 0.249533 | 0.760405 | 0.256700 | 0.174659 | 0.416013 | 0.256795 | 0.074069 |
| selected | 0.249822 | 0.760715 | 0.256700 | 0.172543 | 0.410974 | 0.257284 | 0.075597 |

| Cohort: same validation cases | Cases / positives | Prevalence | Global AP | Specialist AP | Selected AP |
|---|---:|---:|---:|---:|---:|
| invoice | 19,189 / 932 | 0.048569 | 0.251549 | 0.268514 | 0.252700 |
| goods_receipt | 14,531 / 389 | 0.026770 | 0.111292 | 0.108923 | 0.114822 |

Specialist-only cohort AP measures the same raw/normalized within-cohort ordering; selected AP includes the fixed mixture if chosen. Raw/normalized component metrics are descriptive on the already scored component cases, not an additional overall main-validation strategy search. All per-cohort scores/prevalence and resource subgroup counts are in JSON. Missing resources are separate; seen/unseen uses the entire original global training resource vocabulary consistently.

Other transitions retain **exactly the original global scores**: 13,580 training
cases/987 positives and 8,812 validation cases/465 positives (validation prevalence
0.052769, AP 0.340584 for both global and selected). No cohort-specific fallback
thresholds or learned routing gates were introduced.

## Interpretation and concrete recommendation

The selected mixture improved AP in all three inner folds, from mean 0.143644
to 0.145920, and mean P@10 from 0.132676 to 0.136668. Supported unseen AP rose
from 0.090144 to 0.090626, but this uses only 35 positives in one fold. Direct
specialist routing had lower mean AP (0.139865) and mean P@10 (0.130877), so it
was not selected for the main-validation strategy comparison.

On main validation, overall AP changes 0.249533→0.249822 (+0.000288), ROC-AUC
0.760405→0.760715 (+0.000310), P@5 remains 0.256700, P@10 declines
0.174659→0.172543, and Recall@10 declines 0.416013→0.410974. At the same
4,254-case review budget, positives found fall from 743 to 734. Seen-resource AP
changes 0.256795→0.257284 and unseen AP 0.074069→0.075597; unseen P@10 nevertheless
declines 0.066489→0.061170. These tiny AP increases are not a meaningful overall
ranking/robustness improvement and are not statistical significance evidence.

The Invoice specialist improves same-case AP by 0.016965 (0.251549→0.268514).
The Goods Receipt specialist declines by 0.002368 (0.111292→0.108923), although
its conservative mixture improves cohort AP to 0.114822. Separate models therefore
do not uniformly beat a global model on the same cases. Invoice specialist AP
was worse in two of three inner folds yet better on main validation; Goods
Receipt AP improved in both supported inner fits yet declined on main validation.
The direction of cohort gains did not transfer consistently over time. Correcting
known class-weight differences removes one cross-cohort scale confound, but does
not establish probability calibration or remove temporal prior shifts.

Keep V3 as the reference. Record the Invoice finding without retrospectively
switching to invoice-only routing or increasing its mixture weight after viewing
validation. Seven new specialist fits were run (five inner, two full); frozen
global predictions were reused. No extra variants are warranted by this result.
More substantive progress would require additional verified prediction-time
information or independently reserved temporal evidence, rather than further
splitting/reweighting these same 27 features on this reused validation set.

## Reproduction and limits

Python 3.12 + requirements-catboost.txt: python -B -m src.models.process_specialists_v3 --stage inner, then --stage final. Frozen CatBoost 1.2.10 uses 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced, seed 42, has_time=True, Plain boosting, CPU/thread_count=1. Every specialist retains all 27 original features, including cohort-constant columns; class weights/normalizer use that fit's counts only. No eval_set or early stopping.

Original chronological inner folds are reused: March 16–22, March 22–28, March 28–April 2, end exclusive. All fit labels mature strictly before evaluation starts; cases/groups are isolated. Global baseline scores were reused with exact ID/label and AP checks. Only supported specialist fits are new. Full specialist fits complete before main validation is loaded; only the chosen overall strategy is evaluated. No nested label calibrator is fitted because earlier mature calibration support is scarce; analytical training-count scaling avoids using later inner-fold labels before maturity.

Native categorical processing and all 27 inputs remain prediction-time-safe under existing V3 provenance checks; inherited V2 trace-field caveats are unchanged. Small specialist fits can overfit; normalization is not a guarantee against distribution drift. Main validation is June–August and does not establish September-shift generalization. Validation has been repeatedly reused and historical test inspected previously; these results are not independent confirmation.

New private models, metadata and score tables: data/processed/v3_process_specialists/. Source/split/config/code hashes, support decisions, per-fold metrics, class weights and timings are recorded in plan/selection/results JSON. Existing V2/V3/V4 code, models, datasets, dashboard and Aslı handoff are preserved. Outputs refuse overwrite; completed specialist checkpoints can be resumed without retraining. No commit or push.

## Final checks

188 tests passed, with four existing warnings. Independent checks reproduced the saved model scores, routing normalization, frozen partition alignment and exact global fallback. Complete per-transition measurements are in v3_process_specialists_transition_metrics.json; verification status is in v3_process_specialists_verification.json. Final read-only Git status inspection did not complete; no staging, commit or push commands were executed.
