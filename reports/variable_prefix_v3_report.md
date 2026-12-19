# K=2/3/5 variable-prefix CatBoost experiment

No completed variable-prefix experiment was present locally. This bounded run uses the frozen CatBoost family/configuration and four-event union, with each 60-day window anchored at event K. Original data/models/integration are unchanged.

## Eligibility and scope

Counts below are within the original 95,940 frozen research cases (53,408 train, 42,532 validation), not the entire 209,085-case V2 table. Original test and maturity-gap IDs were not relabeled. Original partition membership is immutable; delayed cases violating their own maturity/calendar boundary are excluded, never moved into another split.

| K | Eligible train | Train positives / prevalence | Eligible validation | Validation positives / prevalence |
|---|---:|---:|---:|---:|
| 2 | 53,408 | 2,835 / 5.3082% | 42,532 | 1,786 / 4.1992% |
| 3 | 45,312 | 1,726 / 3.8091% | 36,044 | 1,047 / 2.9048% |
| 5 | 23,162 | 743 / 3.2078% | 12,537 | 364 / 2.9034% |

Exclude not-yet-reached prefixes, any target already observed by K, prefix timestamps later than the prediction point, incomplete windows, original-calendar violations and ambiguous future-target timestamps. Sequential exclusions are in JSON. K2 features/labels/case ordering reproduce the original V3 exactly, and its existing native model scores are reused.

## Native and common-case validation comparisons

| Comparison / K | Cases | Prevalence | AP | P@10% | Recall@10% | Lift@10% |
|---|---:|---:|---:|---:|---:|---:|
| Native eligible cohorts / 2 | 42,532 | 4.1992% | 0.249533 | 0.174659 | 0.416013 | 4.159 |
| Native eligible cohorts / 3 | 36,044 | 2.9048% | 0.239649 | 0.140361 | 0.483286 | 4.832 |
| Native eligible cohorts / 5 | 12,537 | 2.9034% | 0.421056 | 0.211324 | 0.728022 | 7.278 |
| Common eval IDs; native train cohorts / 2 | 12,537 | 2.2254% | 0.131258 | 0.085327 | 0.383513 | 3.834 |
| Common eval IDs; native train cohorts / 3 | 12,537 | 2.3371% | 0.286253 | 0.126794 | 0.542662 | 5.425 |
| Common eval IDs; native train cohorts / 5 | 12,537 | 2.9034% | 0.421056 | 0.211324 | 0.728022 | 7.278 |
| Common train AND eval IDs / 2 | 12,537 | 2.2254% | 0.124372 | 0.083732 | 0.376344 | 3.763 |
| Common train AND eval IDs / 3 | 12,537 | 2.3371% | 0.277066 | 0.122010 | 0.522184 | 5.221 |
| Common train AND eval IDs / 5 | 12,537 | 2.9034% | 0.421056 | 0.211324 | 0.728022 | 7.278 |

Matched populations: 23,162 training and 12,537 validation cases for EVERY K. Native cohorts differ. The final matched control also holds training case membership fixed; K2 is refit there solely for this control, not to replace/retrain deployment. Case ordering for common evaluation is canonical K2 order; each model fits in its own prediction-time order.

## Additional prediction delay

| K | Native validation median extra days | Common validation median extra days | Common zero-clock-delay share | Changed labels on common cases vs K2 |
|---|---:|---:|---:|---:|
| 2 | 0.000000 | 0.000000 | 100.00% | 0 |
| 3 | 1.409722 | 1.446528 | 9.74% | 14 |
| 5 | 13.060417 | 13.060417 | 6.05% | 85 |

Delay is tK minus the same case's original t2, not age from case start. Quartiles/hours are in JSON. Identical timestamps can yield extra events with zero wall-clock delay. Later anchors change which future 60-day events count: common case IDs do NOT make labels identical. Common cases are retrospectively selected survivors with no target through K5 and complete later windows, so they do not represent every operational K2 case.

## Training-only temporal stability

| K2 landmark window | Common fit / eval cases | K | Fit / eval positives | AP | P@10% | Eval unstable |
|---|---:|---:|---:|---:|---:|---|
| 2018-03-16 to 2018-03-22 | 592 / 954 | 2 | 20 / 57 | 0.07090 | 0.06250 | False |
| 2018-03-16 to 2018-03-22 | 592 / 954 | 3 | 21 / 63 | 0.17008 | 0.17708 | False |
| 2018-03-16 to 2018-03-22 | 592 / 954 | 5 | 21 / 65 | 0.29718 | 0.35417 | False |
| 2018-03-22 to 2018-03-28 | 1,249 / 715 | 2 | 37 / 18 | 0.03264 | 0.01389 | True |
| 2018-03-22 to 2018-03-28 | 1,249 / 715 | 3 | 38 / 18 | 0.11477 | 0.05556 | True |
| 2018-03-22 to 2018-03-28 | 1,249 / 715 | 5 | 38 / 18 | 0.03700 | 0.04167 | True |
| 2018-03-28 to 2018-04-02 | 2,334 / 137 | 2 | 116 / 6 | 0.04768 | 0.00000 | True |
| 2018-03-28 to 2018-04-02 | 2,334 / 137 | 3 | 117 / 6 | 0.15152 | 0.14286 | True |
| 2018-03-28 to 2018-04-02 | 2,334 / 137 | 5 | 118 / 6 | 0.09032 | 0.14286 | True |

Model fit labels for ALL K mature before each landmark start. Evaluation cases are the same original-training cases selected by t2 in the listed disjoint windows; later-K predictions can happen after the window ends, but models stay fixed at its start. This is a valid delayed-prediction replay, not permission to train on later labels. Every case/group is isolated from its fit set. Unsupported matched folds are skipped wholesale; small evaluation cohorts are flagged.

## Representation, reproducibility and limits

Same frozen 27-slot representation: original ten count-activity vocabulary; first/current activity and last-two transition; observed prefix repeat/unique counts and step-gap summaries; current timestamp hour/weekday; first/current raw actor and recorded amount. Current context means event K, never events after K. Existing flow/spend values are preserved, including empty strings; their inherited V2 provenance caveats remain. No new feature families or actor-role parsing. Old builders/inference validation are not modified.

Fixed CatBoost 1.2.10: 300 iterations, depth 6, learning rate 0.05, L2=3, Balanced from fit labels only, seed 42, has_time=True, CPU/thread_count=1. No parameter/architecture search, eval_set or early stopping. Category statistics/numeric borders are fit on each training partition only. Scores are uncalibrated.

Python 3.12 + requirements-catboost.txt: python -B -m src.models.variable_prefix_experiment_v3 --stage prepare, then --stage train. New private tables/models/scores: data/processed/variable_prefix_v3/. Plan/cohort/result JSON records source/config/code/case hashes and exclusions. Outputs refuse overwriting completed runs; hashed checkpoints avoid repeating completed fits.

Validation has been reused and the historical test inspected previously; no held-out test labels are accessed here. Native-cohort AP gains can reflect survivor selection, label-window shifts and different training cases. Even matched controls cannot prove an improvement for the original event-2 decision: making a prediction later is a different timing trade-off. No production artifact or dataset changed; no commit/push. If temporal/common-case evidence is inconclusive, retain the existing V3 K2 baseline and stop.

## Technical recommendation: retain K=2

Later predictions improve matched-case ranking, but robust timing benefit remains inconclusive: only one adequately supported temporal evaluation fold; K5 performance varies materially across folds, median delay exceeds 13 days, and only 29.48% of original validation cases remain eligible. Common-case labels and survivor population change. K3 native AP/P10 are below original K2. Retain existing V3 event-2 research baseline and stop; no additional models or tuning.

Training-only fold APs (K2 / K3 / K5): 0.07090 / 0.17008 / 0.29718; 0.03264 / 0.11477 / 0.03700; 0.04768 / 0.15152 / 0.09032. The last two folds have only 18 and 6 evaluation positives; first-fold fits have only 20–21 positives. K3 improves over matched K2 in all folds, but this does not establish that waiting improves operational utility. K5 ranking gains are real in the reused validation sample, not evidence that the original event-2 problem has been solved. Delay costs, missed early interventions and independent later-period robustness have not been established. No further experiments are launched.

Verification reproduced saved native/matched prediction metrics, unique/disjoint case/group IDs, strict maturity calendars, horizon length, delay bounds, feature-table checksums and planned code hashes.

## Automated checks

Seven new dataset-independent prefix tests passed. The complete existing-plus-new suite passed: 201 tests, four existing warnings (96.27 seconds). No tests retrained experimental models. Saved-score verification also passed. No original data/model/integration files were overwritten; relevant source and artifact hashes remained unchanged.
