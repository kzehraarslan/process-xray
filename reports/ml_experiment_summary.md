# Process X-Ray: frozen ML experiment summary

**Presentation conclusion:** recorded event-prefix resource/amount context materially improves observed CatBoost validation ranking, while the unchanged neural configuration does not benefit. Full V3 remains a provisional research candidate. The technically integration-ready artifact remains the existing V2 Random Forest.

Snapshot: `d88be48bafdc` on `feature/ml-models`. No commit or push was made. 31 pre-existing untracked ML files were inventoried and preserved; this summary, its consistency manifest and the separate handoff are additions only.

## Data and evaluation contract

V2 has 209,085 eligible cases and 23 engineered features. V3 retains every V2 feature/label and adds four raw fields: resource and recorded anonymized amount at event orders 1 and 2 (27 features); resource-only/amount-only variants have 25. Prediction is after event two; the target is Change Price, Change Quantity, Cancel Goods Receipt or Cancel Invoice Receipt strictly after prediction and within the inclusive 60-day horizon. Existing eligibility rules and Jan 17, 2019 observation cutoff remain fixed.

All research comparisons use 53,408 training cases (5.308% positive) and the same 42,532 validation cases (4.199% positive). Training labels mature before June 1; validation predictions start June 1 and labels mature before October 1. Validation covers June/July plus 714 early-August cases. 33,086 cases belong to the older October-starting test partition; 80,059 eligible cases fall in temporal split gaps. Count arithmetic and ordered case hashes agree across saved runs.

**Validation has been reused for diagnostics and experimental choices. The prior test has been inspected repeatedly. Neither is fresh independent confirmation.** Later experiments use filtered train/validation loading, but the original MLP loader read the full table for split checks; see the protocol caveat below. No held-out label rows were read during this consolidation.

## Validation findings

PR-AUC means sklearn average precision. P5/P10 rank within the evaluated group using ceil(5%/10% of N); R10 divides retrieved positives by all positives. Reported scores are uncalibrated. All rows below share the same validation cases.

| Model / context | Features | PR-AUC | ROC-AUC | P5 | P10 | R10 |
|---|---:|---:|---:|---:|---:|---:|
| V2 Logistic Regression | 23 | 0.1243 | 0.6888 | 0.1711 | 0.1457 | 0.3471 |
| V2 Random Forest | 23 | 0.1657 | 0.7079 | 0.2177 | 0.1497 | 0.3567 |
| V2 MLP-A | 23 | 0.1682 | 0.6914 | 0.2167 | 0.1403 | 0.3343 |
| V2 MLP-B | 23 | 0.1593 | 0.6439 | 0.2045 | 0.1354 | 0.3225 |
| V2 CatBoost-balanced | 23 | 0.1581 | 0.7058 | 0.2205 | 0.1495 | 0.3561 |
| V3 CatBoost | 27 | 0.2495 | 0.7604 | 0.2567 | 0.1747 | 0.4160 |
| V3 MLP-A | 27 | 0.1647 | 0.6763 | 0.2139 | 0.1403 | 0.3343 |
| V3-resource-only | 25 | 0.2364 | 0.7221 | 0.2572 | 0.1584 | 0.3774 |
| V3-amount-only | 25 | 0.1655 | 0.7314 | 0.2228 | 0.1544 | 0.3679 |

V2 MLP-A converged at 166 epochs; V2 MLP-B and V3 MLP-A reached the 200-epoch cap without convergence. V3 MLP-A F1 at the fixed 0.5 evaluation cutoff is 0.1492 versus V2 MLP-A 0.1495. This fixed neural configuration showed no benefit; it does not establish that all neural architectures would fail.

Resource-only CatBoost reaches 0.2364 AP versus amount-only 0.1655; both together reach 0.2495. Resource context supplies most of the observed AP gain; amounts complement it. These AP differences are not additive or causal feature contributions. Other focused V2 experiments did not improve AP: RF without transition 0.1627, without transition/first/last identity 0.1233, without hour/weekday 0.1437; unweighted CatBoost 0.1436 versus balanced 0.1581. No broad search or threshold optimization was used.

## Resource reliability and paired audit

Resource 1 has 148/143 raw categories in train/validation; resource 2 has 242/204. Missingness is 1.84%/1.45% for resource 1 and 46.87%/46.66% for resource 2. Top-ten shares including NONE are 43.19%/43.82% and 73.97%/75.33%, respectively. Resource-2 missingness is deterministic from the observed transitions; about 96.7% of missing cases are PO -> vendor-invoice. This is an activity proxy, not proof of leakage.

Resource-1 unseen rate is 3,760/42,532 = 8.84% overall (8.97% among nonmissing validation cases). Label-free September/October cohorts show 50.15%/58.44% unseen identities relative to fixed training. August-to-September resource TV is 0.4768/0.5476 for resource 1/2; within-transition changes remain, so changing activity mix is not the whole explanation. Outcome rates by resource were measured only on training labels.

| Paired group | Cases / positives | V2 AP | V3 AP | Delta AP |
|---|---:|---:|---:|---:|
| overall | 42,532 / 1,786 | 0.1581 | 0.2495 | +0.0914 |
| resource1_seen | 38,154 / 1,656 | 0.1710 | 0.2568 | +0.0858 |
| resource1_unseen | 3,760 / 95 | 0.0560 | 0.0741 | +0.0181 |
| resource2_unseen | 327 / 8 | 0.1090 | 0.1587 | +0.0497 |
| resource2_missing | 19,845 / 1,057 | 0.1952 | 0.3088 | +0.1136 |
| resource2_present | 22,687 / 729 | 0.1067 | 0.1556 | +0.0490 |
| month: 2018-06 | 21,615 / 864 | 0.1188 | 0.2254 | +0.1067 |
| month: 2018-07 | 20,203 / 898 | 0.2229 | 0.3156 | +0.0928 |
| month: 2018-08 | 714 / 24 | 0.0833 | 0.0727 | -0.0106 |

The paired reconstruction reproduced all original overall metrics to 1e-12 before subgroup analysis. Overall document-cluster bootstrap 95% delta-AP interval is [+0.0514, +0.1342]; resource-1 unseen is [+0.0003, +0.0510]. These conditional intervals use 400 paired draws, seed 42; they omit training variability, some staff/time dependence and multiplicity, and do not undo validation reuse. Resource-2 unseen has only 8 positives; early August has 24 and a negative delta with an interval crossing zero. Treat both as unstable.

Gains appear in invoice (+0.1196 AP), goods receipt (+0.0444) and order confirmation (+0.0302), and both June and July. They are attenuated for unseen identities, not exclusive to seen identities. September/October predictive performance was not evaluated: September is outside the unchanged validation window and October is held-out. Under the Jan 17 cutoff the last mature prediction is Nov 18, 2018 00:00 UTC, but the existing post-September cases are not fresh confirmation.

## Older test findings — historical only

The saved V2 Random Forest report records **test PR-AUC 0.1347**, ROC-AUC 0.6426, on 33,086 cases with 8.514% prevalence. These are older, previously inspected aggregates, not a new evaluation and not evidence that V3 generalizes. No corresponding fresh V3 or neural test result is available. The test AP must not be plotted as though it were another validation-model comparison.

## Consistency review, discrepancies and reproducibility

125 checks passed. Numeric discrepancies detected: 0. Feature lists/counts, partition counts/hashes, repeated AP values, copied comparisons, paired score checksums and subgroup counts/metrics agree. Full prepared-table dimension checks used Parquet metadata only; paired-score consistency used saved validation labels. No held-out label rows were read. The freeze manifest records exact checks and SHA-256s; source results remain untouched.

- **protocol caveat** (`src/models/train_mlp_v2.py`): Original MLP run calls load_dataset on the full prepared table and chronological_split_v2 constructs/checks the test partition, including labels. No test prediction metrics were evaluated there, but blanket no-test-label-access language does not apply to that older path. Later filtered loaders avoid held-out rows.
- **stale target documentation** (`reports/target_definition.md`): V1-era text omits the fixed 60-day horizon and excludes negative two-event cases. It is not authoritative for V2/V3; actual V2 builder/tests and saved metrics define the unchanged target.
- **historical statement** (`reports/v3_resource_reliability.json`): No saved validation predictions was accurate then; the subsequent paired audit now provides an aligned score Parquet. Original report is preserved as historical evidence.
- **runtime scope** (`docs/streamlit_ml_handoff.md`): Original inference verification used Python 3.12.0, research JSONs record Python 3.12.16; README data-preparation text mentions 3.11.9. These are distinct scopes, not evidence that every artifact was tested on every runtime.
- **reproducibility gap** (`reports/v3_resource_reliability.json`): Temporary diagnostics-script checksum is retained, but the full diagnostic script is not in the repository. Aggregate resource diagnostics are not all regenerable from a committed entry point alone.
- **research CLI limitation** (`src/models/paired_generalization_v3.py`): Fixed default output paths refuse overwrite. The script generates paired Parquet and JSON; the saved Markdown interpretation was composed separately. Existing scores can be read directly; do not rerun research training during integration.

Reproducibility: research reports record Python 3.12.16, scikit-learn 1.9.1 and CatBoost 1.2.10; requirements-inference.txt and requirements-catboost.txt pin the model libraries. Seeds, full configurations and case hashes are saved. Preprocessing is training-only; CatBoost uses native categories, MLPs use fitted imputation/scaling/one-hot encoding. Empty strings/NONE are retained. Research scripts refuse overwrite and are for future authorized reconstruction only; do not rerun them to prepare slides or integrate the dashboard.

The four V3 additions are recorded event attributes, not new retrospective vendor/company/document/item fields. Raw prefix provenance passed code/data checks, but historical source-system ingestion availability is not independently certified; inherited V2 trace-derived flow/spend fields remain a caveat. Case-level grouping does not guarantee purchasing-document independence. Independent provenance review, robust unseen-resource evaluation and fresh mature post-shift data are required before V3 promotion.

Existing suite verification: **146 passed**, four known warnings (two synthetic MLP batch-size warnings and two legacy V1 pandas deprecations). Unit tests fit tiny synthetic fixtures; no new research models were trained and no training result files changed. A trained artifact is not by itself proof of production suitability.

## Review inventory

All pre-existing uncommitted ML paths below are untracked in this snapshot. No tracked modifications or staged changes were present. The aligned validation-score Parquet is an additional ignored local research artifact; it contains validation labels and must not become dashboard input. Existing full datasets/model binaries remain outside Git.

```text
reports/catboost_experiment_v2.json
reports/mlp_context_v3_report.md
reports/mlp_context_v3_results.json
reports/mlp_experiments_v2.json
reports/v2_improvement_experiments.json
reports/v2_improvement_report.md
reports/v3_business_context_audit.json
reports/v3_business_context_report.md
reports/v3_business_context_results.json
reports/v3_context_ablation_report.md
reports/v3_context_ablation_results.json
reports/v3_paired_generalization.json
reports/v3_paired_generalization.md
reports/v3_resource_reliability.json
reports/v3_resource_reliability.md
requirements-catboost.txt
src/features/build_context_v3.py
src/models/ablate_context_v3.py
src/models/improve_v2.py
src/models/paired_generalization_v3.py
src/models/train_catboost_v2.py
src/models/train_context_v3.py
src/models/train_mlp_context_v3.py
src/models/train_mlp_v2.py
tests/test_catboost_v2.py
tests/test_context_ablation_v3.py
tests/test_context_v3.py
tests/test_improve_v2.py
tests/test_mlp_context_v3.py
tests/test_mlp_v2.py
tests/test_paired_generalization_v3.py
```

New freeze documents: this summary, `docs/ml_integration_freeze_handoff.md`, and `reports/ml_experiment_freeze_checks.json`. Detailed measured evidence remains in the individual result JSON/report files. No files were staged, committed or pushed.
