# V3 resource reliability diagnostics

**Verdict: resource information is a credible candidate signal, but current evidence is insufficient to promote V3 CatBoost.** No training, tuning or model scoring was performed. Only training labels were used for resource-level outcome rates. September-November analysis uses label-free eligible-case metadata and first-two-event resources; it does not inspect held-out labels.

## 1. Shared implementation review and direct verification

- Inspected the actual `load_train_validation`, `verified_context`, `build_context_v3` and baseline split implementation. Independently read only case/group IDs, prediction timestamps and maturity timestamps from the prepared table, then reconstructed the baseline masks and sorted order. Full ID lists and metadata values match the shared loader, beyond merely comparing reported hashes: 53,408 train and 42,532 validation cases; no case/group overlap; exact 60-day label windows.
- Train: label_available_time < June 1, 2018 UTC. Validation: prediction_time >= June 1 and label_available_time < October 1, 2018 UTC. These retain the original maturity gaps; validation is June/July plus only 714 early-August cases.
- Source-prefix checks independently match both returned resource columns to raw event orders 1 and 2. No duplicates/missing prefix rows; first-event time <= prediction_time and second-event time equals it. Original V2 fields remain identical. Whitelist additions are raw event resource/amount only, not trace fields. Implementation-file hashes are saved in JSON.
- These checks do not reconstruct the original labels or independently certify historical ingestion latency. The context guard checks whitelist names, IDs/hashes, timestamps and inherited-field invariance; it cannot prove trace-field as-of validity. The loader reads train/validation labels for class-presence checks, but no validation resource-level outcome rates were computed. No held-out label column was loaded. group_id equals case_id, so case isolation is not proof of purchasing-document independence.

## 2. Concentration, missingness and overlap

Missing combines null, blank/whitespace and exact NONE for diagnostics only. Actual missing values here are literal NONE; raw model inputs were not transformed. Distinct counts below include NONE; known counts exclude it. Top10-all divides by all cases. Top10-known selects ten nonmissing identities and divides by nonmissing cases; JSON also gives their shares of all cases and individual category frequencies.

| Feature / split | Distinct raw / known | Missing | Top10-all | Top10-known |
|---|---:|---:|---:|---:|
| ctxV3_resource_1 / train | 148 / 147 | 1.84% | 43.19% | 44.00% |
| ctxV3_resource_1 / validation | 143 / 142 | 1.45% | 43.82% | 44.46% |
| ctxV3_resource_2 / train | 242 / 241 | 46.87% | 73.97% | 53.07% |
| ctxV3_resource_2 / validation | 204 / 203 | 46.66% | 75.33% | 55.99% |

- Resource 1: 115 shared known identities, 27 new and 32 absent in validation. Unseen rate = **3,760 / 42,532 = 8.840%** of all validation rows; excluding missing rows it is **3,760 / 41,914 = 8.971%**. user_178 alone is new and occupies 1,950 validation cases (4.585%); user_040 falls from 7.091% to 4.566%. Train/validation TV=0.2151, JS divergence=0.1053 bits.
- Resource 2: 165 shared known identities, 38 new and 76 absent in validation. Unseen rate = **327 / 42,532 = 0.769%** overall, or **327 / 22,687 = 1.441%** among nonmissing rows. Train/validation TV=0.1062, JS=0.0447 bits. NONE plus user_029 alone occupy about 60% of cases; user_029 has 7,341 training and 5,555 validation cases.

Frequent-resource outcome rates below use training labels only; the complete frequency-ranked tables (support >=100) and descriptive Wilson intervals are in JSON. These associations quantify memorization opportunity, not learned-model memorization or causal resource effects. Case/document dependence and multiple comparisons limit interval interpretation.

| Feature | Resource | Training positives / cases | Positive rate |
|---|---|---:|---:|
| ctxV3_resource_1 | user_040 | 135 / 3787 | 3.56% |
| ctxV3_resource_1 | user_057 | 110 / 2959 | 3.72% |
| ctxV3_resource_1 | user_036 | 83 / 2943 | 2.82% |
| ctxV3_resource_1 | user_038 | 151 / 2762 | 5.47% |
| ctxV3_resource_1 | user_084 | 310 / 547 | 56.67% |
| ctxV3_resource_2 | <MISSING> | 1467 / 25031 | 5.86% |
| ctxV3_resource_2 | user_029 | 229 / 7341 | 3.12% |
| ctxV3_resource_2 | batch_00 | 27 / 1461 | 1.85% |
| ctxV3_resource_2 | user_034 | 43 / 1322 | 3.25% |
| ctxV3_resource_2 | user_084 | 75 / 161 | 46.58% |

The overall training positive rate is 5.308%. For resource 1, frequent batch_02 has 0/486 positives while user_084 has 310/547 (56.67%); for resource 2, user_252 has 0/635 versus user_084 75/161 (46.58%). Different workflows/case mix can explain such contrasts. Validation outcomes were not used to test whether those rates persist.

## 3. Missingness and activity-type proxies

For each transition below, the first number is its share of ALL missing resource-2 cases, not its within-transition missing rate. Missing rates are 100% in the first three rows and 0% for goods receipt.

| Transition after Create Purchase Order Item | Training missing count / share | Validation missing count / share |
|---|---:|---:|
| Vendor creates invoice | 24,196 / 96.66% | 19,189 / 96.69% |
| Record Service Entry Sheet | 485 / 1.94% | 371 / 1.87% |
| Vendor creates debit memo | 283 / 1.13% | 252 / 1.27% |
| Record Goods Receipt | 0 / 0.00% | 0 / 0.00% |

Goods-receipt resource-2 missingness is 0%, unlike the other three rows. Smaller transition variants account for the remainder. In both observed training and validation data, each transition has either 0% or 100% missing resource 2: transition-majority classification describes missingness with 100% accuracy versus constant-majority 53.1%/53.3%. Across the label-free June-November sample, the only all-missing last activities are Vendor creates invoice, Vendor creates debit memo and Record Service Entry Sheet; other last activities have no missing resource 2.

Therefore resource-2 missingness is an activity-type proxy in these data, rather than independent actor information. It cannot distinguish cases within an all-missing transition. That does not prove model leakage or explain all gains: the existing resource-only invoice-cohort PR-AUC improved despite resource 2 being constant there, consistent with useful resource-1 information or identity shortcuts. Per-case scores are required to distinguish those possibilities.

## 4. Temporal stability and September

The table below uses all eligible V2 cases by prediction month, without labels. August here has 18,408 cases, distinct from the 714-case original validation fragment. September and October are complete eligible-case months; November ends at the maturity boundary. These are not all raw procurement cases. Unseen rates use identities absent from the FIXED original training partition, divided by all cases in that month (including missing tokens).

| Month | Eligible cases | R1 unseen | R2 unseen | R2 missing |
|---|---:|---:|---:|---:|
| 2018-06 | 21,615 | 7.00% | 0.79% | 47.52% |
| 2018-07 | 20,203 | 10.84% | 0.75% | 45.90% |
| 2018-08 | 18,408 | 17.35% | 2.51% | 45.50% |
| 2018-09 | 20,062 | 50.15% | 8.29% | 19.07% |
| 2018-10 | 22,181 | 58.44% | 10.50% | 13.93% |
| 2018-11 | 10,905 | 59.91% | 12.08% | 11.21% |

August -> September TV jumps to **0.4768 for resource 1 and 0.5476 for resource 2**, larger than July -> August (0.2305/0.1431). September -> October is 0.1944/0.2286. user_451 becomes the largest resource-1 category (2,720 September cases, 13.56%; 3,160 October, 14.25%), accompanied by new batch identities. Full monthly counts, top-ten shares, JS divergences and train-relative drift are saved in JSON.

This coincides with a major activity-mix change: PO -> invoice share falls from 44.27% in August to 18.09% in September and 13.13% in October; requisition -> PO becomes 53.06%/62.82% in September/October. The fall in resource-2 missingness therefore partly reflects changing activity composition. It is not merely composition: holding transition identity fixed, August -> September resource-1 TV is 0.3627 in PO -> invoice and 0.2775 in PO -> goods receipt; resource-2 TV in goods receipt is 0.3212. Resource 2 remains identically missing in the invoice transition (TV=0).

**Measured conclusion:** the user-reported September shift coincides with substantial changes in resource identities, concentration and missingness. This label-free evidence cannot establish the shift mechanism, resource causality, or post-shift predictive performance.

## 5. Predictions, unresolved risks and promotion verdict

No individual validation predictions or V3 model artifacts were found in the relevant experiment outputs; source implementations save only aggregate metrics and cohort summaries. The two existing joblib models are legacy/V2 baselines. Consequently no new gain analysis by seen/unseen resources or individual transitions is possible here without retraining or otherwise obtaining missing scores. No training, model scoring or target-based tuning was performed.

**Credible candidate, not promotion-ready.** Training-only risk heterogeneity and prior aggregate ablation gains make resource context plausible, but its learned contribution may depend on familiar identities, activity proxies or a pre-September regime. Concentration alone does not prove memorization. The much higher post-September unseen rate makes the original validation result an inadequate reliability guarantee.

Before promotion: (1) independently verify source-system event-time/ingestion provenance, inherited V2 trace fields and grouping assumptions; (2) capture paired V2/V3 per-case scores in the next authorized experiment and measure gains in seen/unseen, missing/nonmissing and within-transition buckets, with support counts and time/document-aware uncertainty; (3) obtain fresh mature post-shift validation plus resource-disjoint robustness evidence, with an explicit unseen-resource fallback/monitoring plan. Previously inspected held-out labels cannot serve as fresh confirmation. A future missingness-only versus identity comparison could test shortcut reliance, but none was trained for this diagnostic.

Only this concise report and `v3_resource_reliability.json` were created in the repository. No existing models, data or builders were changed; no commit or push. The JSON contains all measured statistics and source hashes.
