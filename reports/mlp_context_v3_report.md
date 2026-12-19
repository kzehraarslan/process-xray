# Controlled V3 MLP-A experiment

Outcome: the unchanged neural-network configuration did not benefit from V3. Validation PR-AUC decreased from 0.168218 to 0.164686; V3 CatBoost remains much stronger at 0.249533. These are single-seed validation comparisons, not statistically established differences.

## Provenance and isolation

The four additions are resource and cum_net_worth_eur from exactly event_order 1 and 2. The cleaned-event parser obtains both from raw event records, not TRACE_MAP. The existing V3 builder admits no new trace attributes, rejects missing/duplicate/late prefix inputs, requires event-two timestamp to equal prediction_time, and preserves all V2 columns/labels. Future-event and retrospective-trace mutation tests pass. No vendor/company/document/item-category snapshots are added. This supports recorded event-time provenance; independent ingestion latency is not certified.

53,408 training and 42,532 validation cases are identical in membership and order to the previous controlled V2/V3 experiments, checked by SHA-256 ID hashes before fitting. The loader predicate-filters the Parquet source to train/validation only. No held-out labels are loaded. The model sees exactly the original 23 features plus the four V3 fields, in frozen order.

## Unchanged configuration

MLPClassifier (64,), ReLU/Adam, seed 42, learning rate 0.001, alpha 0.0001, batch size 256, max_iter 200, tol 0.0001, n_iter_no_change 20, early_stopping=False; one BLAS thread. Full parameters are asserted equal to the saved V2 MLP-A parameters. Balanced sample weights come exclusively from training labels: negative 0.52802879, positive 9.41940035. No random internal validation or hyperparameter search.

Numeric median imputation and StandardScaler, plus categorical most-frequent imputation and OneHotEncoder(handle_unknown=ignore), are fitted only on training. Empty strings and literal NONE remain observed values. Unseen categorical values produce zero indicators in their fitted feature block; no validation category vocabulary or target encoding is learned.

## Measured validation results

| Metric | V2 MLP-A | V3 MLP-A | V3 CatBoost |
|---|---:|---:|---:|
| PR-AUC | 0.1682 | 0.1647 | 0.2495 |
| ROC-AUC | 0.6914 | 0.6763 | 0.7604 |
| Precision@5% | 0.2167 | 0.2139 | 0.2567 |
| Precision@10% | 0.1403 | 0.1403 | 0.1747 |
| Recall@10% | 0.3343 | 0.3343 | 0.4160 |
| F1 at 0.5 | 0.1495 | 0.1492 | 0.1999 |
| Fit seconds including preprocessing | 12.82 | 21.08 | 19.39 |
| Epochs | 166 | 200 | N/A |
| Converged | Yes | No: 200-epoch cap | N/A: fixed 300-tree budget |

Positive prevalence is unchanged at 4.199%. F1 uses the established 0.5 reporting convention, not a dashboard risk threshold. CatBoost F1 is calculated from its saved precision and recall. V2 ranking metrics come from the prior exact-reproduction study on the same ID hashes; no baseline/test refit was needed.

## Interpretation and limitations

- No demonstrated neural benefit: PR-AUC, ROC-AUC and Precision@5% decline; Precision@10% and Recall@10% are unchanged. Do not replace an existing model on this result.
- V3 MLP did not converge within the fixed budget, whereas V2 converged at 166 epochs. This limits conclusions about other optimizers/budgets; the controlled result applies to this established configuration.
- V3 training loss falls to 0.3241 versus 0.5031 for V2 without improved validation ranking. This is consistent with increased fitting/optimization sensitivity, not proof of a particular cause. Sparse high-cardinality actor indicators, unseen actors, substantial NONE rates, and skewed raw amounts are plausible limitations. Robust/log amount transformations or stronger regularization would require a separate predeclared experiment, not post-hoc tuning here.
- The joint four-feature comparison cannot attribute effects separately to actors versus amounts. Inherited V2 trace-derived flow/spend features remain fixed and are not independently certified as-of. Repeated validation use and prior test inspection mean neither neural nor CatBoost results are fresh confirmatory performance estimates.

## Files and verification

Run with the existing pinned experiment environment: `python -B -m src.models.train_mlp_context_v3 --output <new-path.json>`. Default reports/mlp_context_v3_results.json refuses overwrites. No models, source datasets, previous reports, or Streamlit files are written.

Focused verification: 13 passed (new MLP V3, existing V3 provenance, existing V2 MLP tests), two existing tiny-fixture batch-size warnings. Checks cover exact IDs, immutable V2 fields, event-only provenance, train-only scaling/encoding, preserved empty categories, unseen-category handling, seed/architecture/weights, and output overwrite protection. Nothing committed or pushed.
