# Safe ML commit plan — review only, no staging performed

The original freeze inventory contains 31 untracked research files. All 31 current hashes still match that inventory. There are also three later freeze documents and this separate six-file V2 dashboard export bundle. These are different review scopes; do not treat all current untracked files as the original 31.

No tracked modifications or staged changes were present at inspection. This is a proposed plan for later explicit approval, not authorization to commit now. Preserve the frozen scientific records and all unrelated work.

## Original 31 files: three reviewable research commits

Order A -> B -> C respects helper dependencies. Suggested messages: A, `Record frozen V2 ML experiments`; B, `Record experimental V3 context comparisons`; C, `Record V3 resource reliability and paired diagnostics`. These are research-only changes and must not switch the dashboard model.

### A — V2 research (11 files)

```text
reports/catboost_experiment_v2.json
reports/mlp_experiments_v2.json
reports/v2_improvement_experiments.json
reports/v2_improvement_report.md
requirements-catboost.txt
src/models/train_catboost_v2.py
src/models/train_mlp_v2.py
src/models/improve_v2.py
tests/test_catboost_v2.py
tests/test_mlp_v2.py
tests/test_improve_v2.py
```

### B — V3 context and ablations (14 files)

```text
src/features/build_context_v3.py
src/models/train_context_v3.py
src/models/train_mlp_context_v3.py
src/models/ablate_context_v3.py
reports/v3_business_context_audit.json
reports/v3_business_context_report.md
reports/v3_business_context_results.json
reports/mlp_context_v3_report.md
reports/mlp_context_v3_results.json
reports/v3_context_ablation_report.md
reports/v3_context_ablation_results.json
tests/test_context_v3.py
tests/test_mlp_context_v3.py
tests/test_context_ablation_v3.py
```

### C — Resource and paired diagnostics (6 files)

```text
reports/v3_resource_reliability.json
reports/v3_resource_reliability.md
reports/v3_paired_generalization.json
reports/v3_paired_generalization.md
src/models/paired_generalization_v3.py
tests/test_paired_generalization_v3.py
```

## Later freeze documents: separate documentation commit

Suggested message: `Consolidate frozen ML results and integration decision`.

```text
docs/ml_integration_freeze_handoff.md
reports/ml_experiment_summary.md
reports/ml_experiment_freeze_checks.json
```

These retain the historical snapshot HEAD/inventory/hashes and documented caveats. Do not silently rewrite snapshot claims after commits change Git status.

## Approved V2 CSV handoff: independent integration commit

This bundle can be reviewed independently of the experimental V3 work. Suggested message: `Export verified V2 dashboard demo predictions`.

```text
data/samples/predictions_v2_demo.csv
examples/export_predictions_v2_demo.py
tests/test_export_predictions_v2_demo.py
reports/predictions_v2_demo_verification.json
docs/v2_dashboard_prediction_handoff.md
docs/ml_work_commit_plan.md
```

## Before any later commit

- Inspect each named file and approve one scope at a time. Use explicit paths; never `git add .` or blanket directory staging. Review the actual staged file list/diff and run `git diff --cached --check` before committing.
- Keep `data/raw/`, full `data/processed/` datasets, all `.joblib`/`.cbm` binaries and `data/processed/v3_paired_validation_predictions.parquet` out of Git. The latter is a labelled research diagnostic, not dashboard data. Never force-add ignored assets.
- The small 75-row four-column prediction CSV is the intended reviewable exception in `data/samples/`; it contains no targets or sensitive raw context. Inspect its four-column schema before inclusion.
- Keep V3 code/results explicitly experimental. Review the older MLP full-table loader caveat, stale V1 target document, temporary resource-diagnostic generator gap, and repeated validation/test inspection notes recorded in the freeze. Do not silently modify those historical results while staging.
- Resolve model release access and verify the trusted checksum outside Git. Verify the actual teammate UI before publishing any integration claim. No models need retraining for this handoff.
- Run tests appropriate to any subsequently edited code. Current dashboard-export/inference checks: 41 passed. The earlier frozen full-suite result was 146 passed at that earlier snapshot; it is not a new full-suite run for the additional exporter tests.
- Confirm unselected/unrelated local changes remain untouched and unstaged. No push or PR change is part of this plan.

Current action taken: none of the files were staged, committed or pushed.
