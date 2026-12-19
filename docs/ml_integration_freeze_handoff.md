# ML integration handoff: V2 retained, V3 frozen as research

## Current integration decision

Use the existing **V2 Random Forest scikit-learn Pipeline** through
`src/models/predict_v2.py` and `src/models/prepared_cases_v2.py`.
This is the currently integration-ready model for the university demonstration;
this wording does not certify autonomous production decision-making.

| Item | Frozen handoff contract |
|---|---|
| Artifact | `data/processed/best_baseline_model_v2.joblib` |
| SHA-256 | `82c1763cd40e24bbc12f3f3b801dd519db99d2b1c7c4529721d1ffd14c456bcd` |
| Bytes | 10,573,179 |
| Model/input | Fitted preprocessing + RandomForestClassifier, 23 engineered V2 features |
| Horizon/version | 60 days; `v2_random_forest` |
| Calibration | `score_calibrated=False`; score is not a calibrated probability |
| Artifact source | release `ml-v2-baseline-0.1.0`; connector currently returns 404 |

Artifact checksum, class/Pipeline type, feature order and dependency pins were
checked locally. This freeze did not train or score a research model. Download
and verify only the trusted release asset; source-code archives do not contain
the fitted binary. Remote permissions/asset listing still need owner verification.
Keep model binaries/full processed datasets outside Git.

## Environment and developer entry points

Original inference verification used Python 3.12.0; later research uses 3.12.16.
The freeze checks ran in the isolated Python 3.12.16 experiment environment.
Use Python 3.12 and the pinned requirements, particularly scikit-learn 1.9.1,
NumPy 2.5.5, pandas 3.1.1 and joblib 1.6.0; verify the app's actual target runtime.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-inference.txt
# Install requirements-dashboard.txt in the teammate's UI environment as needed.
.venv/bin/python -B examples/score_prepared_cases_v2.py --limit 10
```

Run from repository root. On Windows use `.venv\Scripts\python.exe`.
The existing [detailed Streamlit guide](streamlit_ml_handoff.md) contains asset
setup/checksum commands, caching, widgets, Plotly, and error handling.

```python
from examples.score_prepared_cases_v2 import DEMO_DATASET_PATH, dashboard_table
from src.models.prepared_cases_v2 import PreparedCaseAdapter

adapter = PreparedCaseAdapter(dataset_path=DEMO_DATASET_PATH)
single = adapter.predict_case(adapter.case_ids[0])
scored = adapter.predict_cases(list(adapter.case_ids[:10]))
display = dashboard_table(scored)
```

Use `data/samples/prefix_features_v2_demo.parquet`: 75 prepared cases, 25
columns (case ID, UTC prediction timestamp, 23 features), including two authentic
empty spend-area cases. It contains no labels/outcome columns. Its manifest
records SHA-256 `2584540d20f1b194b67d3842a1b75d529eb0b49c0752892cf76572438cf92deb`.
These are label-free historical demo inputs, not independent evaluation data.

The adapter enforces schema/unique IDs, preserves raw values/order and makes one
batch Pipeline call. Do not rebuild features from truncated logs, one-hot encode
again, round/cast inputs, or replace legitimate empty strings with UNKNOWN.
Keep any business display fields separate; do not invent monetary amounts.

Show missing-file/schema/input errors visibly. The existing tests pass; the
teammate's actual Streamlit app is still absent (`src/app` contains .gitkeep),
so end-to-end UI integration and its runtime remain release blockers. Use
versioned asset paths/restart when replacing cached assets.

## What dashboard users should see

- Label the decimal `risk_score` as **Uncalibrated 60-day model score**.
- `0.37` must not become “37% probability/chance.” `predict_proba` is only an API
  name; probability calibration has not been established.
- Use explicitly labelled **review priority rank within selected cases**.
  Rank changes with selection; it is not a validated business-risk category.
- Do not invent low/medium/high cutoffs. The offline 0.5 threshold is a metric
  reporting convention, not an approved operational action boundary.
- Do not show validation PR-AUC 0.2495 as the performance of the deployed RF.
  V2 RF validation AP is 0.1657; its older, previously inspected test AP is
  0.1347. V3 AP 0.2495 is exploratory research validation only.

## V3 is not a drop-in replacement

The V3 CatBoost findings use 27 inputs: V2's 23 plus raw event-1/event-2 resource
and recorded amount. Full V3 AP is 0.2495; seen-resource-1 AP is 0.2568, unseen
0.0741. Do not infer equality of those cohort difficulties or calibrated risks.
The fixed MLP-A does not benefit from V3 (AP 0.1647, nonconverged at 200 epochs).

Research scripts and reports are not a deployed CatBoost artifact or service.
The current adapter validates the 23-feature sklearn contract and reports a
hardcoded V2 model identifier; it must not silently receive 27-feature CatBoost
data or have a CatBoost binary substituted at the RF path. Native CatBoost
categorical processing differs from the saved RF preprocessing Pipeline.

`data/processed/v3_paired_validation_predictions.parquet` is a labelled research
diagnostic with V2/V3 scores; it is **not dashboard demonstration data**. Do not
copy labels, outcome fields or retrospective trace attributes into dashboard
model inputs.

## Evidence and engineering required before V3 promotion

1. Independently verify event-time/source ingestion provenance, inherited V2
   trace fields and document-level grouping. Code-level prefix checks alone do
   not certify historical as-of availability.
2. Predeclare the selection/review-budget criterion; obtain fresh mature
   post-shift evaluation, with unseen-resource/document-aware robustness and
   uncertainty. The repeatedly used validation and previously inspected test
   are not fresh confirmation. September/October performance was not evaluated
   in the fixed validation split; label-free drift is not accuracy evidence.
3. Resolve resource fragility: 47% missing resource 2 is an activity proxy;
   resource-1 unseen rates exceed 50% in later label-free cohorts. Specify
   unknown/missing handling, monitoring and fallback behavior, and investigate
   robust representations in a separately authorized experiment.
4. Only after approval, package a versioned 27-feature contract, inference
   implementation, serialized CatBoost artifact, exact dependencies/checksum,
   parity/regression tests and input-availability guards. Preserve V2 fallback
   and explicit model provenance. No such migration is authorized by this freeze.
5. If probabilities or action thresholds are required, separately establish
   calibration and decision-policy validation with appropriate temporal data.

## Review and release checklist

Read the [consolidated experiment summary](../reports/ml_experiment_summary.md)
and [consistency/inventory manifest](../reports/ml_experiment_freeze_checks.json).
Numeric results/counts agree; legacy target documentation and older loader
test-access caveats are explicitly recorded there without editing old files.
The original resource report's “no paired scores” statement is historical;
paired scores now exist from the later reconstruction.

146 existing tests passed with four known warnings. No research training,
held-out-label-row access, old result edits, dashboard edits, commits or pushes
were performed. Current blockers: remote release access (404), teammate UI
integration/runtime verification, and the V3 scientific/packaging gates above.
