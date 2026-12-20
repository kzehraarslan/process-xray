# Process X-Ray — Fixed-deadline dynamic risk (K=2/3/5)

Research benchmark. Not a deployment release.

## Question and protocol

Does observing more events improve early intervention ranking if the target, cases and original deadline are held fixed?

- Initial prediction time t2: the second recorded event.
- Original deadline D = t2 + 60 days. **D does not move when more events are observed.**
- Original four-event union target: Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt.
- At a later landmark tK, update only when K events have been observed, tK < D, prefix timestamps do not extend beyond tK, and no target at or before tK (including a simultaneous target with ambiguous later order) has been observed.
- Given these rules the labels remain the original K2 labels. The new remaining forecast window is (tK, D].
- Preserved original K2 train/validation case IDs and 60-day label maturity. Trained fixed CatBoost V3 configuration (300 iterations, depth 6, lr .05, L2 3, balanced train weights, chronological ordering, seed 42), without tuning.
- A **matched control** restricts both training and validation to K5-eligible cases, using the identical IDs, labels, deadlines and 27 representation slots for K2/K3/K5. This cohort is selected retrospectively, only for comparing information at different prediction times. It is not a population on which it is possible to prospectively decide at K2 who will survive to K5.
- A **native-stage replay** trains K3/K5 on all cases eligible at that stage in the original training partition. It compares K2 and updated model scores on the very same respective stage-eligible validation cases; the stored V3 CatBoost K2 score is the existing reference. A common-validation-ID comparison also evaluates these native-stage predictions on the K5 survivors.
- Inner evaluation uses the three frozen K2 landmark windows, with all fit labels strictly mature before each window starts; a later stage forecast for an evaluation case may occur after the window, with the model fixed at the window start. Later validation predictions may occur beyond the original last K2 prediction date, but never past their own original deadline. This is intentional and differs from the earlier variable-prefix moving-horizon experiment.
- Same 27 slots: original case/prefix features, event-1 and current event resource and recorded amount. Updated prefix counts, activity/transition, elapsed/gap and calendar features use only the observed K events. Flow/spend attributes retain their previous retrospective-provenance caveat. Time-of-recording availability is assumed.
- No held-out test case outcomes extracted. No fresh test evaluation. Validation data has been used in previous explorations.
- AP is average precision. Top-decile budget is ceil(N/10), ties resolved by case ID. Scores are uncalibrated; F1 at 0.5 is descriptive only. Later ranking is not proof of economic benefit or reduced harm, and the stage-specific budgets are not cumulative alerts in a deployed system.

## Run

Python 3.12.16, exact measured dependency versions in requirements.txt.

Use the two K2 Parquet files and frozen plan JSON from the previously shared Process_XRay_Deep_Learning.zip. Provide the original cleaned event Parquet file and V3 paired validation predictions from your data/processed directory. Do not substitute an earlier version. Source hashes saved in results/protocol.json.

Run from the extracted directory (the output path must not already exist):

```sh
python -m pip install -r requirements.txt
python -B test_fixed_deadline.py
python -B -u benchmark_fixed_deadline.py \
  --inputs /path/to/K2_input_directory \
  --events /path/to/events_clean.parquet \
  --paired /path/to/v3_paired_validation_predictions.parquet \
  --out /path/to/new_results_directory
```

The benchmark verifies 95,940 original labels against the raw event log and all 27 K2 features against the original feature tables. It uses the original ordered split hashes. Three synthetic tests cover the fixed inclusive deadline, already-observed and tied target exclusions, unavailable prefix, future context isolation and failure on inconsistent labels.

The optional native_k3.cbm and native_k5.cbm checkpoints are research assets. They are not probability-calibrated. Do not replace the application model with them directly: the app needs a prediction-time-only K3/K5 feature adapter, strict stage eligibility and an explicit review-budget policy. The offline builder in this package is for research verification and requires labeled cases. No label/outcome or future-event field may enter application inference.

## Handoff and inference

See GOKSEL_HANDOFF.md for the label-free replay CSV contract and optional stage-specific update adapter. The adapter calls the correct stage-bound checkpoint, verifies checksums when the manifest is present, uses only complete observed prefix records, and rejects a reached deadline, observed target or stale prefix. The package does not implement the live alert policy.
