# V2 target-event composition: frozen training and validation audit

## Results

The audit covers the existing 53,408 training cases (2,835 positives) and 42,532
validation cases (1,786 positives). Every positive case was attributed to exactly
one first qualifying target event. Percentages below use **positive cases within
the respective partition**, not all eligible cases or target-event occurrences.

| First qualifying target event | Training positive cases | Training % | Validation positive cases | Validation % |
|---|---:|---:|---:|---:|
| Change Price | 913 | 32.20 | 413 | 23.12 |
| Change Quantity | 1,100 | 38.80 | 875 | 48.99 |
| Cancel Goods Receipt | 299 | 10.55 | 175 | 9.80 |
| Cancel Invoice Receipt | 523 | 18.45 | 323 | 18.09 |
| **Total** | **2,835** | **100.00** | **1,786** | **100.00** |

Change Quantity is the largest individual component, particularly in validation,
but no single event type accounts for a majority in either partition. The broader
price/quantity-change group accounts for 2,013/2,835 (71.01%) training positives and
1,288/1,786 (72.12%) validation positives by first-event attribution. Thus the
composite is predominantly change-related rather than cancellation-related, but
it is not overwhelmingly dominated by one individual target type. The quantity
share increases by 10.19 percentage points between training and validation, while
the price share decreases by 9.08 points: the target mixture itself changes over time.

Multiple distinct types occur within the same case window:

| Distinct target types in a positive case | Training cases | Validation cases |
|---|---:|---:|
| Exactly one | 2,497 | 1,675 |
| Exactly two | 328 | 108 |
| Exactly three | 10 | 3 |
| All four | 0 | 0 |
| **At least two** | **338 (11.92%)** | **111 (6.22%)** |

Repeated occurrences must be distinguished from distinct types. Training has
3,647 qualifying target-event records across 2,835 positive cases; validation has
2,147 records across 1,786 positive cases. Multiple qualifying records occur in
567 training and 222 validation cases. Of these, 229 training and 111 validation
cases repeat only one distinct type; they are not multi-type cases.

| Target type anywhere in the window | Training cases with type* | Training event records | Validation cases with type* | Validation event records |
|---|---:|---:|---:|---:|
| Change Price | 975 | 1,170 | 440 | 461 |
| Change Quantity | 1,273 | 1,440 | 915 | 1,037 |
| Cancel Goods Receipt | 312 | 392 | 196 | 281 |
| Cancel Invoice Receipt | 623 | 645 | 349 | 368 |
| **Column sum** | **3,183*** | **3,647** | **1,900*** | **2,147** |

*Case counts in this table overlap across types and must not be summed to estimate
positive cases. The mutually exclusive first-event table and distinct-type table
each sum exactly to 2,835 training and 1,786 validation positives. The reconstructed
target-bearing case-ID sets match the frozen positive-label sets exactly: **zero
unmatched positives and zero frozen negative cases containing qualifying targets**.

## Methodology and verification

1. Reused `src.models.train_catboost_v2.load_train_validation` on the existing
   `prefix_features_v2.parquet`. Training labels mature strictly before
   2018-06-01 UTC; validation predictions begin on/after that boundary and labels
   mature strictly before 2018-10-01 UTC. Labels mature 60 days after prediction;
   the existing observation cutoff is 2019-01-17 UTC. No membership was redrawn.
2. Verified the exact ordered case IDs against both the frozen CSV files and saved
   split hashes. Training: `4d8097aae0ca66862b9f6d6d5b4dc69592f051e2c35de53dd83cb3c9d5cd4631`;
   validation: `5a615b6c0dcbd8d956560abdbc7c8547eebd5417d033c338f32e29e5f5e30e61`.
3. Read only required columns from existing `events_clean.parquet`, applying an
   Arrow case-ID predicate for these 95,940 cases before event rows entered the
   analysis. Projected event records were restricted to events 1/2 or the four
   target activities. No held-out or maturity-gap case events or labels were analyzed.
4. Confirmed exactly one first and second recorded event per case, unique
   `(case_id, event_order)` pairs, and exact equality of event-2 timestamp and frozen
   prediction time. Prefixes contain no target activity; no selected case contains
   a suspect-time record among the inspected events. All later target records have
   timestamps strictly after prediction, consistent with V2's ambiguity exclusions.
5. Qualified an event iff its original recorded `event_order > 2` and
   `prediction_time < event_time <= label_available_time`. The lower bound is
   strict and day 60 is inclusive. Existing labels were compared, never rewritten.
6. Attributed each positive to its lowest qualifying recorded XES event order.
   Selecting the earliest timestamp instead, with recorded order breaking ties,
   gives exactly the same first events and type counts in both partitions. The
   earliest timestamp is shared by multiple distinct target types in 19 training
   and 16 validation positives; attribution within those simultaneous events uses
   recorded order, not an arbitrary alphabetical type priority. Raw occurrence
   counts retain repeated records, with no additional event deduplication.
7. Synthetic checks confirmed strict lower/inclusive upper boundaries, exclusion
   of prefix events, and the difference between repeated events and distinct
   types. Input/source-code SHA-256 checks before and after analysis matched.

## Discussion

The binary score ranks the composite endpoint: at least one of these four
recorded activities within 60 days after the second event. It is not a score for
one particular event, the number of future events, their monetary impact, or a
confirmed adverse business outcome. A price/quantity change alone does not
establish financial harm, fraud, or unnecessary rework. The current scores are
uncalibrated and must not be interpreted as individual event probabilities or
calibrated composite-risk percentages.

Because price/quantity changes account for roughly 71–72% of first events, overall
binary predictive performance may reflect change-related patterns more than
cancellation-related patterns. Composition alone does **not** establish which
types the model successfully predicts: this audit used no model predictions and
provides no type-specific discrimination estimates. A good composite PR-AUC would
not demonstrate equal sensitivity to all four activities. The observed temporal
change in type mixture and the minority multi-type windows further limit any
interpretation of the label as a uniform business mechanism. First-event attribution
is a descriptive partition; it does not remove later types or imply causality.

For the paper, describe the endpoint explicitly as a composite of the four named
events, report these case-based component frequencies and multi-type frequencies,
and distinguish them from event-record totals. Type-specific predictive evaluation
would require a separate prespecified analysis. These are descriptive results on
reused training/validation partitions, not independent generalization evidence;
validation has been reused and the historical test was previously inspected.
This audit involved no held-out outcomes, model fitting, tuning, split changes,
target-definition changes, or edits to existing datasets/artifacts/experiments.

## Saved evidence

- [Structured counts, all type combinations, provenance hashes and methodology](v2_target_event_composition.json).
- Per-positive-case attribution (4,621 rows, in frozen partition order):
  `data/processed/target_event_composition_v2_audit/positive_case_attribution.csv`.
- Read-only analysis implementation:
  `data/processed/target_event_composition_v2_audit/audit.py`.

The per-case file is a local, Git-ignored research audit containing future target
outcomes; it is not a dashboard input or engineered predictor table. Existing files
were preserved; no commit or push was performed.
