# Target-definition decision: controlled event-specific V3 experiment

The four independent models show predictive signal for four different recorded
events. This does **not** validate the union as a measure of harmful rework.
Support, predictive signal and semantic validity are separate findings.

| Target | Train / validation positive cases (prevalence) | Event-model AP / global same-target AP | Lift@10 | Data/temporal support | Rework-related interpretation | Decision |
|---|---:|---:|---:|---|---|---|
| Change Price | 975 (1.826%) / 440 (1.035%) | 0.1933 / 0.0731 | 4.00× | Yes; 975/440 positives, but strong month instability | Revision-related only; not necessarily rework | Keep as secondary price-revision outcome; do not use as harmful-rework gold standard. |
| Change Quantity | 1,273 (2.384%) / 915 (2.151%) | 0.1925 / 0.1193 | 4.53× | Yes; best month-to-month stability in this comparison | Revision-related only; normal requirements can change | Useful operational revision classifier; do not call its positives failures. |
| Cancel Goods Receipt | 312 (0.584%) / 196 (0.461%) | 0.0339 / 0.0100 | 4.08× | Yes for research; rare and small inner positive counts | Defensible receipt-reversal/correction proxy; harm unverified | Secondary reversal endpoint; collect more mature positives before promotion. |
| Cancel Invoice Receipt | 623 (1.166%) / 349 (0.821%) | 0.1884 / 0.1123 | 4.58× | Yes for research; main-month signal but unstable inner folds | Defensible invoice-reversal/correction proxy; harm unverified | Study alongside goods cancellation; no production promotion from reused validation. |

## Concrete recommendation

**Do not turn the four experimental models into four production classifiers on
this evidence.** For a rework-focused scientific question, narrow the proposed
primary construct to **receipt/invoice reversals**, while naming it as a reversal
or correction proxy rather than confirmed waste, failure, fraud or loss. Keep
invoice and goods-receipt cancellation as separate research endpoints; do not
choose one from its stronger reused-validation AP. Keep price/quantity revision outputs
separate and explicitly named. Quantity is the more temporally consistent revision
prediction problem, but predictability is not evidence that a legitimate change
is harmful.

Keep the existing combined target as the backward-compatible **broad procurement
intervention** reference and preserve the current integration model. Do not present
it as independently validated harmful rework. Defining strict rework would require
business validation of correction/repetition, reasons and avoidability, which the
modeled log fields do not supply. No deployed target/model was changed here.
The recommended narrower scientific scope is provisional; independent label-mature
evaluation and owner agreement on the business construct are still needed.

## What was verified

- Same 53,408 training and 42,532 validation cases, event 2, 60-day horizon and
  original eligibility. Independent target labels retain overlap; their OR matches
  all 2,835/1,786 combined positives exactly, with zero mismatches.
- Minimum full-training support: 312 positives. All four models also have three
  technically supported inner fits; Goods Receipt begins with only 20 fit positives,
  and some evaluated inner/monthly cohorts have fewer than 20 positives.
- At a fixed 4,254-case top-decile budget, price hits increase 166→176, quantity
  405→415, goods cancellation 59→80 and invoice cancellation 157→160 relative to
  the same global score vector, each evaluated against its own target. AP gains
  are therefore larger than the changes in top-decile capture for several labels.
- Twelve inner fits plus four full fits; one original CatBoost configuration,
  27 existing prefix features, no search, new architectures, early stopping or
  further variants. Main-validation label distributions were audited up front
  as requested; model gates/configuration decisions used training only.

## Material temporal instability

Price AP is 0.0249 in June versus 0.3270 in July; the specific model barely beats
the global model in June but strongly beats it in July. Quantity AP is more stable
(0.2029/0.1878). Goods cancellation AP is 0.0575/0.0353 and invoice cancellation
0.2364/0.2981 in June/July, but invoice-cancellation inner AP is 0.0090/0.0043/0.3411.
August has only 5/16/2/6 positive labels respectively and must not support strong
stability claims. There is no frozen-validation September/October cohort.

## Process flows and overlap

Validation positives for price/quantity/goods-cancellation/invoice-cancellation:

| Frozen flow type | Train cases / validation cases | Train positive counts (P/Q/G/I) | Validation positive counts (P/Q/G/I) |
|---|---:|---:|---:|
| 3-way match, invoice before GR | 47,115 / 37,060 | 933 / 1,105 / 184 / 591 | 424 / 796 / 131 / 333 |
| 3-way match, invoice after GR | 3,436 / 2,591 | 41 / 97 / 86 / 28 | 14 / 43 / 39 / 15 |
| Consignment | 2,725 / 2,788 | 0 / 71 / 42 / 0 | 0 / 76 / 26 / 0 |
| 2-way match | 132 / 93 | 1 / 0 / 0 / 4 | 2 / 0 / 0 / 1 |

Flow-specific prevalence and all transition/monthly distributions are in the
audit JSON. Flow is descriptive, using the original frozen flow feature; no new
retrospective fields were admitted. Price and invoice cancellations concentrate
in invoice-before-GR cases; goods cancellations also occur in other flows.

338 training and 111 validation cases have multiple target types. Pairwise
intersections (train/validation): price+quantity 193/42; price+goods cancellation
10/18; price+invoice cancellation 22/3; quantity+goods cancellation 34/27;
quantity+invoice cancellation 31/18; both cancellations 68/9. Pairwise sums
can count triple-target cases more than once. Repeated events do not multiply
case-level labels.

## Interpretation limits and files

AP values for different labels are not directly comparable to the old combined
AP 0.2495: prevalence and outcomes differ. Use the prevalence baseline and the
same-label global comparator. Better event prediction does not demonstrate harm,
causality, calibrated probabilities or avoidable rework. Do not OR/sum these
uncalibrated model scores to claim a combined probability.

The full metric table and methodology are in v3_event_specific_targets_report.md;
counts/distributions in v3_event_specific_targets_audit.json; model measurements
in v3_event_specific_targets_results.json. Code: src/features/event_targets_v3.py
and src/models/train_event_targets_v3.py. Labels/models/scores are new private,
Git-ignored files under data/processed/v3_event_specific_targets/.

Validation has been repeatedly reused and the prior test inspected historically.
These findings are exploratory, not independent confirmation. No held-out test
labels, existing-asset edits, commits or pushes. Stop after this controlled run.
