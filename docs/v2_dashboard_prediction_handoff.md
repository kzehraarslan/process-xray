# V2 predictions handoff for Göksel

Use the approved V2 Random Forest for this dashboard demo. V3 CatBoost remains
experimental and is not included in this CSV or the approved inference path.

## Files and schema

| File | Purpose |
|---|---|
| `data/samples/predictions_v2_demo.csv` | Ready-to-display predictions, 75 rows; no model required to view |
| `data/samples/prefix_features_v2_demo.parquet` | Existing 75-case label-free V2 feature input |
| `data/processed/best_baseline_model_v2.joblib` | Approved fitted Random Forest Pipeline; outside Git |
| `examples/export_predictions_v2_demo.py` | Reproducible inference-only exporter; refuses overwrites |
| `reports/predictions_v2_demo_verification.json` | Checksums, runtime and exact-parity verification |

CSV columns, exactly in this order:

| Column | Meaning / type |
|---|---|
| `case_id` | Original anonymized case ID; read as string |
| `prediction_time` | Second-event timestamp, ISO 8601 with UTC offset |
| `risk_score` | Uncalibrated positive-class model score, finite float in [0,1] |
| `model_version` | `v2_random_forest` |

The score concerns the established 60-day target. The CSV deliberately has only
these four columns: no labels, future events, evaluation results, raw resources,
vendors, companies, amounts, or other sensitive business metadata. No index
column or invented display fields are exported. Case order matches the Parquet.
These are historical demonstration cases, not an independent performance test.

## Run a CSV-only Streamlit preview

Run from repository root in the teammate's existing Streamlit environment.
Save this small example to a temporary file such as `/tmp/v2_csv_preview.py`;
it does not require editing the dashboard or loading/training any model:

```python
from pathlib import Path
import pandas as pd
import streamlit as st

csv = Path.cwd() / "data/samples/predictions_v2_demo.csv"
df = pd.read_csv(csv, dtype={"case_id": "string"},
                 converters={"risk_score": float})
df["prediction_time"] = pd.to_datetime(df["prediction_time"], utc=True)
st.caption("Uncalibrated 60-day model scores; values are not probabilities.")
st.dataframe(df, hide_index=True)
```

```sh
.venv/bin/python -m streamlit run /tmp/v2_csv_preview.py
```

The pandas load and Arrow dataframe payload were verified. The actual Streamlit
UI was not executed; Göksel's app is absent locally and was not modified. Use
`requirements-dashboard.txt` if setting up a UI environment. Display decimal
scores (optionally rounded for display only), never probability percentages or
unvalidated low/medium/high bands. Any review rank belongs in a separate display
frame and is relative to the selected cohort.

## Reproduce inference without retraining

Use Python 3.12 and the pinned `requirements-inference.txt` (not the research
CatBoost requirements). This export was generated under Python 3.12.16;
scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5 and joblib 1.6.0.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-inference.txt
# Choose unused destinations; the exporter never overwrites an existing file.
.venv/bin/python -B examples/export_predictions_v2_demo.py \
  --output /tmp/predictions_v2_demo_check.csv \
  --verification /tmp/predictions_v2_demo_check.json
```

On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe` and
choose Windows temporary paths; the backslash line-continuation example is for
POSIX shells, so run it as one line in PowerShell.

The trusted model must already exist at the path above. Its approved SHA-256 is
`82c1763cd40e24bbc12f3f3b801dd519db99d2b1c7c4529721d1ffd14c456bcd`.
The feature Parquet SHA-256 is
`2584540d20f1b194b67d3842a1b75d529eb0b49c0752892cf76572438cf92deb`.
Obtain the model through release `ml-v2-baseline-0.1.0`; access was unresolved
(404 through the connector) at the freeze. A CSV-only preview needs no artifact
or scikit-learn, but regeneration needs the trusted binary. See the existing
[asset/setup guide](streamlit_ml_handoff.md).

The exporter verifies input checksums and the exact 23-feature approved Pipeline,
then calls the existing prepared-case adapter. It independently calls the fitted
Pipeline on the original ordered features and checks exact score equality.
A sequential joblib backend avoids nondeterministic RF summation order without
changing fitted model parameters or the binary. CSV uses 17 significant digits;
Python float conversion on reload preserves bitwise binary64 equality. Other
parallel backends/parsers can differ by a few ULPs; use the documented path for
exact reproduction. Full precision is retained even if the UI rounds display.

## Verification and integration status

All 75 unique cases, original timestamps and order were retained; no missing
values; scores finite within [0,1]. CSV/direct Pipeline maximum absolute score
difference is exactly 0.0, including both authentic empty spend-area cases.
Repeated generation is byte-identical. The verification JSON records the CSV
checksum. The targeted exporter/inference tests pass: 41 tests, no warnings.

Ready now: load the CSV into a dataframe and display it. Remaining blockers are
teammate UI/runtime verification and remote model-release access for regenerating
scores elsewhere. V3 scientific/promotion work does not block this approved V2
CSV preview. No model training, held-out-label access, dashboard edits, commits
or pushes were performed.
