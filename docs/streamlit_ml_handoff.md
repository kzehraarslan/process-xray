# Process X-Ray V2: Streamlit ML integration handoff

Use the existing fitted Random Forest Pipeline to score prepared cases. The
model predicts a defined change/cancellation event within 60 days after the
second event. This handoff does not retrain the model or regenerate features.

## 1. Runtime and installation

The inference runtime was verified with **CPython 3.12.0**. Keep the integration
checkout, including the adapter and example; the model release is an artifact
source, not a replacement for this checkout. Run commands from the repository
root so `src` and `examples` are importable.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-inference.txt
```

On Windows, use a Python 3.12 interpreter to create the environment and replace
`.venv/bin/python` with `.venv\Scripts\python.exe`.
The checksum examples below use POSIX shell heredocs. In PowerShell, save the
Python code inside each example to a `.py` file and run it with that interpreter.

[requirements-inference.txt](../requirements-inference.txt) pins the ML runtime
and Parquet dependencies separately from data preparation/training tools. Use
these versions with the serialized model, particularly scikit-learn 1.9.1,
NumPy 2.5.5, pandas 3.1.1, joblib 1.6.0 and PyArrow 26.0.1.

For widget/chart integration, additionally install:

```sh
.venv/bin/python -m pip install -r requirements-dashboard.txt
```

The optional pins are [Streamlit 1.68.0](https://pypi.org/project/streamlit/1.68.0/)
and [Plotly 7.2.0](https://pypi.org/project/plotly/7.2.0/); their published Python
and dependency constraints accept this inference runtime. The command-line
flow is tested independently of those optional UI packages. The teammate's app
is not in this checkout, so its UI integration still needs verification.

## 2. Obtain the trusted model artifact

1. Sign in with repository access and open release
   [ml-v2-baseline-0.1.0](https://github.com/kzehraarslan/process-xray/releases/tag/ml-v2-baseline-0.1.0).
2. Download the fitted model binary from the release assets. The automatically
   generated source-code archives are not the model. The remote asset listing
   could not be inspected from this environment, so no remote filename is
   assumed here; ask the repository owner for release access if needed.
3. Place the trusted fitted `.joblib` file at
   `data/processed/best_baseline_model_v2.joblib` (create the directory if needed).
   A different path can be passed to the adapter or CLI.
4. Verify the exact artifact used for this handoff before loading it:

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib
path = Path("data/processed/best_baseline_model_v2.joblib")
actual = hashlib.sha256(path.read_bytes()).hexdigest()
expected = "82c1763cd40e24bbc12f3f3b801dd519db99d2b1c7c4529721d1ffd14c456bcd"
assert actual == expected, f"Unexpected model checksum: {actual}"
print("Model checksum verified:", actual)
PY
```

The expected file is 10,573,179 bytes. A differing checksum requires checking the
artifact with the project owner; do not silently replace the model or retrain
it. Load only trusted joblib artifacts. The model and complete dataset remain
outside Git.

## 3. Prepared demo cases and provenance

Use [prefix_features_v2_demo.parquet](../data/samples/prefix_features_v2_demo.parquet).
It contains **75 eligible test-period cases**, with `case_id`, UTC
`prediction_time`, and the original 23 engineered features. Its 25 columns
include **two** authentic exact empty-string `featA_spend_area` cases. Prediction
times range from **2018-10-01 03:12 UTC** to **2018-11-17 23:27 UTC**. It contains
no training labels, label availability timestamps or other future-outcome fields.

The 22,733-byte Parquet file has SHA-256
`2584540d20f1b194b67d3842a1b75d529eb0b49c0752892cf76572438cf92deb`.

The source is the existing full `data/processed/prefix_features_v2.parquet`,
prepared from [BPI Challenge 2019](data_source.md), not a truncated event log.
Selection filters prediction times from **2018-10-01
00:00 UTC** and requires the existing 60-day window to end by **2019-01-17
00:00 UTC**. Candidates are sorted by prediction time, then case ID. The first
empty spend-area case is reserved; 74 evenly spaced positions are selected from
the remaining sorted candidates, then the final sample is sorted again. No
labels or model scores influence selection.

[The sample manifest](../data/samples/prefix_features_v2_demo.metadata.json)
records source and sample SHA-256 checksums, exact row/empty-category counts,
date range, feature order, selection algorithm and serialization versions.
Only unused categorical dictionary entries are pruned; feature values remain
unchanged. Verify the delivered sample bytes with:

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib
import json
sample = Path("data/samples/prefix_features_v2_demo.parquet")
manifest = json.loads(sample.with_suffix(".metadata.json").read_text())
assert hashlib.sha256(sample.read_bytes()).hexdigest() == manifest["sample"]["sha256"]
print("Sample checksum verified")
PY
```

To reproduce it from the existing full prepared table with the pinned runtime:

```sh
.venv/bin/python -B -m src.data.make_v2_demo_sample
```

The sample is a demonstration selection, not a new evaluation dataset or an
estimate of operational event prevalence. Labels are excluded, so the dashboard
cannot derive accuracy, precision or recall from this sample; use the recorded
offline evaluation separately.

## 4. Single and batch scoring

```python
import pandas as pd
from examples.score_prepared_cases_v2 import DEMO_DATASET_PATH, dashboard_table
from src.models.prepared_cases_v2 import PreparedCaseAdapter

prepared = pd.read_parquet(DEMO_DATASET_PATH)
adapter = PreparedCaseAdapter.from_frame(prepared)  # model_path is configurable

single_result = adapter.predict_case(adapter.case_ids[0])
scored = adapter.predict_cases()  # one fitted Pipeline batch prediction
selected = adapter.predict_cases(list(adapter.case_ids[:5]))
dashboard_ready = dashboard_table(scored)
print(dashboard_ready.head())
```

Alternatively, load Parquet once with
`PreparedCaseAdapter(dataset_path=DEMO_DATASET_PATH, model_path=...)` and reuse the
adapter across selections. Required schema/order comes from the artifact's
`feature_names_in_`, checked against the V2 contract. Schema references are the
[V2 feature dictionary](../reports/feature_dictionary_v2.csv) and
[recorded training feature order](../reports/ml_baseline_metrics_v2.json).
Do not one-hot encode, scale, fill, round, cast integer features to floats, or
replace the empty spend-area string. The Pipeline owns preprocessing.

Batch output has six columns: `case_id`, `prediction_time`, `risk_score`,
`prediction_horizon_days`, `model_version`, and `score_calibrated`. Rows follow
table order, or the explicitly requested ID order. An empty selection returns
an empty scored table. Model metadata is currently horizon `60`, model
identifier `v2_random_forest`, and calibration flag `False`; this identifier
is not a release checksum or a semantic version number.

The runnable [CLI example](../examples/score_prepared_cases_v2.py) implements
prepared cases → batch inference → scored DataFrame → dashboard-ready output.
It prints results without writing artifacts; `--case-id` may be repeated and
`--dataset-path` / `--model-path` select alternate trusted files.

## 5. Connect the table to Streamlit and Plotly

This pattern can be adapted into the teammate's existing application. It does
not require changing the 23 model features or fabricating display data.

```python
import plotly.express as px
import streamlit as st
from examples.score_prepared_cases_v2 import DEMO_DATASET_PATH, dashboard_table
from src.models.predict_v2 import DEFAULT_MODEL_PATH
from src.models.prepared_cases_v2 import PreparedCaseAdapter

@st.cache_resource
def prepared_adapter(dataset_path, model_path):
    return PreparedCaseAdapter(dataset_path, model_path)

try:
    adapter = prepared_adapter(str(DEMO_DATASET_PATH), str(DEFAULT_MODEL_PATH))
    selected_ids = st.multiselect(
        "Prepared case IDs", adapter.case_ids, default=list(adapter.case_ids[:10])
    )
    display = dashboard_table(adapter.predict_cases(selected_ids))
except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

st.caption("Uncalibrated 60-day model scores. Review rank is within this selection.")
st.dataframe(display, hide_index=True, column_config={
    "risk_score": st.column_config.NumberColumn(
        "Uncalibrated 60-day score", format="%.4f"
    ),
    "review_priority_rank": "Review priority rank (selected cases)",
})
if not display.empty:
    figure = px.bar(
        display, x="case_id", y="risk_score",
        hover_data=["prediction_time", "review_priority_rank"],
        labels={"case_id": "Case ID", "risk_score": "Uncalibrated 60-day score"},
    )
    figure.update_yaxes(range=[0, 1], tickformat=".2f")
    st.plotly_chart(figure)
```

The pattern uses documented [resource caching](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource),
[table display](https://docs.streamlit.io/develop/api-reference/data/st.dataframe),
[Plotly display](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart)
and [bar charts](https://plotly.com/python/bar-charts/). Use versioned paths or
restart the app after replacing either asset: the adapter and model loader
cache loaded objects. Add any real non-model display fields after scoring,
joining separately by `case_id`; missing monetary/business data must remain
unavailable rather than being invented.

## 6. Error handling

| Error | Action |
|---|---|
| `FileNotFoundError` | Check the reported dataset/model path and install the required local asset. |
| `ValueError` for schema | Supply the V2 prepared table with all required feature columns; do not substitute the legacy sample. |
| `ValueError` for case IDs | Remove duplicate/missing IDs at the data source; do not silently choose one duplicate. |
| `KeyError` | The selected case ID is absent from this table. Refresh the selector. |
| `ValueError` for model inputs | Inspect the named case/feature. Do not coerce invalid input to make scoring succeed. |

Batch input validation completes before prediction; an invalid case fails the
batch rather than silently disappearing. Unknown or duplicate requested IDs are
also rejected. Keep these messages visible in the app and stop that scoring
operation, as shown above.

## 7. Score wording and review priority

`risk_score` is a **0–1 uncalibrated model score**, not an estimated event
probability. Display a decimal such as `0.3713` with the calibration notice;
never present it as a “37.13% chance.” The use of scikit-learn's `predict_proba`
method does not establish empirical probability calibration.

The initial demo should rank selected cases by decreasing score and label the
derived field **review priority rank (selected cases)**. Rank 1 is first in this
review queue; ties are ordered by case ID for reproducibility. Rank changes
with the selected cohort and is not a validated business category. No approved
low/medium/high thresholds exist. Adding such bands requires a separate
evaluation and business decision; the model's historical evaluation convention
does not authorize dashboard thresholds.

## 8. Verification

```sh
.venv/bin/python -m pip install pytest==9.2.0
.venv/bin/python -B -m pytest -p no:cacheprovider -q
.venv/bin/python -B tests/smoke_test_prepared_cases_v2.py --dataset-path data/samples/prefix_features_v2_demo.parquet
.venv/bin/python -B examples/score_prepared_cases_v2.py --limit 10
```

Unit tests use tiny fixtures independently of the large local dataset. The
separate smoke check uses the real sample and fitted artifact to compare batch,
individual, and direct Pipeline scores, including the authentic empty category.
