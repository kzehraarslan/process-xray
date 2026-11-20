"""events_clean.parquet -> data/samples/events_sample.csv

Seçim kuralı (deterministik, seed=42):
- Her flow_type için 100 vaka rastgele seçilir (2-way match'te 100 vaka var).
- Yalnızca 2..60 olaylı vakalar aday (çok kısa/uzun uçlar dışarıda tutulur).
- Ek: time_suspect, order_ambiguous ve is_exact_duplicate içeren birer kaç vaka da dahil edilir (en fazla 10'ar).
Seçilen vakaların TÜM olayları alınır; satırlar parçalanmaz.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "processed" / "events_clean.parquet"
OUT = ROOT / "data" / "samples" / "events_sample.csv"
SEED = 42

df = pd.read_parquet(SRC)
for c in df.select_dtypes("category").columns:
    df[c] = df[c].astype(object)

case = df.groupby("case_id", sort=True).agg(
    n=("event_order", "size"),
    flow_type=("flow_type", "first"),
    sus=("time_suspect", "any"),
    amb=("order_ambiguous", "any"),
    dup=("is_exact_duplicate", "any"),
)
cand = case[(case.n >= 2) & (case.n <= 60)]

ids = []
for ft, grp in cand.groupby("flow_type"):
    ids += grp.sample(n=min(100, len(grp)), random_state=SEED).index.tolist()
for col in ["sus", "amb", "dup"]:
    sub = case[case[col] & (case.n <= 60)]
    ids += sub.sample(n=min(10, len(sub)), random_state=SEED).index.tolist()

ids = sorted(set(ids))
out = df[df["case_id"].isin(ids)].sort_values(["case_id", "event_order"])
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False, encoding="utf-8")
print(f"{len(ids)} vaka, {len(out)} olay -> {OUT}")
print(out.groupby('flow_type')['case_id'].nunique())