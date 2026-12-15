"""Create PR Item -> Create PO Item oranının aylık kırılımı (kaynak değişimi araştırması)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_parquet(ROOT / "data" / "processed" / "events_clean.parquet")
for c in df.select_dtypes("category").columns:
    df[c] = df[c].astype(object)

PO, PR = "Create Purchase Order Item", "Create Purchase Requisition Item"
df = df.sort_values(["case_id", "event_order"])

po = df[df.activity == PO].drop_duplicates("case_id")[
    ["case_id", "event_order", "event_time", "flow_type", "source_system",
     "document_type", "company", "spend_area", "item_type"]]
po = po.rename(columns={"event_order": "po_order", "event_time": "po_time"})
pr_first = df[df.activity == PR].groupby("case_id")["event_order"].min().rename("pr_order")
po = po.join(pr_first, on="case_id")
po["pr_before"] = po.pr_order.notna() & (po.pr_order < po.po_order)
po["month"] = po.po_time.dt.strftime("%Y-%m")

m = po[(po.month >= "2018-06") & (po.month <= "2018-12")]
print("Aylık PR->PO oranı (PO ayına göre):")
print(m.groupby("month").pr_before.agg(["sum", "size", "mean"]).round(4))

for col in ["flow_type", "source_system", "document_type", "company", "spend_area", "item_type"]:
    print(f"\n--- {col}: aylık PO sayısı ---")
    print(pd.crosstab(m[col], m.month).head(12))
    print(f"--- {col}: aylık PR öncesi oranı ---")
    print(m.pivot_table(index=col, columns="month", values="pr_before", aggfunc="mean").round(3).head(12))