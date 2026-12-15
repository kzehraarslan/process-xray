from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_parquet(ROOT / "data" / "processed" / "events_clean.parquet",
                     columns=["case_id", "activity", "event_time", "event_order", "time_suspect"])
df["activity"] = df["activity"].astype(object)
PO, PR = "Create Purchase Order Item", "Create Purchase Requisition Item"

pr = df[df.activity == PR].groupby("case_id").event_time.min().rename("pr_time")
po = df[df.activity == PO].drop_duplicates("case_id").set_index("case_id").event_time.rename("po_time")
j = pd.concat([pr, po], axis=1, join="inner")
j["lag_days"] = (j.po_time - j.pr_time).dt.days
j["pr_month"] = j.pr_time.dt.strftime("%Y-%m")
j["po_month"] = j.po_time.dt.strftime("%Y-%m")

print("PR olayı sayısı, PR ayına göre:")
print(j.pr_month.value_counts().sort_index().loc["2018-01":"2019-02"])
print("\nSadece PO'su Eylül 2018 olan vakalar, PR ayı dağılımı:")
print(j[j.po_month == "2018-09"].pr_month.value_counts().sort_index())
print("\nPR->PO gecikmesi (gün), PO ayına göre:")
print(j.groupby("po_month").lag_days.describe().loc["2018-06":"2018-12"].round(1))