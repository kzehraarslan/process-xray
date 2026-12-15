"""Ham XES'ten (parquet'e bakmadan) Create PR Item olaylarının aylık sayısı."""
from collections import Counter
from pathlib import Path
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
XES = ROOT / "data" / "raw" / "BPI_Challenge_2019.xes"
PR = "Create Purchase Requisition Item"
utc, n_pr = Counter(), 0

for _, ev in etree.iterparse(str(XES), events=("end",), tag="{*}event", huge_tree=True):
    rec = {c.get("key"): c.get("value") for c in ev}
    if rec.get("concept:name") == PR:
        n_pr += 1
        utc[rec["time:timestamp"][:7]] += 1
    ev.clear()

print("Toplam PR olayı (ham):", n_pr)
for m in sorted(utc):
    if "2018-01" <= m <= "2019-02":
        print(m, utc[m])