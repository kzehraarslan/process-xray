"""BPI 2019 XES -> data/processed/events_clean.parquet (şema: docs/schema_events.md v0.1)

- Satır silinmez; sorunlu kayıtlar bayrakla işaretlenir.
- event_order = XES dosya sırası (zamandan türetilmez).
- Çıktı deterministiktir; içerik özeti (hash) iki çalıştırmada aynı olmalıdır.
Ek çıktı: reports/prepare_report.md
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
XES_PATH = ROOT / "data" / "raw" / "BPI_Challenge_2019.xes"
OUT_PARQUET = ROOT / "data" / "processed" / "events_clean.parquet"
OUT_REPORT = ROOT / "reports" / "prepare_report.md"

EXPECTED_EVENTS = 1_595_923
EXPECTED_CASES = 251_734
EXPECTED_DUP = 132_748  # reports/quality_report.csv ile karşılaştırma

LOW = pd.Timestamp("2015-01-01", tz="UTC")
HIGH = pd.Timestamp("2021-01-01", tz="UTC")

# trace anahtarı -> çıktı kolonu
TRACE_MAP = {
    "Purchasing Document": "purchase_document_id",
    "Item": "item",
    "Item Category": "flow_type",
    "Document Type": "document_type",
    "Company": "company",
    "Vendor": "vendor",
    "Item Type": "item_type",
    "Spend area text": "spend_area",
    "Sub spend area text": "sub_spend_area",
    "Spend classification text": "spend_classification",
    "Source": "source_system",
    "GR-Based Inv. Verif.": "gr_based_inv_verif",
    "Goods Receipt": "goods_receipt_flag",
}
BOOL_COLS = ["gr_based_inv_verif", "goods_receipt_flag"]
STR_TRACE_COLS = [c for c in TRACE_MAP.values() if c not in BOOL_COLS]


def local(tag):
    return etree.QName(tag).localname


def read_xes():
    cols = {k: [] for k in
            ["case_id", "activity", "event_time", "user", "resource", "cum_net_worth_eur"]
            + list(TRACE_MAP.values())}
    events = []
    n_traces = 0
    t0 = time.time()
    ctx = etree.iterparse(str(XES_PATH), events=("end",),
                          tag=("{*}event", "{*}trace"), huge_tree=True)
    for _, elem in ctx:
        if local(elem.tag) == "event":
            rec = {c.get("key"): c.get("value") for c in elem}
            events.append((rec.get("concept:name"), rec.get("time:timestamp"),
                           rec.get("User"), rec.get("org:resource"),
                           rec.get("Cumulative net worth (EUR)")))
            elem.clear()
            continue
        # trace sonu
        attrs = {}
        for c in elem:
            if local(c.tag) != "event":
                attrs[c.get("key")] = c.get("value")
        cid = attrs.get("concept:name")
        tvals = {TRACE_MAP[k]: attrs.get(k) for k in TRACE_MAP}
        for e in events:
            cols["case_id"].append(cid)
            cols["activity"].append(e[0])
            cols["event_time"].append(e[1])
            cols["user"].append(e[2])
            cols["resource"].append(e[3])
            cols["cum_net_worth_eur"].append(e[4])
            for k, v in tvals.items():
                cols[k].append(v)
        events = []
        n_traces += 1
        elem.clear()
        while elem.getprevious() is not None:
            del elem.getparent()[0]
        if n_traces % 50_000 == 0:
            print(f"{n_traces} vaka, {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(cols), n_traces


def to_bool(s):
    m = s.map({"true": True, "false": False})
    if m.isna().any():
        raise ValueError(f"Beklenmeyen boolean değer: {s[m.isna()].unique()[:5]}")
    return m.astype(bool)


def main():
    t0 = time.time()
    df, n_traces = read_xes()
    n_raw = len(df)

    # tipler
    df["event_time"] = pd.to_datetime(df["event_time"], format="ISO8601", utc=True)
    df["event_time"] = df["event_time"].astype("datetime64[ns, UTC]")
    df["cum_net_worth_eur"] = pd.to_numeric(df["cum_net_worth_eur"]).astype("float64")
    for c in BOOL_COLS:
        df[c] = to_bool(df[c])
    for c in ["activity", "user", "resource"] + STR_TRACE_COLS:
        df[c] = df[c].astype("category")

    # dosya sırası (satırlar zaten dosya sırasında)
    df["event_order"] = (df.groupby("case_id", sort=False).cumcount() + 1).astype("int32")

    # bayraklar
    df["time_suspect"] = (df["event_time"] < LOW) | (df["event_time"] >= HIGH)

    g = df.groupby("case_id", sort=False)
    prev_t, prev_a = g["event_time"].shift(1), g["activity"].shift(1)
    next_t, next_a = g["event_time"].shift(-1), g["activity"].shift(-1)
    act = df["activity"].astype(object)
    amb_prev = (prev_t == df["event_time"]) & (prev_a.astype(object) != act)
    amb_next = (next_t == df["event_time"]) & (next_a.astype(object) != act)
    df["order_ambiguous"] = (amb_prev | amb_next).fillna(False).astype(bool)

    df["is_exact_duplicate"] = df.duplicated(
        subset=["case_id", "activity", "event_time", "user", "resource", "cum_net_worth_eur"],
        keep="first")

    order = ["case_id", "event_order", "activity", "event_time", "user", "resource",
             "cum_net_worth_eur", "purchase_document_id", "item", "flow_type",
             "document_type", "company", "vendor", "item_type", "spend_area",
             "sub_spend_area", "spend_classification", "source_system",
             "gr_based_inv_verif", "goods_receipt_flag",
             "time_suspect", "order_ambiguous", "is_exact_duplicate"]
    df = df[order]

    # null kontrolü (şema: null yok)
    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, engine="pyarrow", index=False)

    # içerik özeti (determinizm kontrolü)
    h = pd.util.hash_pandas_object(df.astype({c: "object" for c in
                                   df.select_dtypes("category").columns}), index=False)
    digest = int(np.sum(h.values, dtype=np.uint64))

    n_cases = df["case_id"].nunique()
    flow_counts = df.drop_duplicates("case_id")["flow_type"].value_counts()

    L = ["# Hazırlama Raporu (events_clean.parquet v0.1)\n"]
    L.append(f"- Çıktı: `data/processed/events_clean.parquet` (Git'e eklenmez)")
    L.append(f"- Süre: {time.time()-t0:.0f} sn")
    L.append(f"- İçerik özeti (determinizm): `{digest}`\n")
    L.append("## Ham -> temiz fark\n")
    L.append("| Ölçü | Ham | Temiz | Fark |\n|---|---|---|---|")
    L.append(f"| Olay satırı | {EXPECTED_EVENTS:,} | {len(df):,} | {len(df)-EXPECTED_EVENTS:+,} |")
    L.append(f"| Vaka | {EXPECTED_CASES:,} | {n_cases:,} | {n_cases-EXPECTED_CASES:+,} |")
    L.append("\nSatır silinmemiştir; fark 0 olmalıdır.\n")
    L.append("## Bayraklar\n")
    L.append("| Bayrak | Olay | Vaka |\n|---|---|---|")
    for f in ["time_suspect", "order_ambiguous", "is_exact_duplicate"]:
        L.append(f"| {f} | {int(df[f].sum()):,} | {df.loc[df[f], 'case_id'].nunique():,} |")
    L.append(f"\nKalite raporu ile karşılaştırma: tam kopya beklenen {EXPECTED_DUP:,}, "
             f"bulunan {int(df['is_exact_duplicate'].sum()):,}.\n")
    L.append("## flow_type (Item Category) dağılımı, vaka bazında\n")
    L.append("| Değer | Vaka |\n|---|---|")
    for k, v in flow_counts.items():
        L.append(f"| {k} | {v:,} |")
    L.append("\n## Null içeren kolonlar\n")
    L.append("Yok." if nulls.empty else "\n".join(f"- {k}: {v:,}" for k, v in nulls.items()))
    OUT_REPORT.parent.mkdir(exist_ok=True)
    OUT_REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")

    print(f"Satır: {len(df):,} (ham {EXPECTED_EVENTS:,}), vaka: {n_cases:,} (ham {EXPECTED_CASES:,})")
    print(f"Bayraklar: " + ", ".join(f"{f}={int(df[f].sum()):,}" for f in
          ["time_suspect", "order_ambiguous", "is_exact_duplicate"]))
    print(f"Null içeren kolon: {len(nulls)}")
    print(f"İçerik özeti: {digest}")
    print(f"Bitti ({time.time()-t0:.0f} sn)")


if __name__ == "__main__":
    main()