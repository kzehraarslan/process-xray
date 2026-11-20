"""Ham BPI 2019 XES dosyasında veri kalitesi / sıralama denetimi.

Çıktılar:
  reports/quality_report.csv   -> özet sayılar (her kontrol için bir satır)
  reports/quality_examples.csv -> uç tarihli vakalardan örnekler
Ham veri üzerinde silme/düzeltme yapılmaz; sadece sayılır.
"""
from collections import Counter
from pathlib import Path
import csv
import time

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
XES_PATH = ROOT / "data" / "raw" / "BPI_Challenge_2019.xes"
OUT_SUMMARY = ROOT / "reports" / "quality_report.csv"
OUT_EXAMPLES = ROOT / "reports" / "quality_examples.csv"

# Beklenen aralık dışı sayılacak zaman damgaları (ISO metin, sözlük sırası = zaman sırası)
LOW = "2015-01-01"
HIGH = "2021-01-01"
MAX_EXAMPLES = 200


def local(tag):
    return etree.QName(tag).localname


def main():
    t0 = time.time()
    n_traces = 0
    n_events = 0

    out_events = 0
    out_cases = 0
    tie_events = 0          # bir önceki olayla aynı zaman damgalı olay
    tie_cases = 0
    tie_diff_act = 0        # aynı zaman damgalı ama farklı faaliyet (sıra belirsizliği)
    tie_diff_cases = 0
    dup_events = 0          # vaka içinde tamamen aynı olay kopyaları
    dup_cases = 0
    single_event_cases = 0
    over_100_cases = 0
    first_act = Counter()
    sizes = []              # (olay sayısı, case_id)
    examples = []

    context = etree.iterparse(
        str(XES_PATH), events=("end",), tag=("{*}event", "{*}trace"), huge_tree=True
    )
    events = []
    for _, elem in context:
        name = local(elem.tag)
        if name == "event":
            rec = {}
            for child in elem:
                rec[child.get("key")] = child.get("value")
            events.append(
                (
                    rec.get("concept:name"),
                    rec.get("time:timestamp"),
                    rec.get("User"),
                    rec.get("org:resource"),
                    rec.get("Cumulative net worth (EUR)"),
                )
            )
            elem.clear()
            continue

        # trace sonu
        n_traces += 1
        cid = None
        for child in elem:
            if local(child.tag) == "event":
                continue
            if child.get("key") == "concept:name":
                cid = child.get("value")
        n = len(events)
        n_events += n
        sizes.append((n, cid))
        if n == 1:
            single_event_cases += 1
        if n > 100:
            over_100_cases += 1
        if n:
            first_act[events[0][0]] += 1

        # aralık dışı zaman damgası
        bad = [e for e in events if e[1] and (e[1] < LOW or e[1] >= HIGH)]
        if bad:
            out_events += len(bad)
            out_cases += 1
            for e in bad:
                if len(examples) < MAX_EXAMPLES:
                    examples.append((cid, e[0], e[1], "aralik_disi_zaman"))

        # aynı zaman damgalı ardışık olaylar
        t_ev = t_diff = 0
        for prev, cur in zip(events, events[1:]):
            if prev[1] == cur[1]:
                t_ev += 1
                if prev[0] != cur[0]:
                    t_diff += 1
        if t_ev:
            tie_events += t_ev
            tie_cases += 1
        if t_diff:
            tie_diff_act += t_diff
            tie_diff_cases += 1

        # tamamen aynı olay kopyaları
        c = Counter(events)
        d = sum(v - 1 for v in c.values() if v > 1)
        if d:
            dup_events += d
            dup_cases += 1

        events = []
        elem.clear()
        while elem.getprevious() is not None:
            del elem.getparent()[0]
        if n_traces % 50_000 == 0:
            print(f"{n_traces} vaka, {time.time()-t0:.0f}s", flush=True)

    sizes.sort(reverse=True)
    top = sizes[:10]

    rows = [
        ("toplam_olay", "Okunan toplam olay", n_events, n_traces,
         "bilgi", ""),
        ("zaman_aralik_disi", f"Zaman damgası < {LOW} veya >= {HIGH}", out_events, out_cases,
         "karar_bekliyor", "Silinmedi/duzeltilmedi; ornekler quality_examples.csv"),
        ("ayni_zaman_ardisik", "Aynı vakada bir önceki olayla aynı zaman damgası", tie_events, tie_cases,
         "dosya_sirasi_kullanilacak", "event_order = XES dosya sirasi; sira belirsizligi isaretlenecek"),
        ("ayni_zaman_farkli_faaliyet", "Aynı zaman damgası + farklı faaliyet (sıra belirsiz)", tie_diff_act, tie_diff_cases,
         "isaretlenecek", "Belirsiz siralama bayragi"),
        ("tam_kopya_olay", "Vaka içinde tüm alanları aynı olay kopyası (fazladan kopya sayısı)", dup_events, dup_cases,
         "silinmedi", "Is anlami (kismi mal kabulu vb.) dogrulanmadan silinmeyecek"),
        ("tek_olayli_vaka", "Yalnızca 1 olayı olan vaka", single_event_cases, single_event_cases,
         "bilgi", ""),
        ("100_ustu_olayli_vaka", "100'den fazla olayı olan vaka", "", over_100_cases,
         "bilgi", ""),
    ]
    for n, cid in top:
        rows.append(("en_uzun_vaka", f"case_id={cid}", n, 1, "bilgi", ""))
    for a, cnt in first_act.most_common(5):
        rows.append(("ilk_faaliyet", a, cnt, cnt, "bilgi", "vakanin ilk olayi"))

    OUT_SUMMARY.parent.mkdir(exist_ok=True)
    with open(OUT_SUMMARY, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["check", "description", "events_affected", "cases_affected", "action", "note"])
        w.writerows(rows)
    with open(OUT_EXAMPLES, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "activity", "timestamp", "issue"])
        w.writerows(examples)
    print(f"Bitti ({time.time()-t0:.0f} sn). {OUT_SUMMARY}")


if __name__ == "__main__":
    main()