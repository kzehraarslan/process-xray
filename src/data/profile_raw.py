"""Ham BPI 2019 XES dosyasının akışlı (streaming) profili.

Çıktı: reports/data_profile.md
Dosyayı belleğe tamamen yüklemez; trace/event'leri tek tek okuyup siler.
Ham veri üzerinde hiçbir temizleme veya filtreleme yapılmaz.
"""
from collections import Counter, defaultdict
from pathlib import Path
import time

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
XES_PATH = ROOT / "data" / "raw" / "BPI_Challenge_2019.xes"
OUT_PATH = ROOT / "reports" / "data_profile.md"

OFFICIAL = {
    "Olay kaydı": 1_595_923,
    "Vaka (satın alma kalemi)": 251_734,
    "Satın alma belgesi": 76_349,
    "Faaliyet türü": 42,
}


def local(tag):
    return etree.QName(tag).localname


def main():
    t0 = time.time()
    n_events = 0
    n_traces = 0
    activities = Counter()
    event_key_present = Counter()
    event_key_types = defaultdict(Counter)
    trace_key_present = Counter()
    trace_key_types = defaultdict(Counter)
    case_ids = set()
    docs = set()
    null_case_id = 0
    null_activity = 0
    null_timestamp = 0
    ts_min, ts_max = None, None
    events_per_trace = Counter()
    ev_in_trace = 0
    last_ts = None
    decreasing_traces = 0
    trace_decreasing = False
    same_ts_pairs = 0

    context = etree.iterparse(
        str(XES_PATH), events=("end",), tag=("{*}event", "{*}trace"), huge_tree=True
    )
    for _, elem in context:
        name = local(elem.tag)
        if name == "event":
            n_events += 1
            ev_in_trace += 1
            act, ts = None, None
            for child in elem:
                key = child.get("key")
                event_key_present[key] += 1
                event_key_types[key][local(child.tag)] += 1
                if key == "concept:name":
                    act = child.get("value")
                elif key == "time:timestamp":
                    ts = child.get("value")
            if not act:
                null_activity += 1
            else:
                activities[act] += 1
            if not ts:
                null_timestamp += 1
            else:
                if ts_min is None or ts < ts_min:
                    ts_min = ts
                if ts_max is None or ts > ts_max:
                    ts_max = ts
                if last_ts is not None:
                    if ts < last_ts:
                        trace_decreasing = True
                    elif ts == last_ts:
                        same_ts_pairs += 1
                last_ts = ts
            elem.clear()
        else:  # trace
            n_traces += 1
            cid = None
            for child in elem:
                if local(child.tag) == "event":
                    continue
                key = child.get("key")
                trace_key_present[key] += 1
                trace_key_types[key][local(child.tag)] += 1
                if key == "concept:name":
                    cid = child.get("value")
                elif key == "Purchasing Document":
                    docs.add(child.get("value"))
            if not cid:
                null_case_id += 1
            else:
                case_ids.add(cid)
            events_per_trace[ev_in_trace] += 1
            if trace_decreasing:
                decreasing_traces += 1
            ev_in_trace = 0
            last_ts = None
            trace_decreasing = False
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
            if n_traces % 25_000 == 0:
                print(f"{n_traces} vaka, {n_events} olay, {time.time()-t0:.0f}s", flush=True)

    # --- rapor ---
    L = []
    L.append("# Ham Veri Profili (BPI Challenge 2019)\n")
    L.append("Bu profil **ham** dosyadan çıkarılmıştır; temizleme veya filtre uygulanmamıştır.\n")
    L.append(f"- Dosya: `data/raw/{XES_PATH.name}` ({XES_PATH.stat().st_size} bayt)")
    L.append(f"- Okuma süresi: {time.time()-t0:.0f} sn\n")
    L.append("## Sayımlar ve resmi değerler\n")
    L.append("| Ölçü | Sayılan | Resmi |\n|---|---|---|")
    counted = {
        "Olay kaydı": n_events,
        "Vaka (satın alma kalemi)": len(case_ids),
        "Satın alma belgesi": len(docs),
        "Faaliyet türü": len(activities),
    }
    for k, v in counted.items():
        L.append(f"| {k} | {v:,} | {OFFICIAL[k]:,} |")
    L.append(f"\n- Trace (vaka) elemanı sayısı: {n_traces:,}")
    L.append(f"- Benzersiz vaka kimliği: {len(case_ids):,}")
    L.append(f"- Vaka kimliği boş trace: {null_case_id}")
    L.append(f"- Faaliyet adı boş olay: {null_activity}")
    L.append(f"- Zaman damgası boş olay: {null_timestamp}")
    L.append(f"- Zaman aralığı (ham metin): {ts_min} → {ts_max}")
    L.append(f"- Dosya sırasında zamanı geriye giden olay içeren vaka: {decreasing_traces:,}")
    L.append(f"- Aynı vakada ardışık, aynı zaman damgalı olay çifti: {same_ts_pairs:,}\n")
    L.append("## Vaka başına olay sayısı\n")
    sizes = sorted(events_per_trace.items())
    total = sum(events_per_trace.values())
    mean = sum(k * v for k, v in sizes) / total if total else 0
    L.append(f"- En az: {sizes[0][0]}, en çok: {sizes[-1][0]}, ortalama: {mean:.2f}\n")
    L.append("## Faaliyetler (sıklığa göre)\n")
    L.append("| Faaliyet | Olay sayısı |\n|---|---|")
    for a, c in activities.most_common():
        L.append(f"| {a} | {c:,} |")
    L.append("\n## Olay nitelikleri\n")
    L.append("| Nitelik | Tür | Dolu olay | Doluluk |\n|---|---|---|---|")
    for k, c in event_key_present.most_common():
        types = ", ".join(event_key_types[k])
        L.append(f"| {k} | {types} | {c:,} | {c/n_events:.2%} |")
    L.append("\n## Vaka nitelikleri\n")
    L.append("| Nitelik | Tür | Dolu trace | Doluluk |\n|---|---|---|---|")
    for k, c in trace_key_present.most_common():
        types = ", ".join(trace_key_types[k])
        L.append(f"| {k} | {types} | {c:,} | {c/n_traces:.2%} |")
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Bitti. Rapor: {OUT_PATH}")


if __name__ == "__main__":
    main()