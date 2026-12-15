# events_clean.parquet Şeması (v0.1)

Kaynak: data/raw/BPI_Challenge_2019.xes (bkz. docs/data_source.md).
Satır = bir olay. Satır sırası: case_id, event_order. Ham değerler değiştirilmez.

| Kolon | Tip | Null | Açıklama |
|---|---|---|---|
| case_id | string | hayır | Trace concept:name (ör. 4507000647_00010) |
| event_order | int32 | hayır | Vaka içinde XES dosya sırası, 1'den başlar. Zamandan türetilmez |
| activity | string | hayır | Event concept:name |
| event_time | datetime64[ns, UTC] | hayır | time:timestamp, ham değer. Saat referansı UTC |
| user | string | hayır | Event "User" |
| resource | string | hayır | Event org:resource |
| cum_net_worth_eur | float64 | hayır | "Cumulative net worth (EUR)" |
| purchase_document_id | string | hayır | Trace "Purchasing Document" |
| item | string | hayır | Trace "Item" |
| flow_type | string | hayır | Trace "Item Category": 3-way match, invoice before GR / 3-way match, invoice after GR / Consignment / 2-way match |
| document_type | string | hayır | Trace "Document Type" |
| company | string | hayır | Trace "Company" |
| vendor | string | hayır | Trace "Vendor" |
| item_type | string | hayır | Trace "Item Type" |
| spend_area | string | hayır | Trace "Spend area text" |
| sub_spend_area | string | hayır | Trace "Sub spend area text" |
| spend_classification | string | hayır | Trace "Spend classification text" |
| source_system | string | hayır | Trace "Source" |
| gr_based_inv_verif | bool | hayır | Trace "GR-Based Inv. Verif." |
| goods_receipt_flag | bool | hayır | Trace "Goods Receipt" (**vaka düzeyi, sızıntı riski, İrem karar verecek**) |
| time_suspect | bool | hayır | event_time < 2015-01-01 veya >= 2021-01-01 |
| order_ambiguous | bool | hayır | Aynı vakada komşu olayla aynı event_time ve farklı activity |
| is_exact_duplicate | bool | hayır | Vaka içinde daha önce görülmüş, tüm olay alanları aynı olay |

## Kurallar
- Hiçbir satır silinmez; sorunlu kayıtlar bayrakla işaretlenir. Karar gerekçeleri reports/quality_report.csv'de.
- Sıralama: dosya sırası (aynı zaman damgalı olayların süreç sırası zamandan bilinemez).
- Kaynakta bulunmayan alan eklenmez.
- Kolon adları İrem ile 20 Kasım'da kilitlenir; değişiklik v0.2 ile duyurulur.
- events_sample.csv: src/data/make_sample.py ile üretilir, seed=42, tam vaka geçmişleri (430 vaka, 2.787 olay).

- Bilinen kırılma: Create Purchase Requisition Item olayı Ocak-Ağustos 2018'de ayda 136-229 iken Eylül 2018'de 11.422'ye çıkıyor (ham XES'ten doğrulandı, reports/pr_raw_monthly.txt). PR olayları PO ile aynı gün kaydediliyor (reports/pr_timing_output.txt). Aylar UTC zaman damgasına göre atanmıştır. Sebep resmi açıklama sayfasında belgelenmemiş. Veri v0.1 değiştirilmedi.