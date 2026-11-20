# Hazırlama Raporu (events_clean.parquet v0.1)

- Çıktı: `data/processed/events_clean.parquet` (Git'e eklenmez)
- Süre: 98 sn
- İçerik özeti (determinizm): `6717947157098424362`

## Ham -> temiz fark

| Ölçü | Ham | Temiz | Fark |
|---|---|---|---|
| Olay satırı | 1,595,923 | 1,595,923 | +0 |
| Vaka | 251,734 | 251,734 | +0 |

Satır silinmemiştir; fark 0 olmalıdır.

## Bayraklar

| Bayrak | Olay | Vaka |
|---|---|---|
| time_suspect | 86 | 76 |
| order_ambiguous | 96,816 | 18,294 |
| is_exact_duplicate | 132,748 | 4,955 |

Kalite raporu ile karşılaştırma: tam kopya beklenen 132,748, bulunan 132,748.

## flow_type (Item Category) dağılımı, vaka bazında

| Değer | Vaka |
|---|---|
| 3-way match, invoice before GR | 221,010 |
| 3-way match, invoice after GR | 15,182 |
| Consignment | 14,498 |
| 2-way match | 1,044 |

## Null içeren kolonlar

Yok.
