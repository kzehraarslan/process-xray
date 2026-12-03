# Hedef Değişken Tanımı (v2)

Bu doküman `src/features/build_prefixes_v2.py` içindeki etiketleme kurallarını anlatır.
v1 tanımı (pozitifte ilk hedef olay, negatifte son olay zamanı; en az 3 olay şartı) kullanımdan kalkmıştır:
etiket zamanı iki sınıfta farklı hesaplandığı için zamansal ayrımda negatifler orantısız elenmekteydi
(doğrulama kümesi pozitif oranı %10,35'ten %28,72'ye çıkıyordu).

## Tahmin anı
Vakanın ilk 2 olayı tamamlandığı an (`prefix_length = 2`). Girdiler yalnızca bu iki olaydan türetilir.

## Hedef faaliyetler
Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt.

## Etiket
- `label_future_event = 1`: tahmin anından sonraki **60 gün** içinde hedef faaliyetlerden en az biri gerçekleşirse.
- `label_future_event = 0`: 60 günlük pencerede hedef faaliyet yoksa.
- `label_available_time = prediction_time + 60 gün` (pozitif ve negatif tüm vakalar için aynı kural).

## Dahil etme / dışlama (uygulanma sırasıyla)

| # | Kural | Dışlanan vaka |
|---|---|---|
| 0 | Başlangıç | 251.734 |
| 1 | `time_suspect` olayı içeren vakalar (86 olay; 1948/1993/2001 tarihli) | 76 |
| 2 | Toplam olayı 2'den az | 2.835 |
| 3 | İlk 2 olay içinde hedef faaliyet var | 15.138 |
| 4 | Sağdan sansür: `prediction_time + 60 gün > cutoff` | 24.486 |
| 5 | Hedef zamanı belirsiz (aşağıya bakın) | 114 |
| | **Kalan** | **209.085** |

Kalan vakalarda pozitif 11.848, negatif 197.237, pozitif oran %5,667.
(Minimum 3 olay şartı kaldırılmıştır; 2 olaylı vakalar dahildir.)

### Kural 5: hedef zamanı belirsizliği
Hedef olay XES sırasında prefix'ten sonra gelir, ancak zaman damgası tahmin anına eşit ya da daha erkendir.
Böyle bir olay tahmin anında zaten gözlemlenmiş olabilir. Bu vakalar ne pozitif ne negatif sayılır, **dışlanır**.

### Cutoff (2019-01-17)
Cutoff, ham akışın bittiği tarih değil, bir **gözlem sınırıdır**. `events_clean.parquet` içindeki son olay 2020-04-09'dur
ve cutoff sonrasında 2.338 olay vardır; ancak Şubat 2019'dan itibaren aylık olay sayısı çok düşüktür (akış seyrekleşir).
Cutoff'tan sonra 60 günlük penceresi tamamlanamayan vakalar dışlanır, böylece negatif etiketler gözlem eksikliğinden doğmaz.

## Zamansal ayrım için notlar
- Ayrımı `prediction_time`'a göre yapın.
- Eğitim kümesine yalnızca `label_available_time <= doğrulama başlangıcı` olan vakaları alın.

## Bilinen sınırlılık: Eylül 2018 dağılım kırılması
Prefix'teki `Create Purchase Requisition Item -> Create Purchase Order Item` payı Ağustos 2018'de yaklaşık %1,
Eylül'de yaklaşık %53, Ekim'de yaklaşık %63'tür. Aynı dönemde aylık pozitif oran yaklaşık %4–5'ten %8,5–9'a yükselir.
Kaynak sistemdeki bir değişiklik, veri toplama farkı ya da gerçek bir süreç değişimi olabilir; **neden doğrulanmamıştır.**
Test döneminin bu kırılmadan sonrasını kapsaması model metriklerinin yorumunu etkiler (rastgele tahminin PR-AUC'u
test pozitif oranına eşittir; test pozitif oranı birlikte raporlanmalıdır).
