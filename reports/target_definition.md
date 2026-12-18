# Process X-Ray — Hedef Değişken Tanımı

> **Güncel sürüm:** Aşağıdaki V3 tanımı esas alınır. İlk tasarımın eski kuralları belgenin sonunda tarihsel kayıt olarak korunmuştur.

## V3 — Hedef tanımının doğrulanması ve operasyonel yorumu

Bu bölüm, mevcut V3 deneylerinde kullanılan hedef değişkenin güncel ve doğrulanmış açıklamasıdır. Önceki hedef adaylarının tümünü zararlı yeniden işleme olarak yorumlamak doğru değildir.

### Tahmin problemi

Bir satın alma vakasının ilk iki olayı gözlemlendikten sonra, takip eden 60 gün içinde aşağıdaki olaylardan en az birinin gerçekleşip gerçekleşmeyeceği tahmin edilir:

- Change Price
- Change Quantity
- Cancel Goods Receipt
- Cancel Invoice Receipt

Etiket, dört olayın mantıksal birleşimidir (OR). Mevcut V3 uygunluk ve zaman olgunluğu kuralları korunur.

### Operasyonel anlam

Olaylar iki grupta değerlendirilir:

1. Sipariş revizyonları: Change Price ve Change Quantity.
2. Kayıt geri alma işlemleri: Cancel Goods Receipt ve Cancel Invoice Receipt.

Bu olaylar operasyonel müdahale göstergeleridir. Tek başlarına hata, gereksiz iş tekrarı, dolandırıcılık veya finansal zarar kanıtı değildir.

Bu nedenle modelin çıktısı doğrulanmış bir zarar olasılığı değil, tanımlı gelecek olayları önceliklendiren bir risk skorudur.

### V3 etiket doğrulaması

Bağımsız dört olay etiketiyle birleşik hedef arasında uyuşmazlık bulunmamıştır.

| Gösterge | Train | Validation |
|---|---:|---:|
| Toplam vaka | 53.408 | 42.532 |
| Pozitif vaka | 2.835 | 1.786 |
| Yalnızca revizyon | 1.968 | 1.250 |
| Yalnızca kayıt iptali | 780 | 473 |
| Her iki grup | 87 | 63 |
| Etiket uyuşmazlığı | 0 | 0 |

Validation pozitiflerinin %69,99'u yalnızca revizyon, %26,48'i yalnızca kayıt iptali, %3,53'ü ise her iki gruptan olay içermektedir.

### Model davranışı

Mevcut K=2 CatBoost V3 modelinin validation sonuçları:

- Average Precision (PR-AUC): 0,249533
- Precision@Top10%: %17,47
- Top10% içinde yakalanan pozitif: 743 / 1.786
- Top10% içindeki negatif vaka: 3.511
- Yalnızca revizyon grubunda Recall@Top10%: %42,56
- Yalnızca kayıt iptali grubunda Recall@Top10%: %40,59

Bu bulgular modelin tanımlı olayları rastgele seçimden daha iyi sıraladığını göstermektedir. Bununla birlikte yanlış alarm yükü yüksektir; skorlar kalibre edilmiş olasılık olarak yorumlanamaz.

### Değerlendirilen alternatifler

Change Delivery Indicator ve Delete Purchase Order Item olayları ayrıca incelenmiştir. Bu olayların sıklığı, tek başına hedefe eklenmelerini gerekçelendirmez. İş anlamları doğrulanmadan mevcut hedef genişletilmeyecektir.

K=3 ve K=5 tahmin noktaları da incelenmiştir. Eşleştirilmiş vakalarda sıralama performansı artsa da daha geç tahmin zamanı, seçilmiş vaka popülasyonu ve değişen 60 günlük hedef penceresi nedeniyle K=2 yerine geçmeleri için yeterli kanıt elde edilmemiştir.

### Teknik karar

Mevcut dört olaylı birleşik hedef ve K=2 CatBoost V3 temel modeli korunacaktır.

Projenin bilimsel iddiası, satın alma süreçlerinde doğrulanmış zararlı rework tahmini yerine, belirli operasyonel revizyon ve kayıt geri alma olaylarının erken risk sıralaması olarak sınırlandırılacaktır.

İşletme açısından fayda, müdahale maliyeti ve gerçek yeniden işleme/zarar ilişkisi ileride ayrıca doğrulanmalıdır.

---

## Ek A — İlk Taslak (Tarihsel, Güncel Uygulama Değil)

> Bu bölüm ilk tasarım kararlarını belgelendirir. Buradaki gelecekteki olay tanımı ve olay sayısına dayalı sansür kuralı, güncel V3'ün 60 günlük tahmin penceresi ve zaman olgunluğu kurallarının yerine geçmez.

### 1. Tahmin Anı (Prediction Point)
* **Sabit Ön Ek Uzunluğu (`prefix_length`):** `2` (Vakanın ilk 2 olayı tamamlandığı an)[cite: 18].
* Model girdileri yalnızca ilk 2 olay ve bu ana kadar geçen süre bilgilerinden türetilir[cite: 18, 19].

### 2. Pozitif Etiket (`label_future_event = 1`)
Tahmin anından sonraki olaylarda (`event_order > 2`) aşağıdaki ticari düzeltme veya kayıt iptali faaliyetlerinden en az birinin görülmesi durumudur[cite: 4, 18]:
* `Change Price`
* `Change Quantity`
* `Cancel Goods Receipt`
* `Cancel Invoice Receipt`

### 3. Dahil Etme / Dışlama ve Sağdan Sansür Kuralları
1. **Kısa Vakalar:** Toplam olay sayısı 2'den az olan vakalar tahmin anına ulaşmadığı için dışlanır[cite: 18].
2. **Önceden Hedef Taşıyanlar:** İlk 2 olay içinde hedef faaliyetlerden biri zaten gerçekleşmişse vaka dışlanır[cite: 18].
3. **Sağdan Sansür (Right-Censoring):** Gelecekte hedef olay görülmeyen ancak toplam olay sayısı 3'ün altında kalmış (tamamlandığı doğrulanamayan) vakalar sessizce negatif etiketlenmez, veri kümesinden çıkarılır ve sayısal olarak raporlanır[cite: 19].
