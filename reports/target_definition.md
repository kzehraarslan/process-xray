# Process X-Ray — Hedef Değişken Tanımı

## 1. Tahmin Anı (Prediction Point)
* **Sabit Ön Ek Uzunluğu (`prefix_length`):** `2` (Vakanın ilk 2 olayı tamamlandığı an)[cite: 18].
* Model girdileri yalnızca ilk 2 olay ve bu ana kadar geçen süre bilgilerinden türetilir[cite: 18, 19].

## 2. Pozitif Etiket (`label_future_event = 1`)
Tahmin anından sonraki olaylarda (`event_order > 2`) aşağıdaki ticari düzeltme veya kayıt iptali faaliyetlerinden en az birinin görülmesi durumudur[cite: 4, 18]:
* `Change Price`
* `Change Quantity`
* `Cancel Goods Receipt`
* `Cancel Invoice Receipt`

## 3. Dahil Etme / Dışlama ve Sağdan Sansür Kuralları
1. **Kısa Vakalar:** Toplam olay sayısı 2'den az olan vakalar tahmin anına ulaşmadığı için dışlanır[cite: 18].
2. **Önceden Hedef Taşıyanlar:** İlk 2 olay içinde hedef faaliyetlerden biri zaten gerçekleşmişse vaka dışlanır[cite: 18].
3. **Sağdan Sansür (Right-Censoring):** Gelecekte hedef olay görülmeyen ancak toplam olay sayısı 3'ün altında kalmış (tamamlandığı doğrulanamayan) vakalar sessizce negatif etiketlenmez, veri kümesinden çıkarılır ve sayısal olarak raporlanır[cite: 19].
