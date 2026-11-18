# Process X-Ray — Süreç Özeti (Rol 2: Süreç Analizi)

## 1. Veri Yapısı ve Akış Türleri
* **Vaka Tanımı (`case_id`):** Satın alma belgesi + kalem numarası kombinasyonu bir satın alma kalemini temsil eder[cite: 4, 18].
* **Temel Akış Türleri:**
  * **3-way matching (Fatura sonrası mal kabulü):** Standart sipariş -> mal kabulü -> fatura girişi -> ödeme onayı akışı.
  * **3-way matching (Fatura öncesi mal kabulü):** Fatura mal kabulünden önce girilir; ödeme blokajı (`Set/Remove Payment Block`) bu akışta normal iş prosedürüdür.
  * **2-way matching:** Mal kabulü gerektirmeyen hizmet/doğrudan alım akışı.
  * **Consignment (Konsinye):** Kullanım bazlı periyodik mal kabulü ve faturalama akışı.

## 2. Normal Tekrar Uyarısı
Kısmi teslimatlar ve çoklu faturalama nedeniyle aynı vaka içinde birden fazla `Record Goods Receipt` veya `Record Invoice Receipt` görülmesi olağan iş akışıdır; yeniden işleme (rework) olarak etiketlenmemiştir[cite: 4, 18].
