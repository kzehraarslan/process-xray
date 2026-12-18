# Process X-Ray — Süreç Özeti (Rol 2: Süreç Analizi)

## 1. Veri Yapısı ve Akış Türleri
* **Vaka Tanımı (`case_id`):** Satın alma belgesi + kalem numarası kombinasyonu bir satın alma kalemini temsil eder[cite: 4, 18].
* **Temel Akış Türleri:**
  * **3-way matching (Mal kabulü önce, fatura sonra):** Standart sipariş -> mal kabulü -> fatura girişi -> ödeme onayı akışı.
  * **3-way matching (Fatura önce, mal kabulü sonra):** Fatura mal kabulünden önce girilir; ödeme blokajı (`Set/Remove Payment Block`) bu akışta normal iş prosedürüdür.
  * **2-way matching:** Mal kabulü gerektirmeyen hizmet/doğrudan alım akışı.
  * **Consignment (Konsinye):** Kullanım bazlı periyodik mal kabulü ve faturalama akışı.

## 2. Normal Tekrar Uyarısı
Kısmi teslimatlar ve çoklu faturalama nedeniyle aynı vaka içinde birden fazla `Record Goods Receipt` veya `Record Invoice Receipt` görülmesi olağan iş akışıdır; yeniden işleme (rework) olarak etiketlenmemiştir[cite: 4, 18].

## 3. V3 Hedef Olaylarının Operasyonel Yorumu

Process X-Ray, satın alma vakasının ilk iki olayı gözlemlendikten
sonraki 60 gün içinde dört hedef faaliyetten en az birinin
gerçekleşmesini tahmin etmeyi amaçlar.

Hedefler iki operasyonel grupta değerlendirilir:

- **Sipariş revizyonları:** `Change Price`, `Change Quantity`.
- **Kayıt geri alma işlemleri:** `Cancel Goods Receipt`,
  `Cancel Invoice Receipt`.

Fiyat veya miktar değişikliği normal bir ticari revizyon olabilir.
Kayıt iptali ise önceki bir işlemin geri alınmasını gösterir;
ancak tek başına hata veya finansal zarar kanıtı değildir.

Birden fazla mal kabulü ya da fatura kaydı da kısmi teslimat
veya çoklu faturalama nedeniyle normal süreç davranışı olabilir.
Bu tekrarlar V3 hedef kümesine dahil değildir.

### İş Anlamı ve Modelin Sınırları

V3 validation kümesindeki 1.786 pozitif vakanın:

- 1.250'sinde yalnızca revizyon (%69,99),
- 473'ünde yalnızca kayıt iptali (%26,48),
- 63'ünde her iki gruptan olay (%3,53) görülmüştür.

Model, bu tanımlı olayların gelecekte gerçekleşme riskini
sıralar. Doğrulanmış zararlı rework, dolandırıcılık veya
finansal kayıp tahmini yaptığı iddia edilmez.

Hedef etiketleme, uygunluk, sansür ve değerlendirme ayrıntıları
için `reports/target_definition.md` belgesinin güncel V3
bölümü esas alınır.
