# Process X-Ray — Göksel için V3 arayüz entegrasyonu

**Amaç:** mevcut Streamlit arayüzünü (altı ekranı ve tasarımı) koruyarak, V2 Random Forest demosunun yanında V3 CatBoost'un gerçek tarihsel doğrulama skorlarını göstermek. V3 deneysel bir modeldir; üretime alınmış model veya bağımsız test sonucu değildir.

## Dosyalar
- `predictions_v3_validation.csv`: 42.532 gerçek vaka; mevcut dört sütunlu tahmin CSV'siyle aynı sözleşme. `model_version=v3_catboost` bu paket için seçilmiş gösterim kimliğidir.
- `prefix_context_v3_validation.csv`: aynı 42.532 vakanın tahmin anında gözlemlenen ilk ve ikinci faaliyetleri, belge kimlikleri, aktör bilgileri ve ikinci faaliyet zamanları. Her vaka tek satırdır.
- `metrics_v3_validation.json`: aynı vakalarda V2 **CatBoost** ile V3 **CatBoost** karşılaştırması; AP, ROC-AUC, top 5/10 metrikleri ve 0,5 skor eşiğindeki metrikler. V2 Random Forest ölçümleri bu JSON'da yoktur. Mevcut RF raporunu ayrı tutun.
- `verification.json`: kaynak dosya özeti, vaka eşleşmesi, skorların tam eşitliği ve dosya SHA-256 değerleri.

Tüm skorlar Zehra'nın `data/processed/v3_paired_validation_predictions.parquet` çıktısından alınmıştır. Yeniden eğitim yapılmamıştır. Vaka düzeyindeki gelecek etiketleri paylaşım CSV'lerine eklenmemiştir; metrikler kaynaktaki doğrulama etiketlerinden hesaplanmıştır.

## Entegrasyon adımları
1. ZIP'i ayrı bir klasöre aç. Mevcut uygulama ZIP'ini veya Git dosyalarını ezme.
2. `predictions_v3_validation.csv` ve `prefix_context_v3_validation.csv` dosyalarını uygulama projesindeki `data/samples/` içine; JSON metriklerini `reports/` içine kopyala.
3. `dashboard_data.py` içindeki `predictions_load()` fonksiyonunu kaynak/model seçilebilir hale getir. V2 doğrulama koşulunu V3'e körlemesine uygulama. V3 için model_version değeri `v3_catboost`.
4. `main.py` içinde V2 sabit başlıklarını, 75 vaka metinlerini, risk sıralama grubunu ve %10 kotasını seçili kaynağa dinamik bağla. V2 RF test skorlarını V3 test skoru olarak gösterme.
5. V3 Risk Merkezi ve Vaka İnceleme ekranlarında eşleşen prefix_context dosyası kullan. Orijinal 430 vaka içeren events_sample.csv ile V3 tahminlerini rastgele birleştirme.
6. Model Performansı ekranında V3 metriklerini açıkça **validation / doğrulama** olarak göster. Kodda ayrı performans tablosu oluştur veya seçimle göster.
7. Vaka ayrıntısında ilk iki faaliyet ve model skoru birlikte gösterilsin; ilk olayın tam saati bu pakette mevcut değil. Bu dosya bir tam olay geçmişi değildir ve ilk olay saatini uydurmak için kullanılmamalıdır. Tam geçmiş gerekirse Aslı'nın events_clean.parquet dosyasıyla case_id üzerinden eşleştir; operasyon ekranına tahmin anından sonraki olayları dahil etme. Tarihsel geçmişi ayrı ve açıkça işaretlenmiş bir ekranda göster.
8. Yeni satırların tahmin edilmesi bu paketin kapsamında değildir. Fit edilmiş güvenilir V3 artifact'ı, sabit 27 özellik sözleşmesi, online prefix builder/inference ve testler hazırlanmadıkça canlı V3 tahmini varmış gibi gösterme.

## Örnek birleştirme (pandas)
```python
import pandas as pd

p = pd.read_csv("data/samples/predictions_v3_validation.csv",
                dtype={"case_id": "string", "model_version": "string"},
                converters={"risk_score": float})
ctx = pd.read_csv("data/samples/prefix_context_v3_validation.csv",
                  dtype={"case_id": "string", "purchase_document_id": "string"},
                  keep_default_na=False)
assert p.case_id.is_unique and ctx.case_id.is_unique
assert p.model_version.eq("v3_catboost").all()
assert p.risk_score.between(0, 1).all()
p["prediction_time"] = pd.to_datetime(p["prediction_time"], utc=True)
ctx["prediction_time"] = pd.to_datetime(ctx["prediction_time"], utc=True)
df = p.merge(ctx, on=["case_id", "prediction_time"], how="left",
             validate="one_to_one", indicator=True)
assert len(df) == 42532 and df["_merge"].eq("both").all()
df = df.drop(columns="_merge").sort_values(
    ["risk_score", "case_id"], ascending=[False, True]).reset_index(drop=True)
df.insert(0, "rank", df.index + 1)
```

## Gösterilecek gerçek sonuçlar

| V3 CatBoost doğrulama | Değer |
|---|---:|
| Vaka sayısı | 42.532 |
| Pozitif vaka | 1.786 (%4,20) |
| Average Precision | 0,249533 |
| ROC-AUC | 0,760405 |
| Precision@10% | %17,47 |
| Recall@10% | %41,60 |
| İnceleme kotası (%10, yukarı yuvarlanmış) | 4.254 |
| Hedef görülen vaka (kotada) | 743 |
| Hedef görülmeyen vaka (kotada) | 3.511 |
| Kota dışında pozitif vaka | 1.043 |
| Rastgele seçim yoğunluğuna göre lift@10% | 4,16× |

Kapsam: tahmin zamanı 1 Haziran–1 Ağustos 2018 UTC, BPI Challenge 2019. İlk iki olaydan sonra takip eden 60 gün içerisindeki dört hedeften (Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt) en az biri. Olaylar revizyon veya kayıt geri alma göstergeleridir, kesin zarar/yanlış işlem ispatı değildir. Skorlar 0–1 arası, kalibre edilmemiş model skorlarıdır; yüzde olasılık değildir. Risk seviyeleri için doğrulanmış sabit eşikler yoktur. Öncelik bütçe bazlı sıralamaya bağlıdır. Validation geçmişte tekrar kullanılmıştır; V3 için bu pakette bağımsız test sonucu bulunmamaktadır.

## Kontrol listesi
- V3 seçilince toplam vaka 42.532, üst %10 vaka 4.254.
- Vaka kimliğiyle aramada aynı vakanın ilk iki faaliyeti gösteriliyor.
- V3 sayfası V2 RF metriklerini V3 sonucu gibi göstermiyor.
- Risk skoru olasılık veya doğrulanmış risk sınıfı gibi gösterilmiyor.
- Yeni vaka için model çalıştırıldığı iddia edilmiyor.
- V2 ekranı ve kaynak dosyaları korunuyor.
