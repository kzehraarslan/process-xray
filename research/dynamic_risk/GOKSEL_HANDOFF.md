# Göksel — Process X-Ray dinamik risk tahmini entegrasyonu

## Neyi değiştiriyoruz?

Mevcut V3 CatBoost K=2 erken uyarısı korunuyor. Vaka ilerledikçe üçüncü ve beşinci olayda yeni bir skor üretiyoruz. Orijinal son tarih **ikinci olay + 60 gün**; üçüncü/beşinci olayda yeniden 60 gün eklenmiyor. Dört hedef faaliyetten herhangi biri gözlemlendiyse veya son tarih dolduysa yeni tahmin yapılmıyor.

## Dosyalar

- `handoff/dynamic_validation_snapshots.csv`: gerçek tarihsel doğrulama tahminleri, toplam 102.985 aşama kaydı (42.532 ayrı vaka). K2 42.532, K3 37.730 ve K5 22.723 satır. Etiket/gerçek gelecek sonucu içermez.
- `results/final.json` ve `cohorts.json`: doğrulama performansı, kapsama, gecikme ve karşılaştırmalar.
- `results/native_k3.cbm`, `results/native_k5.cbm`: gerçekten eğitilen güncelleme modelleri.
- `predict_landmark.py`: yalnızca gözlemlenmiş olaylardan 27 özellik çıkarımı ve güncelleme modeliyle tahmin fonksiyonu. K2 için mevcut V3 tarihsel skorları mevcut, bu pakette K2'nin fit edilmiş model dosyası yok.
- `results/model_manifest.json`: iki modelin sürümü ve SHA-256 değerleri.

## Tarihsel demo entegrasyonu

CSV ile mevcut tasarımı değiştirmeden risk merkezi ve vaka inceleme ekranına **İlk 2 olay / İlk 3 olay / İlk 5 olay** seçicisi ekleyin. Bir aşama seçildiğinde sadece o aşamanın satırlarını gösterin; vaka sayısını ve inceleme kotasını yeniden hesaplayın. Aynı vaka farklı aşamalarda birden fazla satır taşıdığından toplam satırı toplam vaka sayısı diye sunmayın. Vaka incelemesinde kronolojik skor geçmişini ve her tahminin kalan süresini gösterin. Aşamalar arası skorlar doğrudan olasılık veya kalibre edilmiş risk seviyesi karşılaştırması değildir.

```python
import math
import pandas as pd

snapshots = pd.read_csv("handoff/dynamic_validation_snapshots.csv", dtype={"case_id": str})
for col in ("prediction_time", "prediction_time_k2", "forecast_deadline"):
    snapshots[col] = pd.to_datetime(snapshots[col], utc=True)
assert not snapshots.duplicated(["case_id", "prefix_length"]).any()
snapshots["remaining_days"] = (snapshots.forecast_deadline - snapshots.prediction_time).dt.total_seconds() / 86400

def stage_view(k: int):
    selected = snapshots.loc[snapshots.prefix_length.eq(k)].copy()
    selected = selected.sort_values(["risk_score", "case_id"], ascending=[False, True]).reset_index(drop=True)
    selected["review_rank"] = range(1, len(selected) + 1)
    selected["review_priority"] = selected.review_rank <= math.ceil(len(selected) * .10)
    return selected

def history_of(case_id: str):
    return snapshots.loc[snapshots.case_id.eq(case_id)].sort_values(["prediction_time", "prefix_length"])
```

**Tarihsel doğrulama demosu** ifadesini görünür tutun. K3/K5'te görünmeyen vakaya sıfır skor atamayın. Vaka sonradan hedefe ulaştı mı, kapandı mı veya güncelleme zamanı geldi mi bilgisi bu CSV'den belirlenemez. Bu nedenle bu satırları bugünkü canlı risk olarak sunmayın. Gerçek sonuçlar ayrı performans görünümünde yalnızca toplulaştırılmış ölçümlerle verilsin.

## Gerçek güncelleme fonksiyonu

Güvenilir model klasöründen doğru aşama modelini yükleyin:

```python
from predict_landmark import load_update_model, predict_risk_update
m3 = load_update_model(3, "results")
m5 = load_update_model(5, "results")
# observed_events: yalnızca tahmin anına kadar tamamı kaydedilmiş olaylar;
# event_order, activity, event_time (saat dilimli), resource, cum_net_worth_eur.
# Aynı zaman damgası içindeki diğer olaylar hedef kontrolünde kullanılabilir,
# fakat özellikler ilk K olaydan üretilir. Olay kaynak verisinde eksik resource: "NONE".
result = predict_risk_update(
    observed_events, flow_type=as_of_flow_type, spend_area=as_of_spend_area,
    k=3, model=m3,
)
```

Öngörünün yapılacağı anda gerçekten mevcut olan statik alanları ve kayıtları kullanın. Bu işlev K3/K5'in skorunu üretir; olay akışını yönetme, zaman damgası grubunun tamamlandığını bilme ve önceki uyarıları nasıl birleştireceğinize karar verme uygulamanın sorumluluğudur. Aynı vaka için K3/K5 skoru yalnızca ilgili aşamada, hedef gözlemlenmemişken ve son tarih dolmadan üretilmeli. Dağılım kayması ve kalibrasyon çalışmaları tamamlanmadığından üretim kullanımı değil, araştırma prototipidir.

## Sunumda gösterilecek ana sonuç

Aynı 22.723 doğrulama vakasında ve **aynı 427 pozitif etiketle** eşleştirilmiş araştırma karşılaştırması:

| Tahmin anı | AP | ROC-AUC | Recall@10% |
|---|---:|---:|---:|
| K2 | 0,1506 | 0,7107 | %39,58 |
| K3 | 0,3082 | 0,8150 | %56,21 |
| K5 | 0,4041 | 0,9315 | %81,03 |

Bu tablo ortak vakalarda eğitilmiş kontrol modellerinin sonucudur; K2'nin tüm 42.532 vaka üzerindeki 0,2495 AP'siyle doğrudan karşılaştırılamaz. Orijinal doğrulama vakalarının %53,43'ü K5 aşamasında tahmine uygundur; orijinal pozitiflerin sadece %23,91'i bu aşamada hâlâ tahmin edilebilir. K5 için ortanca gecikme 24,18 gün. K2 erken değerlendirmeyi bırakmıyoruz. Kesinleşmiş zarar veya finansal kayıp tahmini değil; dört operasyonel müdahale olayını sıralıyoruz.

Test verisi kullanılmadı. Sonuçlar geçmişte kullanılan validation kümesine aittir; bağımsız performans doğrulaması değildir.
