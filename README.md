# process-xray

Machine learning-based business process risk prediction and decision support system.

## Veri katmanı (Rol 1)

- Python: 3.11.9
- Veri sürümü: v0.1, şema: `docs/schema_events.md`
- Ham veri: `docs/data_source.md` içindeki kaynaktan indirilip `data/raw/BPI_Challenge_2019.xes` olarak konur (Git'e eklenmez).

### Ortam kurulumu

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

### İşlenmiş veri üretme

    python src\data\prepare_events.py

Bu komut `data/processed/events_clean.parquet` dosyasını üretir (Git'e eklenmez, yaklaşık 2 dakika sürer).