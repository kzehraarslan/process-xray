# Veri Kaynağı

## Kaynak
- Veri seti: BPI Challenge 2019
- Yazar: Boudewijn F. van Dongen
- Yayıncı: 4TU.ResearchData
- DOI: 10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1
- Resmi açıklama: https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/
- İndirme tarihi: 19.11.2026
- İndirme bağlantısı: https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1

## Yerel dosya
- Yol: data/raw/BPI_Challenge_2019.xes (Git'e eklenmez)
- Boyut: 728558522 bayt
- Biçim: IEEE-XES
- SHA-256: AF63BC687FC4152F2123B05C3AF7772B37EF3FCE2D3F67F812666C9E356BAAE7

## Resmi sayılar (kaynak açıklamasına göre)
- Olay kaydı: 1.595.923
- Vaka (satın alma kalemi): 251.734
- Satın alma belgesi: 76.349
- Faaliyet türü: 42

Bu sayılar ham dosyadan sayarak doğrulanacak (reports/data_profile.md).

## Yeniden üretme
1. Yukarıdaki DOI/bağlantıdan dosyayı indir.
2. data/raw/ içine koy.
3. `Get-FileHash data\raw\BPI_Challenge_2019.xes -Algorithm SHA256` çıktısı yukarıdaki hash ile aynı olmalı.