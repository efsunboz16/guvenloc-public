# AerialVL — kayıt öncesi gözle konum denetimi (19.12.2026)

Her uçuşun ortadaki karesi (sıra: n // 2), kuzey-yukarı çevrilip aynı boydaki harita kesitinin yanına kondu (kesit merkezi = GPS).
Eşleştirici çalıştırılmadı. Görseller Google Earth kaynaklı harita içerdiğinden depoya konmadı (`results/post/aerialvl_konum/`).

**Sonuç:** 11/11 karede aynı yer (yol, bina, su kenarı) haritada görülüyor; enlem/boylam sırası, 90° yön ve uçuş ölçeği doğru.

Merkezde aynı nesnenin iki görüntü arasındaki kayması (bir belirgin nokta, göz kararı, ± 5 m):

| uçuş | kayma | uçuş | kayma |
|---|---|---|---|
| A01 | ≈ 33 m | A07 | ≈ 10 m |
| A02 | ≈ 25 m | A08 | ≈ 7 m |
| A03 | ≈ 26 m | A09 | ≈ 18 m |
| A04 | ≈ 17 m | A10 | ≈ 21 m |
| A05 | ≈ 14 m | A11 | ≈ 19 m |
| A06 | ≈ 8 m | | |

A03–A11'de kayma çoğunlukla aynı yönde (GPS, görüntü merkezinin doğusunda). Olası nedenler: kamera eğimi, harita georeferansı, GPS.
**Düzeltme yapılmadı**, hiçbir kural buna göre değiştirilmedi. Etkisi: gerçek konum etiketinin ≈ 7–33 m'lik bir gürültü tabanı var
(UAV-VisLoc'ta ≈ 20 m). Başarı@25 m bu tabandan etkilenir; tek kare hatası zaten tabana yakınsa filtrenin E1'deki ≥ %20
azalmayı göstermesi zorlaşır (UAV-VisLoc 03 ve 06'da olduğu gibi).
