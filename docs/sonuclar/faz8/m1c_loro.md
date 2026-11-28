# Faz 8 §2 — M1-C LORO (F8-1b; geliştirme bölgeleri, test değil)

`D2_olcek_rot90`, tohum 0, 12 epoch çizelgesi, 9. epoch (seçim yok); eğitim = diğer 6 geliştirme bölgesi. Değerlendirme: dışarıdaki bölgenin sistem karosu, 0° (12 açı = 0°…330° döndürülmüş kare). Tek tohum, TTA'sız. Kaynak `results/faz8/m1c_loro.json`.

| dışarıda | arazi | n | medyan yön hatası (0°) | ≤ 10° | ≤ 45° | medyan (12 açı) |
|---|---|---|---|---|---|---|
| 01 | kent | 817 | 25.5° | 0.269 | 0.596 | 29.5° |
| 04 | kent | 738 | 11.3° | 0.455 | 0.715 | 10.3° |
| 05 | tarım | 473 | 17.2° | 0.332 | 0.691 | 16.2° |
| 08 | kent | 1033 | 54.1° | 0.288 | 0.473 | 51.3° |
| 09 | kent | 766 | 5.3° | 0.731 | 0.897 | 6.0° |
| 10 | tarım | 144 | 84.7° | 0.181 | 0.312 | 83.5° |
| 11 | tarım | 590 | 6.4° | 0.651 | 0.798 | 8.4° |

Kat medyanlarının medyanı 17.2°; > 10°: 5/7 kat, > 20°: 3/7 kat. Karşılaştırma: Faz 6 birleşimi calib'de 8,9° (05: 16,1°, 11: 6,2° — tek tohum `_s2`), testte 82,4°.

Not: 08 ve 09 aynı grup (Huzhou-3, haritalar örtüşüyor; `split.yaml` groups). Bölge-dışarıda katlarda biri dışarıdayken öteki eğitimde → bu iki kat iyimser (F8-3a).
