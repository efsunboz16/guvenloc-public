# Faz 8 ikinci değerlendirme — H2 TEST (02, 03, 06), `h2_v4`

S: lojistik, eğitim 41400 (çift, dönme); öznitelikler ['log1p_support', 'support_frac', 'rho', 'spread_m', 'entropy_bits', 'log1p_sum_c', 'frac_dropped', 'log1p_inliers']. Eşik eşleme: 5a/5a-x başarı@25'i 4a'ya (0.361), 2v satır 2'ye. Doğru = pozitif ∧ hata ≤ 25 m, hata ortak konumdan (RANSAC merkezi, h2_v4); yanlış kabul = kabul ∧ ¬doğru.

Konum (bilgi, pozitiflerde ≤ 25 m): RANSAC merkezi 0.364, hacim tepesi 0.358.

| satır | yöntem | τ | başarı@25 | yanlış kabul (tüm) | FAR-neg | FAR-loc | AUROC [GA] |
|---|---|---|---|---|---|---|---|
| 4a | M1-C 1 çağrı · RANSAC + inlier | 709 | 0.361 | 0.100 | 0.076 | 0.148 | 0.973 [0.965, 0.981] |
| 5a | M1-C 1 çağrı · hacim + S | -5.7 | 0.362 | 0.168 | 0.147 | 0.209 | 0.975 [0.968, 0.983] |
| 5a-log1p_support |   hacim, yalnız log1p_support | 4.03 | 0.362 | 0.184 | 0.164 | 0.224 | 0.974 [0.966, 0.982] |
| 5a-rho |   hacim, yalnız rho | -0.963 | 0.363 | 0.801 | 0.910 | 0.583 | 0.971 [0.961, 0.980] |
| 5a-entropy_bits |   hacim, yalnız entropy_bits | -18.5 | 0.363 | 0.716 | 0.833 | 0.484 | 0.963 [0.953, 0.972] |
| 2 | 4 yön · RANSAC + inlier | 1.46e+03 | 0.399 | 0.104 | 0.082 | 0.147 | 0.962 [0.954, 0.970] |
| 2v | 4 yön · hacim + S (en yüksek S) | -5.77 | 0.410 | 0.403 | 0.435 | 0.338 | 0.972 [0.963, 0.980] |

Yanlış kabul McNemar (5a vs 4a): yalnız 4a yanlış kabul 161, yalnız 5a 602, p = 1.12e-60. 2v vs 2: yalnız 2 118, yalnız 2v 2069, p = 0.00e+00.
AUROC farkı (5a − 4a): +0.002 [-0.003, +0.006].

H2 (`h2_v4`): (i) yanlış kabul 5a < 4a ve p < 0.05 → ✗; (ii) AUROC farkı GA alt sınırı > 0 → ✗. **H2 sağlanmadı** (TEST, Faz 6, tek sefer; eşikler calib'den).

S katsayıları (standartlaştırılmış): kesişim -8.03, log1p_support +4.26, support_frac -0.65, rho -2.09, spread_m +0.71, entropy_bits +0.61, log1p_sum_c -2.62, frac_dropped +0.09, log1p_inliers +2.04
