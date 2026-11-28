# Faz 8 ikinci değerlendirme (v2) — yedi satırlık ablasyon, TEST (02, 03, 06), tek sefer

Başarı@k = kabul ∧ hata ≤ k (pozitifler); medyan hata tüm pozitiflerde kabulden bağımsız (satır 7: filtre kestirimi, yalnız pozitif kareler). AUROC: skor ~ (pozitif ∧ hata ≤ 25 m). GA: 50 karelik blok bootstrap.

| # | yöntem | başarı@10 | başarı@25 [GA] | başarı@50 | medyan hata | AUROC | FAR-neg | çağrı/kare | kapsama | yarıçap medyan | ms/kare |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | RoMa v2 (0°) + RANSAC | 0.092 | 0.352 [0.268, 0.434] | 0.443 | 298.3 m | 0.975 | 0.078 | 1.00 | – | – | 367 |
| 2 | 4 yön + en çok inlier | 0.105 | 0.399 [0.311, 0.486] | 0.505 | 36.5 m | 0.962 | 0.082 | 4.00 | – | – | 1467 |
| 3 | 4 yön + en düşük entropi | 0.073 | 0.289 [0.213, 0.365] | 0.373 | 405.2 m | 0.977 | 0.076 | 4.00 | – | – | 1467 |
| 4 | + M1-C (4e) | 0.096 | 0.377 [0.287, 0.466] | 0.475 | 160.2 m | 0.969 | 0.081 | 1.84 | – | – | 796 |
| 5 | + M2 (hacim tepesi, S) | 0.086 | 0.356 [0.270, 0.442] | 0.458 | 199.0 m | 0.974 | 0.147 | 1.00 | – | – | 462 |
| 6 | + M3 (conformal) | 0.086 | 0.356 [0.270, 0.440] | 0.456 | 199.0 m | 0.974 | 0.089 | 1.00 | 0.891 | 152 m | 463 |
| 7 | + M4 (filtre) | 0.098 | 0.425 [0.335, 0.516] | 0.583 | 30.3 m | – | – | 1.00 | 0.861 | 240 m | 684 |

Ardışık satırlar (aynı pozitif çiftler), Holm düzeltmeli:

| karşılaştırma | n | yalnız ilki doğru | yalnız ikincisi | McNemar p (Holm) | medyan hata | Wilcoxon p (Holm) |
|---|---|---|---|---|---|---|
| 2 vs 1 | 2177 | 117 | 14 | 1.43e-20 | 36.5 vs 298.3 m | 1.81e-58 |
| 3 vs 2 | 2177 | 3 | 243 | 4.83e-67 | 405.2 vs 36.5 m | 7.65e-107 |
| 4 vs 2 | 2177 | 11 | 59 | 2.23e-08 | 160.2 vs 36.5 m | 1.69e-21 |
| 5 vs 4 | 2177 | 29 | 74 | 4.28e-05 | 199.0 vs 160.2 m | 1.32e-52 |
| 6 vs 5 | 2177 | 0 | 2 | 1.00e+00 | 199.0 vs 199.0 m | 1.00e+00 |
| 7 vs 6 | 2177 | 221 | 69 | 6.09e-19 | 30.3 vs 199.0 m | 5.53e-01 |

Arazi kırılımı — başarı@25 · medyan hata (m):

| arazi | n poz. | satır 1 | satır 2 | satır 3 | satır 4 | satır 5 | satır 6 | satır 7 |
|---|---|---|---|---|---|---|---|---|
| dağlık | 338 | 0.538 · 22 | 0.580 · 21 | 0.447 · 29 | 0.562 · 22 | 0.536 · 23 | 0.533 · 23 | 0.479 · 26 |
| kent | 768 | 0.576 · 22 | 0.642 · 20 | 0.500 · 25 | 0.626 · 21 | 0.591 · 22 | 0.590 · 22 | 0.693 · 20 |
| tarım | 1071 | 0.133 · 649 | 0.168 · 500 | 0.088 · 1148 | 0.140 · 551 | 0.132 · 381 | 0.132 · 381 | 0.217 · 261 |

İrtifa (AGL) kırılımı — başarı@25 · medyan hata (m):

| irtifa | n poz. | satır 1 | satır 2 | satır 3 | satır 4 | satır 5 | satır 6 | satır 7 |
|---|---|---|---|---|---|---|---|---|
| < 542 m | 2177 | 0.352 · 298 | 0.399 · 36 | 0.289 · 405 | 0.377 · 160 | 0.356 · 199 | 0.356 · 199 | 0.425 · 30 |

Yön (görüntü üstünün pusula yönü) kırılımı — başarı@25 · medyan hata (m):

| yön | n poz. | satır 1 | satır 2 | satır 3 | satır 4 | satır 5 | satır 6 | satır 7 |
|---|---|---|---|---|---|---|---|---|
| doğu (45–135°) | 384 | 0.513 · 25 | 0.625 · 22 | 0.503 · 25 | 0.607 · 22 | 0.560 · 24 | 0.560 · 24 | 0.604 · 22 |
| güney (135–225°) | 699 | 0.236 · 450 | 0.262 · 393 | 0.179 · 547 | 0.240 · 420 | 0.236 · 330 | 0.236 · 330 | 0.279 · 274 |
| kuzey (315–45°) | 1094 | 0.369 · 311 | 0.408 · 41 | 0.284 · 432 | 0.384 · 252 | 0.362 · 219 | 0.360 · 219 | 0.456 · 28 |

Bölge kırılımı — başarı@25 · medyan hata (m):

| bölge | n poz. | satır 1 | satır 2 | satır 3 | satır 4 | satır 5 | satır 6 | satır 7 |
|---|---|---|---|---|---|---|---|---|
| 02 | 1071 | 0.133 · 649 | 0.168 · 500 | 0.088 · 1148 | 0.140 · 551 | 0.132 · 381 | 0.132 · 381 | 0.217 · 261 |
| 03 | 768 | 0.576 · 22 | 0.642 · 20 | 0.500 · 25 | 0.626 · 21 | 0.591 · 22 | 0.590 · 22 | 0.693 · 20 |
| 06 | 338 | 0.538 · 22 | 0.580 · 21 | 0.447 · 29 | 0.562 · 22 | 0.536 · 23 | 0.533 · 23 | 0.479 · 26 |

## Hipotezler

- **H1: sağlanmadı ✗** — (i) medyan yön hatası 35.8° ✗; (ii) çağrı/pozitif kare 1.47 ✓; (iii) başarı@25 farkı -0.022 [-0.034, -0.010] ✗
- **H2: sağlanmadı ✗** — (i) yanlış kabul McNemar p = 1.12e-60, 5a < 4a: hayır ✗; (ii) AUROC farkı +0.002 [-0.003, +0.006] ✗
- **H3: sağlanmadı ✗** — (i) FAR-neg 0.089 ✗; (ii) kapsama 0.891 ✓; (iii) zor çeyrek 0.724 ✗
- **H4: sağlanmadı ✗** — (i) medyan hata azalması 0.848, Wilcoxon p = 7.7e-02 ✗; (ii) kapsama 0.861 ✗
