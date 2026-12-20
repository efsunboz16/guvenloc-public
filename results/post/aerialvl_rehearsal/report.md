# PROVA — UAV-VisLoc calib (05, 11); AerialVL betiğinin kod doğrulaması, sonuç değil

1063 pozitif, 2035 negatif, 707 tuzak. Başarı@k = kabul ∧ hata ≤ k; medyan hata bütün pozitiflerde, kabulden bağımsız; GA: 50 karelik blok bootstrap.

| satır | yöntem | başarı@25 [GA] | başarı@50 | medyan hata | AUROC | FAR-neg | çağrı/kare | kapsama |
|---|---|---|---|---|---|---|---|---|
| R1 | RoMa v2 (0°) | 0.214 [0.176, 0.252] | 0.412 | 169.1 m | 0.953 | 0.068 | 1.00 | – |
| R2 | 4 yön + en çok inlier | 0.319 [0.280, 0.361] | 0.575 | 36.2 m | 0.927 | 0.055 | 4.00 | – |
| R4 | + M1-C (4e) | 0.265 [0.217, 0.317] | 0.493 | 47.4 m | 0.938 | 0.062 | 1.90 | – |
| R6 | + M2 + M3 (Faz 6 τ) | 0.230 [0.185, 0.275] | 0.445 | 61.4 m | 0.937 | 0.050 | 1.00 | 0.903 |
| R6-tuzak | R6, uçuş içi tuzak τ'su | 0.228 [0.182, 0.274] | 0.445 | 61.4 m | 0.937 | 0.056 | 1.00 | 0.922 |
| R7 | + M4 (filtre) | 0.301 [0.250, 0.351] | 0.612 | 38.1 m | – | – | 1.00 | 0.910 |
| R7-γ | R7, γ kapılı | 0.278 [0.229, 0.329] | 0.593 | 40.4 m | – | – | 0.70 | 0.912 |

## Ön-kayıtlı ölçütler

- **E1: sağlandı ✓** — azalma 0.38 ✓; Wilcoxon p 1.27e-19 ✓; kapsama 0.91 ✓
- **E2: sağlanmadı ✗** — FAR-neg 0.0496 ✓; kapsama 0.903 ✓; zor çeyrek 0.774 ✗
- **E3: sağlanmadı ✗** — FAR-neg 0.0555 ✗; kapsama 0.922 ✓

R6 → R7 medyan 61.5 → 38.1 m, azalma 0.380 [0.206, 0.826]. M1-C (ölçütsüz): medyan yön hatası 8.9°, ≤ 45° payı 0.787.

| uçuş | n | medyan R2 | medyan R6 | medyan R7 | FAR-neg R6 | FAR-neg tuzak | kapsama R6 | tuzak τ (n) |
|---|---|---|---|---|---|---|---|---|
| 05  | 473 | 38.0 | 121.3 | 44.0 | 0.105 | 0.014 | 0.823 | -2.78 (117, tuzak) |
| 11  | 590 | 34.7 | 54.0 | 34.7 | 0.009 | 0.086 | 0.970 | -7.04 (590, tuzak) |

| karşılaştırma | n | yalnız ilki | yalnız ikincisi | McNemar p (Holm) | Wilcoxon p (Holm) |
|---|---|---|---|---|---|
| R2 – R1 | 1063 | 120 | 8 | 5.4e-26 | 6.8e-65 |
| R4 – R2 | 1063 | 9 | 66 | 2.3e-11 | 6.8e-37 |
| R6 – R4 | 1063 | 38 | 76 | 4.8e-04 | 9.3e-21 |
| R7 – R6 | 1063 | 118 | 42 | 3.0e-09 | 7.5e-20 |
