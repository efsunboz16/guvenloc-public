# Faz 8 G2 — bölge içi tuzak eşiği ve 6 bölgeden q̂, LORO (`loro_v2g_m3`; geliştirme, test değil)

Satır 6 (σ̂ normalize conformal). A = Faz 6 (τ ve q̂ calib \ {r}; `loro_v1` ile birebir), B = tuzak τ, C = q̂ 6 bölge, D = ikisi (F8-2a adayı). Başarı@25 = kabul ∧ hata ≤ 25 m, bütün pozitiflerde.

| dışarıda | arazi | tuzak (n) | A FAR / kapsama / b@25 | B FAR / kapsama / b@25 | C FAR / kapsama / b@25 | D FAR / kapsama / b@25 |
|---|---|---|---|---|---|---|
| 01 | kent | tuzak (817) | 0.236 / 0.862 / 0.430 | 0.034 / 0.959 / 0.426 | 0.236 / 0.939 / 0.430 | 0.034 / 0.972 / 0.426 |
| 04 | kent | tuzak (738) | 0.064 / 0.964 / 0.213 | 0.052 / 0.833 / 0.213 | 0.064 / 0.982 / 0.213 | 0.052 / 0.980 / 0.213 |
| 05 | tarım | tuzak (117) | 0.227 / 0.673 / 0.216 | 0.014 / 0.925 / 0.209 | 0.227 / 0.933 / 0.216 | 0.014 / 0.947 / 0.209 |
| 08+09 | kent | tuzak (1799) | 0.085 / 0.712 / 0.184 | 0.043 / 0.778 / 0.184 | 0.085 / 0.751 / 0.184 | 0.043 / 0.778 / 0.184 |
| 10 | tarım | faz6 (tuzak < 50) (0) | 0.347 / 0.405 / 0.090 | 0.347 / 0.278 / 0.090 | 0.347 / 0.620 / 0.090 | 0.347 / 0.304 / 0.090 |
| 11 | tarım | tuzak (590) | 0.003 / 0.997 / 0.241 | 0.081 / 0.889 / 0.242 | 0.003 / 0.994 / 0.241 | 0.081 / 0.914 / 0.242 |

| değişken | ort. \|FAR − α\| | en büyük FAR | havuz başarı@25 | kapsama ort. / en küçük |
|---|---|---|---|---|
| A | 0.126 | 0.347 (10) | 0.240 | 0.769 / 0.405 |
| B | 0.065 | 0.347 (10) | 0.239 | 0.777 / 0.278 |
| C | 0.126 | 0.347 (10) | 0.240 | 0.870 / 0.620 |
| D | 0.065 | 0.347 (10) | 0.239 | 0.816 / 0.304 |

**F8-2a seçimi (D, A'ya göre):** ort. |FAR − α| düşer ✓; en büyük FAR düşer ✗; başarı@25 göreli düşüş 0.005 ≤ 0,10 ✓ → **tuzak eşiği seçilmedi (Faz 6 τ kuralı kalır)**.
