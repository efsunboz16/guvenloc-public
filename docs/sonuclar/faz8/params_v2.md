# Faz 8 ön-kayıt — son parametreler (yalnız geliştirme bölgeleri; `82_faz8_params.py`)

Tanımlar: `configs/h1_v4.yaml`, `h2_v4.yaml`, `h3_v2.yaml`, `h4_v2.yaml`. Dosyalar `results/faz8/params_v2/`.

| parametre | değer |
|---|---|
| M1-C | `D2_olcek_rot90_dev7+D2_olcek_rot90_s1_dev7+D2_olcek_rot90_s2_dev7@tta` |
| 4e q | 0.825 |
| H2 eşikleri | 4a ≥ 709 inlier; 5a S ≥ -5.6965 (calib başarı@25 hedefi 0.258); 2v S ≥ -5.7750 |
| M3 6 | τ = -4.7767, q̂ = 24.677, n⁺ kabul [2008] |
| M3 6-std | τ = -4.7767, q̂ = 412.230, n⁺ kabul [2008] |
| M3 6-M | τ = -4.7767, q̂ = 8.937/6.101/14.112/37.885, n⁺ kabul [502, 502, 502, 502] |
| M3 6-inl | τ = 852.0000, q̂ = 8.620, n⁺ kabul [1758] |
| M3 6-tuzak | q̂ = 22.064; geliştirme τ'ları: 01 -3.62 (tuzak), 04 -5.22 (tuzak), 05 -2.77 (tuzak), 08 -4.98 (tuzak), 09 -5.31 (tuzak), 10 -4.78 (ana τ (tuzak < 50)), 11 -6.81 (tuzak) |
| M4 filtre ayarı | lik_power 2, sigma_pos_rate 0.2, eps 0.001, theta_meas_sigma_deg 5, reset_lik 0.0001 |
| M4 κ | 2.529 (7 bölgede kapsama 0.900) |
| M4 γ | 50 m |

## sha256 (ön-kayıt anı; test v2 manifestiyle karşılaştırılır)

```
d32f07197e00bf2574388d3d7fa0e00c2bf5f853cc0edcecd4b4647f981f3329  results/faz8/params_v2/filter_h4_v2.json
e0f72c0a9cb05bf588a76bfdde617268e2c51ea2b5ebe46489b29ea4a1e28504  results/faz8/params_v2/h2_v4_taus.json
a7bb0cfe8e293344fd1196432153fef63f9926cb542d936fdf2956181d594641  results/faz8/params_v2/m3_params_h3_v2.json
b32830cee6fed022f178e98559dce34034ef6d222d07b49e64774495a9e59e15  results/faz8/params_v2/q_sel_dev7.json
38fa4322314c99af167613fba97690ecaa4c907985ac81fd3fa47bc6c3ccf1cb  cache/models/m1c_D2_olcek_rot90_dev7.pt
60197ec9f406d4b119eabc580ac4b5cff7ad6617b4be87e199e044a573be0bd3  cache/models/m1c_D2_olcek_rot90_s1_dev7.pt
fc23952bb2fffa0dfada3aad37b49016b3f48f6949bf8f7348956ddeb1e7f91c  cache/models/m1c_D2_olcek_rot90_s2_dev7.pt
9e3c09a4bc290c9778c2a2d480a5c50087fcae16817a8a6841fe77e404e0e163  results/faz8/m1cv_probs.csv
41d919cb426d06bce613a32cadd7289822bbb1ea1cc58b9d6dd281b5deda8997  data/pairs/trap_v1.csv
```
