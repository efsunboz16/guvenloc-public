# Faz 8 — kararlar

Plan: `docs/faz8_plan.md`. Kurallar §1: test bölgeleri (02, 03, 06) G5'e kadar açılmaz; seçim kuralları sonuçtan önce yazılır.

| # | Karar | Gerekçe |
|---|---|---|
| F8-1a | **LORO'da dönme kaynağı (sonuçtan önce, 28.11):** calib bölgeleri (05, 11) → Faz 6 M1-C birleşiminin 4a kararı; eğitim bölgeleri (01, 04, 08, 09, 10) → en çok inlier'lı dönme (satır 2). S her katta eğitim \ {r}, τ/q̂ calib \ {r}, filtre ayarı (72 GRID, aynı ölçüt) eğitim \ {r}, κ calib \ {r}; filtre ayarında eğitim bölgesi t'nin S'si eğitim \ {r, t}. M1'in kendi LORO'su ayrı aşama (F8-1b) | M1-C eğitim bölgelerinde örneklem içi; aynı kural Faz 5'te `71_m4_measure` için kullanıldı. `85_loro.py --check` Faz 4 `h3_dry` (05 → 11, 11 → 05; satır 6, 6-std, 6-inl) ve Faz 5 `h4_dry` (κ 05 → 11, 11 → 05) sonuçlarını birebir üretiyor |
| F8-1b | **M1-C LORO (sonuçtan önce, 28.11):** her kat için `D2_olcek_rot90` (Faz 6 birleşiminin yapılandırması), tohum 0, `gercek4` verisi, 12 epoch'luk çizelge; eğitim = diğer 6 geliştirme bölgesinin bütün kareleri (calib dahil); **seçim yok**: 9. epoch ağırlığı (Faz 6'daki üç tohumun en iyi epoch'ları 7, 9, 9 → medyan). Değerlendirme: dışarıdaki bölgenin sistem karosu (kare başına ilk karo), 0° medyan yön hatası. Tek tohum, TTA'sız → Faz 6 birleşiminden biraz kötü olması beklenir; raporda bu not düşülür | Dışarıdaki bölgeyle erken durdurma sızıntı olur; 04 artık doğrulama bölgesi değil. 3 tohum × 7 kat ≈ 12 sa GPU, tek tohum ≈ 4 sa; soru "genelleme açığı geliştirme verisinde görülüyor mu", birleşimin son birkaç derecesi değil |
| F8-1 | **(M2–M4 kısmı, 28.11) LORO, test başarısızlığını geliştirme verisinde yeniden üretiyor → plan daraltılmaz.** Satır 6 FAR-neg 7 katın 6'sında > 0,05 (01: 0,236; 04: 0,064; 05: 0,227; 08: 0,107; 09: 0,082; 10: 0,347; yalnız 11: 0,003), ortalama \|FAR − α\| = 0,116 (Faz 6 testi: 0,088). Kapsama 5 katta, zor çeyrek 6 katta < 0,88. Satır 7 H4'ü 4 katta sağlamıyor (01, 10: azalma; 04, 05: κ taşınması, kapsama 0,825 / 0,567). M1 kısmı F8-1b sonuçlarıyla eklenecek | §2: LORO düzeltmelerin etkisini öngörebilir. FAR'ın bölgeye bağlı olması (aynı τ ile 0,003 – 0,347) §4b'nin (bölge içi tuzak eşiği) gerekçesini doğruluyor. Not: 10 küçük (144 kare) ve etiketleri ham (Faz 2); 05 katında τ/q̂ ve κ yalnız 11'den |

Sonuçlar: `docs/sonuclar/faz8/loro_v1.md` (`results/faz8/loro_v1.json`, `scripts/85_loro.py`).

F8-1b komutu (her r ∈ 01 04 05 08 09 10 11 için; → `results/faz8/m1c_loro.json`, `cache/models/m1c_D2_olcek_rot90_loro<r>.pt`):

```bash
python scripts/55_m1c_train.py --veri gercek4 --epochs 12 --batch 32 --only D2_olcek_rot90 --loro $r --fixed-epoch 9
```
