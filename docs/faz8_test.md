# Faz 8 — ikinci, ön-kayıtlı değerlendirme (test 02, 03, 06; tek sefer)

> **Açıklık notu (zorunlu, plan §1.6):** Faz 8 revizyonları Faz 6 test kırılımlarından haberdar olarak tasarlandı; bu
> nedenle bu ikinci değerlendirme bağımsız bir doğrulama değildir, iyileştirmenin aynı bölgelerdeki etkisidir.
> **Faz 6 sonuçları birincil sonuçtur** (`docs/faz6_test.md`) ve değiştirilmedi.

Ön-kayıt: `configs/h1_v4.yaml`, `h2_v4.yaml`, `h3_v2.yaml`, `h4_v2.yaml` (F8-6, commit `dbcfc4d`, testten önce GitHub'a
itildi). Ölçütler Faz 6 ile birebir aynı. Dondurma `configs/final_manifest_v2.json` (79 dosya; parametre ve model
sha256'ları ön-kayıttakilerle aynı). Koşu: `scripts/90_ablation.py --v2 --final` (29.11.2026); kilitler
`results/faz8/final/locks`. Kararlar `docs/faz8_kararlar.md` (F8-1 … F8-7).

## Hipotezler: Faz 6 (birincil) ve Faz 8 (ikinci değerlendirme)

| | Ölçüt | Faz 6 | Faz 8 | |
|---|---|---|---|---|
| **H1** (i) | medyan yön hatası ≤ 10° | 82,4° | **35,8°** | ✗ → ✗ |
| H1 (ii) | çağrı/pozitif kare ≤ 1,5 | 1,59 | **1,47** | ✗ → ✓ |
| H1 (iii) | başarı@25 farkı (4e − 2) GA alt sınırı > −0,03 | −0,033 | −0,034 | ✗ → ✗ |
| **H2** (i) | yanlış kabul 5a < 4a (McNemar) | 0,165 > 0,103 | 0,168 > 0,100 | ✗ → ✗ |
| H2 (ii) | AUROC farkı GA alt sınırı > 0 | −0,002 | −0,003 | ✗ → ✗ |
| **H3** (i) | FAR-neg ≤ 0,05 | 0,088 | 0,089 | ✗ → ✗ |
| H3 (ii) | kapsama ≥ 0,88 | 0,875 | **0,891** | ✗ → ✓ |
| H3 (iii) | zor çeyrek kapsaması ≥ 0,88 | 0,669 | 0,724 | ✗ → ✗ |
| **H4** (i) | medyan hata azalması ≥ %20, Wilcoxon p < 0,05 | %86,5, p = 3·10⁻¹⁵ | %84,8, **p = 0,077** | ✓ → ✗ |
| H4 (ii) | filtre kapsaması ≥ 0,88 | 0,906 | **0,861** | ✓ → ✗ |

**Sonuç:** Faz 8'de dört hipotezin hiçbiri tam sağlanmadı. H1 (ii) ve H3 (ii) ölçütleri tek başına sağlandı; H4, Faz 6'da
sağlanmışken Faz 8'de sağlanmadı.

> **Not (etiket):** `results/faz8/final/h2_test.md`'nin son satırındaki "TEST, Faz 6" ifadesi `61_m2_score.py`'deki sabit
> metinden geliyor (betik dondurulmuş, değiştirilmedi); dosyadaki sayılar Faz 8 (`h2_v4`) sonucudur.

## Ablasyon (`results/faz8/final/ablation_test.md`)

| # | yöntem | başarı@25 [GA] | başarı@50 | medyan hata | FAR-neg | çağrı/kare | kapsama |
|---|---|---|---|---|---|---|---|
| 1–3 | (Faz 6 ile aynı; M1'den bağımsız) | 0,352 / 0,399 / 0,289 | | 298 / 37 / 405 m | | | |
| 4 | + M1-C (4e) | 0,377 [0,287; 0,466] | 0,475 | 160 m (F6: 120) | 0,081 | 1,84 | – |
| 5 | + M2 (hacim tepesi, S) | 0,356 [0,270; 0,442] | 0,458 | 199 m (F6: 208) | 0,147 | 1,00 | – |
| 6 | + M3 (conformal) | 0,356 [0,270; 0,440] | 0,456 | 199 m | 0,089 | 1,00 | 0,891 |
| 7 | + M4 (filtre) | **0,425** [0,335; 0,516] | 0,583 | **30 m** (F6: 28) | – | 1,00 | 0,861 |

## İkincil satırlar (H3 kararı değil)

| satır | FAR-neg | kapsama | zor çeyrek | not |
|---|---|---|---|---|
| 6 (ana) | 0,089 | 0,891 | 0,724 | |
| 6-tuzak (bölge içi tuzak eşiği, F8-2/F8-5a) | **0,052** | 0,905 | 0,770 | 06: 0,152 → 0,024; 02: 0,078 → 0,057; 03: 0,076 → 0,056 |
| 6-M (Mondrian) | 0,089 | 0,918 | 0,857 | |
| 6-inl (inlier skoru) | 0,061 | 0,912 | 0,829 | |
| 6-std (sabit yarıçap) | 0,089 | 0,949 | 0,802 | yarıçap 412 m |

Bölge içi tuzak eşiği, ön-kayıtlı kural tasarımı yüzünden ana satıra girmedi (F8-2); testte yanlış kabulü ana satıra
göre 0,089 → 0,052'ye indirdi (06'da 0,152 → 0,024). Bu bir ikincil satır sonucudur, hipotez kararı değildir.

## H4'ün düşüşü — test sonrası denetim (F8-7, `scripts/84_faz8_h4_audit.py`, açıklayıcı)

| bileşim | ölçüm (dönme) | ayar/κ/q/kabul | med7 | Wilcoxon p | kapsama | 02 med7 |
|---|---|---|---|---|---|---|
| A | Faz 6 | Faz 6 | 28,1 m | 3·10⁻¹⁵ | 0,906 | 146 m |
| B | Faz 8 | Faz 6 | 30,3 m | 0,49 | 0,874 | 297 m |
| C | Faz 6 | Faz 8 | 29,3 m | 1·10⁻⁴ | 0,841 | 269 m |
| D | Faz 8 | Faz 8 | 30,3 m | 0,077 | 0,861 | 261 m |

A ve D resmî sonuçları birebir üretiyor → **kod hatası yok, ikinci koşu yapılmadı** (F6-1). Düşüş iki ön-kayıtlı
değişiklikten: (1) yeni M1-C dönmeleriyle (B) 02'de filtre izini kaybediyor — M1'in ortalama yön hatası iyileşse de
(82° → 36°) 02'deki tek kare ölçümleri filtreye daha yanıltıcı geliyor; (2) 7 geliştirme bölgesinden seçilen κ (2,53;
Faz 6: 3,25) geliştirmede %90 kapsama verirken testte 0,841–0,861 veriyor (C, D). 03 her bileşimde iyi (≈ 19–20 m).

## Bulgular (rapor için)

1. **Geliştirme verisindeki iyileşmeler teste taşınmadı.** LORO'da H4 6 katın 4'ünde sağlanıyordu (Faz 6 sistemi 1/6);
   testte sağlanmadı. Grup LORO'su bile test bölgelerinin davranışını tam öngörmüyor (yalnız 7 geliştirme bölgesi).
2. **M1:** 7 bölgeyle eğitim yön hatasını 82° → 36°'ye indirdi, çağrı ölçütü sağlandı; ama başarı@25'e katkı yok (kâhin
   tavanı, Faz 2) ve filtre için daha iyi dönme her bölgede daha iyi sonuç vermedi (02).
3. **M3:** kapsama ölçütü sağlandı (q̂ 7 bölgeden); yanlış kabul değişmedi (τ kuralı aynı). Bölge içi tuzak eşiği
   ikincil satırda yanlış kabulü belirgin düşürdü — gelecek çalışma için en güçlü aday.
4. **M2:** değiştirilmedi; H2 yine sağlanmadı.
5. Faz 6'nın H4 sonucu (birincil) geçerliliğini korur; Faz 8, sonucun ayar seçimlerine (κ, M1 dönmesi) duyarlı olduğunu
   gösteriyor — raporda sınırlılık olarak yazılmalı.
