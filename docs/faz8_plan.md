# Faz 8 — modül revizyonu ve ikinci, ön-kayıtlı değerlendirme (plan, 28.11.2026)

> Süre: 1 hafta (≈ 5.12.2026'ya kadar). Makine: RTX 3090 (Ubuntu). `cache/v1` ve Faz 2–6'nın `results/` dosyaları orada.
> Dal: `faz8/iyilestirme` (PR #8'in dalından açıldı; PR #8'in kod düzeltmelerini içerir).
> Bu belgeyi okuyan Claude: önce §1 (kurallar), sonra §5 (günlük plan). Kurallar pazarlık konusu değildir.

## 0. Neden?

Faz 6 testinde (02, 03, 06; tek sefer) **H4 sağlandı, H1–H3 sağlanmadı** (`docs/faz6_test.md`). Raporda modüllerin katkısı
bekleniyor. Amaç: başarısızlık nedenlerini yalnızca geliştirme verisiyle gidermek, yeni sürümü **önceden kaydedip** aynı test
bölgelerinde **ikinci kez, tek sefer** değerlendirmek ve iki sonucu da raporlamak.

| Modül | Faz 6'daki neden (test kırılımından) | Faz 8 düzeltmesi |
|---|---|---|
| M1 (H1 ✗) | M1-C test bölgelerine genellemedi (yön hatası calib 8,9° → test 82,4°, çok sayıda 180° ters). Kâhin tavanı: kusursuz M1 bile başarıyı artırmıyor (Faz 2, 4k) → M1'in gerçek katkısı **çağrı/süre tasarrufu** | (a) model seçimi 7 geliştirme bölgesinde bölge-dışarıda (LORO); (b) **ucuz RoMa ön-taraması**: M1-C'nin en olası 2 yönü `turbo` ayarıyla (320 px, ≈ 0,13 s) denenir, en çok inlier'lı yönde tek tam (`base`) çağrı → öğrenilmiş ağın 180° hatası doğrulamayla yakalanır |
| M2 (H2 ✗) | Hacim skoru S inlier sayısından iyi ayırt etmiyor (AUROC +0,003); hacim tepesi konumu RANSAC'tan kötü (satır 5 < 4); eşik bölgeler arası taşınmıyor | M2'nin rolü **belirsizlik**: konum RANSAC merkezinden, σ̂ hacim yayılımından; boş/geçersiz hacim reddi (PR #8) |
| M3 (H3 ✗) | FAR-neg 0,088 (06: 0,143): kalibrasyon yalnız iki tarım bölgesi (05, 11; Faz 1 K4 riski), negatiflerin skor düzeyi bölgeye bağlı | (a) **bölge içi etiketsiz tuzak eşiği**: τ, o bölgenin tuzak çiftlerinin (GNSS önceliğinden ≥ 2,8 km uzak karolar → etiketsiz, kesin negatif) skor dağılımından; çift başına normalizasyon (F4-6'da reddedilen) DEĞİL → bölge içi sıralama değişmez; (b) q̂ 2 yerine 7 geliştirme bölgesinden |
| M4 (H4 ✓) | 06'da kapsama 0,793 (κ taşınması) | Yöntem değişmez; κ 7 bölgeden. M3/M2 değiştiği için satır 7 yeniden üretilir |

## 1. Kurallar (TÜBİTAK açısından)

1. **Faz 6 sonuçları birincil sonuçtur, değiştirilmez, gizlenmez.** Faz 8 "revize yöntem, ikinci değerlendirme" olarak ayrı tabloda.
2. **Test bölgeleri (02, 03, 06) §5 G5'e kadar açılmaz.** Etiket, hata, kapsama, FAR — hiçbiri. Faz 6 test dosyalarına
   (`results/faz6/final/`) bakılmaz, yeni bir şey oradan türetilmez.
3. **Bütün seçimler geliştirme bölgelerinde, LORO ile:** 01, 04, 08, 09, 10 (eğitim) + 05, 11 (calib) = 7 bölge; her katta
   bir bölge dışarıda, model/eşik diğer 6 bölgeden. Seçim kuralı sonuç görülmeden yazılır (`docs/faz8_kararlar.md`, F8-x).
4. **Ön-kayıt (G4 sonu, testten önce commit):** `configs/h1_v4.yaml`, `h2_v4.yaml`, `h3_v2.yaml`, `h4_v2.yaml`.
   **Özgün ölçütler (MIMARI Hedef 1–4, Faz 6'dakilerle aynı sayılar) DEĞİŞMEZ.** M2'nin rolü değiştiği için ek bir ölçüt
   (H2-ek, §3) yazılır ve "ek ölçüt" diye etiketlenir; H2'nin özgün ölçütü de raporlanır.
5. **Tek sefer:** yeni manifest `configs/final_manifest_v2.json`, ayrı kilit klasörü `results/faz8/final/locks`
   (`final_guard`'a sürüm parametresi). İkinci koşu yalnız kod hatasında, gerekçesi karar olarak yazılarak (F6-1 ile aynı).
6. **Açıklık notu (raporda zorunlu):** revizyonlar Faz 6 test kırılımlarından haberdar olarak tasarlandı; bu nedenle Faz 8
   bağımsız bir doğrulama değil, iyileştirmenin aynı bölgelerdeki etkisidir. Bağımsız doğrulama gelecek çalışmadır.
7. Her sayı `results/runs.csv`'de (MIMARI §3.2). PR #8'deki OrthoLoC/SIFT/XFeat pilotu Faz 8'in parçası değildir.

## 2. Geliştirme ölçüsü (LORO) — önce Faz 6 sisteminin kendisi

İlk iş, değiştirilmemiş sistemin (h1_v3/h2_v3/h3_v1) 7 katlı LORO sonuçlarını çıkarmak: kat başına M1 yön hatası, satır 6
FAR-neg ve kapsama, satır 7 medyan hata. **Bu, test başarısızlığını geliştirme verisinde yeniden üretiyor mu?** (ör. bazı
katlarda FAR > 0,05, M1 hatası > 10°). Yeniden üretmiyorsa LORO düzeltmelerin etkisini öngöremez; bu durum karar olarak
yazılır ve plan daraltılır (yalnız M3 tuzak eşiği, en az varsayımlı değişiklik).

Betik: `scripts/85_loro.py` (yazılacak) — mevcut 61/64/71/72 fonksiyonlarını kat başına çağırır, test bölgelerini okumaz
(`assert` ile). Çıktı `results/faz8/loro_<sürüm>.json` + `docs/sonuclar/faz8/`.

## 3. Ölçütler (ön-kayıtta yazılacak; sayılar Faz 6 ile aynı)

| | Özgün ölçüt (değişmez) | Faz 8'de |
|---|---|---|
| H1 | (i) medyan yön hatası ≤ 10°, (ii) çağrı/pozitif kare ≤ 1,5, (iii) başarı@25 farkı (M1 − satır 2) GA alt sınırı > −0,03 | aynı. **Not:** (iii) Faz 2 kâhin tavanı (−0,022 [−0,032; −0,011]) yüzünden bu RoMa ile ulaşılamaz olabilir; ön-kayıtta önceden yazılır. Ön-tarama çağrıları ayrı satırda raporlanır (`turbo` çağrısı ≠ `base` çağrısı; süre/kare de verilir) |
| H2 | (i) yanlış kabul 5a < 4a (McNemar), (ii) AUROC farkı GA alt sınırı > 0 | aynı (raporlanır). **H2-ek (M2'nin yeni rolü):** aynı kapsamada σ̂-uyarlamalı yarıçapın medyanı sabit yarıçaptan (satır 6-std) küçük, Wilcoxon p < 0,05 ve kapsama ikisinde de ≥ 0,88 |
| H3 | FAR-neg ≤ 0,05, kapsama ≥ 0,88, zor çeyrek kapsaması ≥ 0,88 | aynı |
| H4 | medyan hata azalması ≥ %20 (Wilcoxon p < 0,05), kapsama ≥ 0,88 | aynı |

## 4. Uygulama ayrıntıları

**4a. PR #8 kod düzeltmeleri + inceleme bulguları** (bu dalda):
- `67_m3_pipeline.py`: `accept_agree`, `volume_usable(...) & cal.accept(s)` ile karşılaştırılsın.
- `pipeline.py`: `f.get("mass", 1.0)` → `f["mass"]` (sessiz varsayılan kalksın).
- `90_ablation.py`: geçersiz hacim maskesi satır 5'e de.
- `m3_conformal`: q̂ = ∞ olan grupta kabul kapalı (sonsuz yarıçaplı kabul yok); JSON'a `Infinity` yazılmasın.

**4b. M3 bölge içi tuzak eşiği** (`guvenloc/m3_conformal.py`, `scripts/64_m3_conformal.py`):
- Tuzak çifti: aynı drone karesi × aynı bölgede GNSS önceliğinden (pozitif karo merkezi) ≥ 2,8 km uzak rastgele karo,
  M1'in seçtiği dönme; `66_m3_decoy_pairs.py` altyapısı. Etiket kullanılmaz → dağıtımda da yapılabilir.
- τ_bölge = o bölgenin tuzak skorlarının ⌈(n+1)(1−α)⌉-inci sıra istatistiği. Kural (LORO, sonuçtan önce F8 kararı):
  ortalama |FAR_r − α| ve en büyük FAR_r'yi düşürür ve doğru pozitif kabulünü %10'dan fazla düşürmezse seçilir.
- Bölge başına tuzak sayısı: kare başına 1 (kare sayısı kadar); test bölgelerinin tuzakları G5 hazırlık adımında üretilir.

**4c. q̂ ve κ'nın 7 bölgeden kalibrasyonu:** LORO'da 6 bölge, son sistemde 7 geliştirme bölgesinin hepsi. S'nin eğitimi
eğitim bölgelerinde kalır; S'yi görmüş bölgelerde q̂ için çapraz uydurma (bölge-dışarıda S skoru) kullanılır.

**4d. M2 rolü:** satır 6 konumu = RANSAC merkezi (4a dönmesi), σ̂ = hacim `spread_m` (alt sınır 2 m), kabul = geçerli hacim ∧
S > τ_bölge. H2-ek için satır 6-std aynı protokolle.

**4e. M1 ön-tarama:** her pozitif/negatif çiftte M1-C olasılıklarının en büyük 2 yönü `turbo` ile eşleştirilir (yeni RoMa
çağrısı; dev 7 bölge ≈ 13,4 bin çift × 2 ≈ 1 sa 3090'da), RANSAC inlier'ı büyük olan seçilir, tam çağrı o yönde
(`cache/v1` zaten 4 yönü içerdiği için tam çağrı önbellekten okunur). M1-C'nin güveni eşik üstündeyse ön-tarama
atlanabilir (eşik LORO'da, çağrı ≤ 1,5 kısıtıyla seçilir).

## 5. Günlük plan

| Gün | İş | Çıktı |
|---|---|---|
| G1 (29.11) | PR #7 → `main`; PR #8 hedefi `main` + §4a düzeltmeleri; `85_loro.py`; Faz 6 sisteminin LORO tablosu (§2) | `loro_v1.json`, F8-1 (LORO test başarısızlığını yeniden üretiyor mu?) |
| G2 (30.11) | M3 tuzak eşiği (§4b) + q̂ 7 bölge (§4c), LORO | F8-2 seçim |
| G3 (1.12) | M2 rolü (§4d), H2-ek LORO; M4 satır 7 LORO (σ̂ ile / sabit) | F8-3 |
| G4 (2.12) | M1 ön-tarama (§4e, GPU ≈ 1 sa), LORO; **ön-kayıt** `h1_v4/h2_v4/h3_v2/h4_v2` commit + push | ön-kayıt commit kimliği |
| G5 (3.12) | Test hazırlığı (etiketsiz: tuzak çiftleri + ön-tarama 02/03/06) → `81_freeze.py --version v2` → tek koşu | `results/faz8/final/`, kilitler |
| G6–G7 (4–5.12) | `docs/faz8_test.md`, ablasyon v2, rapor metni (aşağıdaki şablon), danışman özeti; `v1.1` etiketi | rapor |

Zaman yetmezse öncelik: M3 (4b–4c) > M2 rolü (4d) > M1 ön-tarama (4e). Yetişmeyen değişiklik ön-kayda girmez, Faz 6 hâliyle kalır.

## 6. Raporda yazım şablonu

> İlk değerlendirmede (Faz 6, ön-kayıtlı, tek sefer) H4 sağlandı; H1–H3 sağlanmadı. Başarısızlık nedenleri test kırılımlarından
> belirlendi: M1-C'nin bölgeler arası genelleme eksikliği, M2 skorunun inlier sayısına üstün olmaması ve M3 eşiğinin bölgeler
> arası taşınmaması. Yöntemler yalnız geliştirme bölgelerinde, bölge-dışarıda çapraz doğrulamayla revize edildi, ölçütler
> değiştirilmeden yeniden ön-kaydedildi ve aynı test bölgelerinde ikinci kez, tek sefer değerlendirildi. Revizyonlar ilk test
> sonuçlarından haberdar olarak tasarlandığından ikinci değerlendirme bağımsız bir doğrulama değildir; iki sonuç birlikte verilmiştir.
