# Rapor metni — revize yöntem ve ikinci değerlendirme (Faz 8)

> Bu metin sonuç raporunun "Bulgular" bölümüne, Faz 6 sonuçlarından **sonra** girer. Faz 6 sonuçları birincil sonuçtur ve
> değiştirilmeden verilir (`docs/faz6_test.md`). Sayıların kaynağı: `docs/faz8_test.md`, `docs/sonuclar/faz8/final/`,
> kararlar `docs/faz8_kararlar.md` (F8-1 … F8-8).

## 1. Özet paragraf (plan §6 şablonu, sonuçla tamamlandı)

İlk değerlendirmede (Faz 6; ön-kayıtlı, test bölgeleri 02, 03 ve 06'da tek sefer) H4 sağlandı; H1–H3 sağlanmadı.
Başarısızlığın nedenleri test kırılımlarından belirlendi: M1-C'nin bölgeler arası genelleme eksikliği, M2 skorunun inlier
sayısından üstün olmaması ve M3 eşiğinin bölgeler arasında taşınmaması. Yöntemler yalnızca geliştirme bölgelerinde
(7 bölge), bölge grubu dışarıda bırakılarak çapraz doğrulamayla (LORO) revize edildi. Modüllerin rolleri ve önerideki
mimari değiştirilmedi. Ölçütler değiştirilmeden yeniden ön-kaydedildi ve aynı test bölgelerinde ikinci kez, tek sefer
değerlendirildi. İkinci değerlendirmede hiçbir hipotez bütün ölçütleriyle sağlanmadı. H1'in çağrı ölçütü ve H3'ün kapsama
ölçütü tek başına sağlandı, ancak Faz 6'da sağlanan H4 sağlanmadı. Revizyonlar ilk test sonuçlarından haberdar olarak
tasarlandığı için ikinci değerlendirme bağımsız bir doğrulama değildir. İki sonuç birlikte verilmiştir.

## 2. Revizyonlar (önerinin içinde, modül rolleri korunarak)

Bütün seçimler geliştirme bölgelerinde (eğitim 01, 04, 08, 09, 10; kalibrasyon 05, 11) yapıldı. Katlar bölge grubuna
göre kuruldu: {01}, {04}, {05}, {08, 09}, {10}, {11}. Seçim kuralları sonuç görülmeden yazıldı. Test bölgeleri ön-kayıt ve
dondurmadan önce açılmadı.

| Modül | Faz 6 | Faz 8 (ön-kayıt `h1_v4`, `h2_v4`, `h3_v2`, `h4_v2`) |
|---|---|---|
| M1 (M1-C) | 4 eğitim bölgesi, doğrulama 04'te erken durdurma | Aynı mimari ve yapılandırma (C8-eşdeğişkin ağ, 3 tohum, TTA, güvene bağlı bütçe 4e). Eğitim 7 geliştirme bölgesiyle, sabit 9. epoch. Bütçe eşiği q aynı kuralla 7 bölgede seçildi (0,825) |
| M2 (hacim) | Konum = hacim tepesi, skor S, σ̂ = hacim yayılımı | Değişmedi |
| M3 (conformal) | τ ve q̂ iki kalibrasyon bölgesinden | τ kuralı aynı. q̂ 7 geliştirme bölgesinden. Bölge içi etiketsiz tuzak eşiği ikincil satır olarak |
| M4 (filtre) | Ayar ve κ Faz 5'ten | Yöntem aynı. Ayar ve κ 7 geliştirme bölgesinden (κ = 2,53; Faz 6: 3,25) |

Planlanan iki değişiklik, önerinin dışına çıktıkları için uygulanmadı (F8-4):

- M2'nin rolünü yalnızca belirsizlik tahminine indirmek ve buna ek bir ölçüt (H2-ek) tanımlamak;
- M1 için ucuz bir RoMa ön-taraması.

## 3. Sonuçlar

**Tablo X.** Ön-kayıtlı hipotezler: Faz 6 (birincil) ve Faz 8 (ikinci değerlendirme), test 02 + 03 + 06.

| | Ölçüt | Faz 6 | Faz 8 |
|---|---|---|---|
| H1 (i) | M1-C medyan yön hatası ≤ 10° | 82,4° ✗ | 35,8° ✗ |
| H1 (ii) | çağrı / pozitif kare ≤ 1,5 | 1,59 ✗ | 1,47 ✓ |
| H1 (iii) | başarı@25 farkı (4e − 2), %95 GA alt sınırı > −0,03 | −0,033 ✗ | −0,034 ✗ |
| H2 (i) | yanlış kabul 5a < 4a (McNemar) | 0,165 > 0,103 ✗ | 0,168 > 0,100 ✗ |
| H2 (ii) | AUROC farkı GA alt sınırı > 0 | −0,002 ✗ | −0,003 ✗ |
| H3 (i) | FAR-neg ≤ 0,05 | 0,088 ✗ | 0,089 ✗ |
| H3 (ii) | kapsama ≥ 0,88 | 0,875 ✗ | 0,891 ✓ |
| H3 (iii) | zor çeyrek kapsaması ≥ 0,88 | 0,669 ✗ | 0,724 ✗ |
| H4 (i) | medyan hata azalması ≥ %20 ve Wilcoxon p < 0,05 | %86,5; p = 3·10⁻¹⁵ ✓ | %84,8; p = 0,077 ✗ |
| H4 (ii) | filtre kapsaması ≥ 0,88 | 0,906 ✓ | 0,861 ✗ |
| | **Sağlanan hipotez** | **H4** | **yok** |

**Tablo Y.** Ablasyon (test, Faz 8). Satır 1–3 M1'den bağımsızdır ve Faz 6 ile aynıdır.

| # | Yöntem | başarı@25 [%95 GA] | başarı@50 | medyan hata | FAR-neg | çağrı/kare | kapsama |
|---|---|---|---|---|---|---|---|
| 1 | RoMa v2 (0°) + RANSAC | 0,352 [0,268; 0,434] | 0,443 | 298 m | 0,078 | 1,00 | – |
| 2 | 4 yön + en çok inlier | 0,399 [0,311; 0,486] | 0,505 | 37 m | 0,082 | 4,00 | – |
| 4 | + M1-C (4e) | 0,377 [0,287; 0,466] | 0,475 | 160 m | 0,081 | 1,84 | – |
| 5 | + M2 | 0,356 [0,270; 0,442] | 0,458 | 199 m | 0,147 | 1,00 | – |
| 6 | + M3 | 0,356 [0,270; 0,440] | 0,456 | 199 m | 0,089 | 1,00 | 0,891 |
| 7 | + M4 | 0,425 [0,335; 0,516] | 0,583 | 30 m | – | 1,00 | 0,861 |

## 4. Tartışma

**M1.** Eğitim verisinin 4 bölgeden 7 bölgeye genişletilmesi test yön hatasını yarıdan fazla düşürdü (82,4° → 35,8°).
Güvene bağlı bütçe, çağrı ölçütünü sağladı (1,47). Ancak geliştirme verisindeki grup katlarında ağ, görülmemiş bölgede
şans düzeyine düşebiliyor (08 + 09 dışarıdayken 87,7°). Etiketler doğru, hatalar belirli bir yöne yığılmıyor. Bu yüzden
genelleme açığı, sıfırdan eğitilen küçük ağın bölge dokusunu öğrenmesiyle açıklanabilir. Kâhin dönme bile başarı@25'i
satır 2'nin üstüne çıkarmıyor (Faz 2 ve testte 4k). Bu nedenle (iii) ölçütü bu eşleştiriciyle yapısal olarak zordur.
M1'in sisteme gerçek katkısı çağrı ve süre tasarrufudur.

**M3.** q̂'nın 7 bölgeden kestirilmesi kapsama ölçütünü sağladı (0,875 → 0,891). Yanlış kabul oranı değişmedi
(0,088 → 0,089), çünkü τ kuralı değişmedi ve negatiflerin skor düzeyi bölgeye bağlı (06: 0,152). Bölge içi etiketsiz tuzak
eşiği ikincil satırdadır. Her test bölgesinde τ, yalnızca o bölgenin GNSS önceliğinden uzak, etiketsiz tuzak çiftlerinden
hesaplandı. Bu satırda yanlış kabul 0,089'dan 0,052'ye indi (06: 0,152 → 0,024; 02: 0,078 → 0,057; 03: 0,076 → 0,056),
kapsama 0,905. Bu eşik ana satıra girmedi, çünkü sonuçtan önce yazılmış seçim kuralını geliştirme verisinde sağlamadı.
Kuralın "en büyük FAR" şartı, yöntemin uygulanamadığı ve tuzak çifti olmayan 10 bölgesine bağlı kaldı (F8-2). Sonradan
kural değiştirilmedi (F8-5a). Sonuç ikincil bulgu olarak verilir ve gelecek çalışma için en güçlü adaydır.

**M4.** Filtre medyan hatayı yine büyük ölçüde azalttı (199 → 30 m, %84,8), ancak bölgeler arası değişkenlik arttı ve
Wilcoxon testi anlamlılık sınırını aştı (p = 0,077). Kapsama 0,861'de kaldı. Test sonrası denetim
(`scripts/84_faz8_h4_audit.py`) dört bileşimle yapıldı: ölçüm ve ayar Faz 6 ya da Faz 8'den. Denetim Faz 6 ve Faz 8 resmî
sonuçlarını birebir üretti, yani kod hatası yoktur ve kilit açılmadı. Düşüşün iki kaynağı var:

1. Yeni M1-C dönmeleri. Ortalama yön hatası iyileşse de 02'de tek kare ölçümleri filtreyi daha çok yanılttı. 02'nin
   medyan hatası 146 m'den 261 m'ye çıktı.
2. Yedi bölgeden seçilen daha küçük κ. Geliştirmede %90 kapsama verirken testte 0,84–0,86 verdi.

Bu denetim açıklayıcıdır ve resmî sonucu değiştirmez.

**Genel.** Geliştirme verisindeki iyileşmeler teste tam taşınmadı. Grup LORO'sunda revize sistem H4'ü 6 katın 4'ünde
sağlıyordu (Faz 6 sistemi 1/6), testte sağlamadı. Yalnızca 7 geliştirme bölgesi, test bölgelerinin davranışını
öngörmeye yetmiyor. H4 sonucu, ayar seçimlerine (κ, M1 dönmesi) duyarlıdır.

## 5. Sınırlılıklar ve gelecek çalışma

- İkinci değerlendirme, ilk test sonuçlarından haberdar olarak tasarlandığı için bağımsız doğrulama değildir. Bağımsız
  doğrulama, başka bir veri kümesi ya da yeni bölgelerle gelecek çalışmadır.
- Geliştirme bölgesi sayısı (7) az, katlar küçük ve heterojen. 10 bölgesinde 144 kare var, ham etiketli ve tuzak çifti yok.
- M1-C sıfırdan ve az sayıda bölgeyle eğitildi. Önceden eğitilmiş özellikler ya da çok bölgeli eğitim önerideki M1
  tanımının dışında kalır, ayrı bir keşif deneyi olarak ele alınmalıdır.
- Bölge içi tuzak eşiği yalnızca ikincil satırda test edildi. Ana yöntem olarak ön-kayıtla doğrulanması gelecek çalışmadır.
- Prototip ve açık kaynak paketi Faz 6 (birincil) ayarlarını kullanır (F8-8).
