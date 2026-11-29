# Danışman özeti — Faz 8 (revizyon ve ikinci değerlendirme), 29.11.2026

**Kısaca:** İkinci değerlendirmede hiçbir hipotez tam sağlanmadı. Faz 6'da sağlanan H4 bu kez sağlanmadı. Faz 6 sonuçları
birincil sonuç olarak kalıyor. Faz 8 raporda ayrı bir tabloda ve açıklık notuyla veriliyor.

## Ne yapıldı

- Faz 6'daki başarısızlıkların nedenleri yalnızca geliştirme bölgelerinde (7 bölge) incelendi. Her seferinde bir bölge
  grubu dışarıda bırakılarak çapraz doğrulama yapıldı.
- Önerinin dışına çıkılmadı, modüllerin rolleri değiştirilmedi. Yapılan değişiklikler:
  - **M1:** aynı ağ, 4 yerine 7 bölgeyle eğitildi.
  - **M3:** kalibrasyon 2 yerine 7 bölgeden yapıldı.
  - **M4:** ayar 7 bölgeden seçildi.
  - **M2:** değişmedi.
- Plandaki iki değişiklik önerinin dışına çıktığı için uygulanmadı: M2'nin rolünü değiştirmek ve M1'e ek bir eşleştirme
  adımı eklemek.
- Ölçütler Faz 6 ile birebir aynı tutuldu ve testten önce GitHub'a kaydedildi. Test bölgeleri (02, 03, 06) bir kez
  değerlendirildi.

## Sonuç

| | Faz 6 (birincil) | Faz 8 |
|---|---|---|
| H1: yön tahmini | ✗ (yön hatası 82°) | ✗ (yön hatası **36°**; çağrı ölçütü ✓) |
| H2: hacim skoru | ✗ | ✗ |
| H3: güven dairesi | ✗ (kapsama 0,875) | ✗ (kapsama **0,891** ✓; yanlış kabul 0,089, hedef 0,05) |
| H4: filtre | **✓** | ✗ (hata 199 → 30 m, ama p = 0,077 ve kapsama 0,861) |

**H4 neden düştü?** Bir kod hatası olup olmadığı test sonrasında denetlendi. Hata yok: iki sonuç da birebir yeniden
üretiliyor, test yeniden koşulmadı. Düşüşün iki nedeni var:

- Yeni M1 yön tahminleri ortalamada daha iyi, ama 02 bölgesinde filtreyi daha çok yanıltıyor.
- Yedi bölgeden seçilen ayar testte biraz dar kalıyor.

Sonuç olarak H4, ayar seçimlerine duyarlı çıktı. Bu, raporda sınırlılık olarak yazılıyor.

**Olumlu bulgular:**

- M1'in yön hatası yarıdan fazla azaldı.
- M3'ün kapsaması hedefe ulaştı.
- Bölge içi etiketsiz "tuzak" eşiği (ikincil analiz) yanlış kabulü 0,089'dan 0,052'ye indirdi. En kötü bölge 06'da
  0,152'den 0,024'e düştü. Kural gereği ana sisteme girmedi, ama gelecek çalışma için en güçlü aday.

## Raporda nasıl yazılacak

- Önce Faz 6 (birincil), sonra Faz 8, ayrı tabloda verilecek.
- Açıklık notu eklenecek: revizyonlar ilk test sonuçları görülerek tasarlandı, bu yüzden ikinci değerlendirme bağımsız
  bir doğrulama değil.
- Rapor metninin taslağı: `docs/faz8_rapor.md`. Ayrıntılar: `docs/faz8_test.md`, kararlar: `docs/faz8_kararlar.md`.
- Prototip ve açık kaynak paketi Faz 6 sürümünde kalıyor.

## Görüşünüzü almak istediğimiz konular

1. Faz 8'in raporda bu biçimde verilmesi (birincil Faz 6, ek Faz 8, açıklık notu) uygun mu?
2. Makale aşamasında bağımsız doğrulama için **başka bir veri kümesiyle** test yapmak.
3. M1 için **önceden eğitilmiş özelliklerle** keşif amaçlı bir deneme. Önerideki M1 tanımının dışında kalacağı için yalnızca
   gelecek çalışma olarak ve ayrı raporlanarak yapılabilir.
