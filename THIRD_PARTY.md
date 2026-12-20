# Üçüncü taraf bileşenler ve veri

`LICENSE` (MIT) yalnızca bu depodaki **kodu** kapsar. Aşağıdakiler bu depoda dağıtılmaz; her biri kendi
koşullarıyla ayrıca edinilir (F6-6, `docs/faz6_test.md`).

| Bileşen | Kullanım | Lisans | Depoda / pakette |
|---|---|---|---|
| [RoMa v2](https://github.com/Parskatt/RoMaV2) (`romav2` 2.0.1) | donuk eşleştirici | MIT | yok; `pip`, ağırlıklar ilk çalıştırmada indirilir |
| [DINOv3](https://github.com/facebookresearch/dinov3) | RoMa v2'nin omurgası | DINOv3 License (Meta) | yok; `torch.hub` ile indirilir, koşulları kullanıcı kabul eder |
| [UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc) (Xu vd., 2024) | drone kareleri, uydu haritaları, GPS | kullandığımız 2024 sürümünde **belirtilmemiş**; 2026 Zenodo sürümü "Academic Research Use Only License" (GitHub deposunda lisans yok, README yalnız atıf istiyor; arXiv sayfasındaki CC0 makale metni içindir, veriyi kapsamaz); uydu haritaları Google Maps kaynaklı | veri kümesi dağıtılmaz; depoda ve dergi makalesinde UAV-VisLoc görüntüsü yok (README'deki üç tanıtım ekran görüntüsü 20.12.2026'da kaldırıldı; git geçmişinde kalır); yalnız dosya adı listeleri, bölge ayrımı ve bizim türettiğimiz geometri/etiketler (sürüm paketi `meta/`) |
| [AerialVL](https://huggingface.co/datasets/hmf21/AerialVL) (He vd., 2024) | dış test: drone kareleri, uydu haritası, GPS | CC BY 4.0 (Hugging Face veri kartı); harita Google Earth kaynaklı, lisans onu kapsamaz | veri kümesi dağıtılmaz; makalenin Şekil 1'inde ve README'deki kopyasında (`docs/gorseller/genel_bakis.png`) iki drone karesi (kırpılmış, üzeri çizilmiş), şeklin kaynağı `docs/sekil_kaynak/tmlr_fig1.pdf`'te üç kare, atıfla; `scripts/99_aerialvl_fetch.py` ile indirilir |
| MegaDepth-1500, WxBS | Faz 1 tekrarlama kıyasları | kendi koşulları | yok; `scripts/10_download_data.sh` yönergesi |

**Modül 1 ağırlıkları** (sürüm paketi `weights/`) sıfırdan, UAV-VisLoc eğitim bölgelerinin (01, 08, 09, 10) kareleriyle
eğitilmiş küçük bir CNN'dir; önceden eğitilmiş bir modelden türetilmemiştir. Veri kümesinin lisansı belirtilmediği
için ağırlıklar ve meta veri **yalnız araştırma amaçlı** paylaşılır; kullanımda UAV-VisLoc'a atıf yapılmalıdır.

Veri kümesini kullanırsanız:

```bibtex
@article{xu2024uavvisloc,
  title   = {UAV-VisLoc: A Large-scale Dataset for UAV Visual Localization},
  author  = {Xu, Wenjia and Yao, Yaxuan and Cao, Jiaqi and Wei, Zhiwei and Liu, Chunbo and Wang, Jiuniu and Peng, Mugen},
  journal = {arXiv preprint arXiv:2405.11936},
  year    = {2024}
}
```
