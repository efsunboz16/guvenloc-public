"""Yayın revizyonu (madde 3) — AerialVL veri yapısını yoklar. Eşleştirici ÇALIŞTIRMAZ, sonuç üretmez.

  python scripts/99_aerialvl_probe.py --root D:/veri/AerialVL          # → results/post/aerialvl_probe.txt

Amaç: veri adaptörünü (guvenloc/io_aerialvl.py) doğru yazabilmek için klasör yapısını, dosya türlerini, meta veri
sütunlarını (GPS, irtifa, yön, zaman), görüntü boyutlarını ve uydu haritasının georeferansını görmek. Görüntü
İÇERİĞİNE bakmaz ve ön-kayıttan önce çalıştırılması ön-kaydı bozmaz (yalnız biçim bilgisi). Çıktı dosyasını gönderin.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
TAB = {".csv", ".txt", ".json", ".yaml", ".yml", ".kml", ".tfw", ".pgw", ".jgw", ".aux", ".xml", ".prj"}


def img_size(p: Path):
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(p) as im:
            return f"{im.size[0]}x{im.size[1]} {im.mode}"
    except Exception as e:                               # noqa: BLE001
        return f"? ({type(e).__name__})"


def geotiff_info(p: Path) -> str:
    try:
        import rasterio
        with rasterio.open(p) as ds:
            return f"crs={ds.crs} bounds={tuple(round(v, 6) for v in ds.bounds)} res={ds.res} size={ds.width}x{ds.height}"
    except Exception as e:                               # noqa: BLE001
        first = type(e).__name__                         # rasterio yok ya da okuyamadı: tifffile ile dene
    try:
        import tifffile
        with tifffile.TiffFile(p) as t:
            tags = t.pages[0].tags
            keys = [k for k in ("ModelPixelScaleTag", "ModelTiepointTag", "GeoKeyDirectoryTag") if k in tags]
            return "geotiff tags: " + ", ".join(f"{k}={tags[k].value}" for k in keys) if keys else "no geotiff tags"
    except Exception as e:                               # noqa: BLE001
        return f"(rasterio/tifffile yok ya da okunamadı: {first}, {type(e).__name__})"


def head_text(p: Path, n: int = 6) -> list[str]:
    try:
        from itertools import islice
        with open(p, encoding="utf-8", errors="replace") as f:
            return [x.rstrip()[:300] for x in islice(f, n)]
    except Exception as e:                               # noqa: BLE001
        return [f"(okunamadı: {e})"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/post/aerialvl_probe.txt")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.exists():
        sys.exit(f"yok: {root}")
    L = [f"# AerialVL yoklaması: {root}", ""]
    by_dir: dict[Path, Counter] = defaultdict(Counter)
    samples: dict[Path, list[Path]] = defaultdict(list)
    total = 0
    for dp, _, fns in os.walk(root):
        d = Path(dp)
        for fn in fns:
            ext = Path(fn).suffix.lower()
            by_dir[d][ext] += 1
            total += 1
            if len(samples[d]) < 3:
                samples[d].append(d / fn)
    L.append(f"toplam dosya: {total}, klasör: {len(by_dir)}")
    L.append("")
    L.append("## Klasörler (dosya türü sayıları ve örnek adlar)")
    for d in sorted(by_dir):
        rel = d.relative_to(root)
        L.append(f"- {rel}/  " + ", ".join(f"{e or '(uzantısız)'}:{c}" for e, c in by_dir[d].most_common()))
        for s in samples[d]:
            L.append(f"    · {s.name}  ({s.stat().st_size / 1e6:.2f} MB)")
    L.append("")
    L.append("## Tablo/metin dosyalarının ilk satırları")
    seen = 0
    for d in sorted(by_dir):
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in TAB and seen < 40:
                seen += 1
                L.append(f"### {p.relative_to(root)}")
                L += [f"    {x}" for x in head_text(p)]
                if p.suffix.lower() == ".csv":
                    try:
                        with open(p, encoding="utf-8", errors="replace") as f:
                            L.append(f"    satır sayısı: {sum(1 for _ in csv.reader(f)) - 1}")
                    except Exception as e:               # noqa: BLE001
                        L.append(f"    satır sayısı: ? ({type(e).__name__})")
    L.append("")
    L.append("## Görüntüler (klasör başına ilk örnek: boyut; .tif için georeferans)")
    for d in sorted(by_dir):
        imgs = [p for p in samples[d] if p.suffix.lower() in IMG]
        if imgs:
            p = imgs[0]
            info = img_size(p)
            if p.suffix.lower() in {".tif", ".tiff"}:
                info += " | " + geotiff_info(p)
            L.append(f"- {p.relative_to(root)}: {info}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:200]))
    print(f"\nyazıldı: {out} — bu dosyayı gönderin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
