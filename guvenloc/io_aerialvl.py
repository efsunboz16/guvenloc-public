"""AerialVL (He vd., RA-L 2024) adaptörü — `io_visloc` ile aynı arayüz: Region (frames, sat_path, georef) ve çift tablosu.

Veri (scripts/99_aerialvl_fetch.py): <kök>/selection.csv, <kök>/{long,short}_trajtr/<uçuş>/@<ms>@<boylam>@<enlem>@.png,
<kök>/geo_referenced_map/@large_map@…@.tif (EPSG:4326, ≈ 0,96 m/px). Uçuş kimliği: tarih sırasıyla A01…A11 (çift
kimliklerinde '_' ayraç olduğundan uçuş adı yerine). Kare numarası: uçuş içinde zaman sırası, 1'den.
  ölçek  kare başına irtifa yok → uçuş ölçeği (m/px) 99_aerialvl_scale.py'den; `height`/`agl_m` = NaN
  yön    veri setinin README'si: kareler doğuya bakar → Phi1 = 90° (ölçek ölçümünde 89–92°)
  harita küçük harita büyüğün içinde; bütün uçuşlarda büyük harita kullanılır

Çiftler (configs/aerialvl_prereg.yaml `pairs`): pozitif karo pairs.py ile aynı (karo = ayak izi köşegeni + 2 × 200 m,
merkez GT'den diskte ≤ 200 m). Bütün uçuşlar aynı bölgede olduğundan negatif yalnız mesafeyle: GT'den ≥ 2,8 km, yer yoksa
≥ 1,4 km. Tuzak: öncelikten (pozitif karo merkezi) ≥ 2,8 km (yoksa 1,4 km) ve karenin negatif karosundan ≥ 1 karo kenarı
uzak, ayrı RNG akışı (86_trap_pairs.sample_trap ile aynı kural).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from guvenloc.geo import GeoRef
from guvenloc.io_visloc import Region
from guvenloc.pairs import (
    PAIR_COLUMNS,
    _sample_far_point,
    enu_offset_m,
    offset_latlon,
    random_point_in_map,
    tile_in_map_fraction,
)

IMAGE_WH = (2048, 1536)
HEADING_DEG = 90.0
RNG_REGION0, TRAP_STREAM = 1000, 86                # UAV-VisLoc bölge tohumlarıyla (1–11) çakışmaz


def sequence_ids(selection: pd.DataFrame) -> dict[str, str]:
    """{A01: uçuş adı, …}, uçuş adının (tarih-saat) sırasıyla."""
    return {f"A{k:02d}": s for k, s in enumerate(sorted(selection.seq.unique()), 1)}


def map_path(root: str | Path) -> Path:
    tifs = sorted(Path(root).glob("geo_referenced_map/@large_map@*.tif"))
    if len(tifs) != 1:
        raise FileNotFoundError(f"{root}: 1 büyük harita bekleniyordu, {len(tifs)} bulundu")
    return tifs[0]


def load_regions(root: str | Path, scale_json: str | Path) -> dict[str, Region]:
    """Bütün uçuşlar. frames: num, filename (köke göreli), t_ms, lat, lon, Phi1, height (NaN), drone_m_per_px."""
    import rasterio

    root = Path(root)
    sel = pd.read_csv(root / "selection.csv")
    scale = json.loads(Path(scale_json).read_text(encoding="utf-8"))["sequences"]
    sat = map_path(root)
    with rasterio.open(sat) as ds:
        if ds.crs is None or ds.crs.to_epsg() != 4326:
            raise ValueError(f"{sat}: EPSG:4326 bekleniyordu, {ds.crs} bulundu")
        b = ds.bounds
        ref = GeoRef(b.top, b.left, b.bottom, b.right, ds.width, ds.height)
    out = {}
    for rid, seq in sequence_ids(sel).items():
        s = scale[seq]
        if s["status"] != "ok" or s["per_frame_interpolation"]:
            raise ValueError(f"{seq}: uçuş ölçeği tek değer değil ({s})")
        g = sel[sel.seq == seq].sort_values("t_ms").reset_index(drop=True)
        fr = pd.DataFrame({"num": np.arange(1, len(g) + 1), "filename": g.file, "t_ms": g.t_ms, "lat": g.lat, "lon": g.lon,
                           "height": np.nan, "Phi1": HEADING_DEG, "drone_m_per_px": float(s["m_per_px"])})
        out[rid] = Region(rid, root, fr, sat, ref)
    return out


def tile_size_m(m_per_px: float, offset_m: float) -> float:
    """pairs.tile_size_for (adaptive) ile aynı kural; ayak izi AGL yerine uçuş ölçeğinden."""
    return m_per_px * math.hypot(*IMAGE_WH) + 2 * offset_m


def sample_trap(ref, prior, avoid, size_m, min_dist, cfg, rng):
    for _ in range(int(cfg["max_tries"])):
        p = random_point_in_map(ref, rng)
        d = math.hypot(*enu_offset_m(*prior, *p))
        if d < min_dist or tile_in_map_fraction(ref, *p, size_m) < cfg["neg_min_tile_in_map"]:
            continue
        if avoid is not None and math.hypot(*enu_offset_m(*avoid, *p)) < size_m:
            continue
        return p, d
    return None, None


def make_pairs(regions: dict[str, Region], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(değerlendirme çiftleri: kare başına 1 pozitif + 1 negatif, tuzak çiftleri); sütunlar pairs.PAIR_COLUMNS."""
    seed, px, off = int(cfg["seed"]), int(cfg["tile_px"]), float(cfg["tile_offset_m"])
    near, far = float(cfg["hard_neg_fallback_dist_m"]), float(cfg["hard_neg_min_dist_m"])
    pairs, traps = [], []
    for k, rid in enumerate(sorted(regions), 1):
        reg = regions[rid]
        ref = reg.georef
        for fr in reg.frames.itertuples():
            stem, lat, lon = f"{rid}_{fr.num:04d}", float(fr.lat), float(fr.lon)
            size = tile_size_m(fr.drone_m_per_px, off)
            mpp = size / px
            base = {"drone_path": fr.filename, "region": rid, "split": "aerialvl", "gt_heading": fr.Phi1,
                    "scale_s": fr.drone_m_per_px / mpp, "tile_size_m": size, "tile_px": px, "drone_lat": lat,
                    "drone_lon": lon, "height": np.nan, "agl_m": np.nan, "drone_m_per_px": fr.drone_m_per_px,
                    "terrain": "", "tile_region": rid, "gt_x": np.nan, "gt_y": np.nan, "tile_offset_m": np.nan,
                    "neg_dist_m": np.nan}
            rng = np.random.default_rng([seed, RNG_REGION0 + k, int(fr.num)])
            r, a = off * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
            de, dn = r * math.cos(a), r * math.sin(a)
            prior = offset_latlon(lat, lon, de, dn)

            def row(kind, label, neg_type, p, base=base, stem=stem, size=size, ref=ref, **extra):
                return {**base, "pair_id": f"{stem}_{kind}", "tile_path": f"tiles/{stem}_{kind}.jpg", "label": label,
                        "neg_type": neg_type, "tile_lat": p[0], "tile_lon": p[1],
                        "tile_in_map": tile_in_map_fraction(ref, *p, size), **extra}

            pairs.append(row("pos", "pos", "pos", prior, gt_x=px / 2 - de / mpp, gt_y=px / 2 + dn / mpp, tile_offset_m=r))
            neg = None
            for dist in (far, near):
                neg, d = _sample_far_point(ref, lat, lon, dist, cfg, rng, size)
                if neg is not None:
                    pairs.append(row("far0", "neg", "far", neg, neg_dist_m=d))
                    break
            rng = np.random.default_rng([seed, RNG_REGION0 + k, int(fr.num), TRAP_STREAM])
            for dist in (far, near):
                p, d = sample_trap(ref, prior, neg, size, dist, cfg, rng)
                if p is not None:
                    traps.append(row("trap0", "neg", "trap", p, neg_dist_m=d))
                    break
    return pd.DataFrame(pairs)[PAIR_COLUMNS], pd.DataFrame(traps)[PAIR_COLUMNS]
