"""Faz 8 §4b – bölge içi tuzak çiftleri: her drone karesi × aynı bölgede GNSS önceliğinden uzak rastgele karo.

  python scripts/86_trap_pairs.py                    # geliştirme (train + calib) → data/pairs/trap_v1.csv

Test bölgeleri (02, 03, 06) burada üretilmez: G5'te v2 dondurması ve final_guard (sürüm parametreli) ile eklenecek.

Öncelik = karenin pozitif karosunun merkezi (GNSS önceliği, GT'den ≤ 200 m kaymış). Tuzak karo: aynı bölge,
öncelikten ≥ hard_neg_min_dist_m (2,8 km), sığmazsa ≥ hard_neg_fallback_dist_m (1,4 km); o da sığmazsa tuzak yok
(pairs.py zor negatif kuralı, configs/pairs.yaml). Ayrıca karenin hard0 karosunun merkezinden ≥ 1 karo kenarı uzak
(tuzak, değerlendirilen negatifin kopyası olmasın). RNG: (seed, bölge, kare, 86) — pairs_v1'in akışından ayrı.
Tuzak etiket kullanmaz: dağıtımda da üretilebilir (yalnız öncelik ve harita). Boyut/ölçek pozitif satırdan.
Önbellek: python scripts/30_build_cache.py data/UAV_VisLoc_dataset --pairs data/pairs/trap_v1.csv --cache cache/trap_v1
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guvenloc.io_visloc import find_root, load_region
from guvenloc.pairs import enu_offset_m, random_point_in_map, tile_in_map_fraction

TEST = {"02", "03", "06"}
STREAM = 86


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


def make_traps(pairs: pd.DataFrame, root: Path, cfg: dict) -> pd.DataFrame:
    pos = pairs[pairs.label == "pos"]
    hard = pairs[pairs.neg_type == "hard"].set_index(pairs.pair_id.str.removesuffix("_hard0")[pairs.neg_type == "hard"])
    rows = []
    for rid, g in pos.groupby("region"):
        ref = load_region(root, rid).georef
        for r in g.itertuples(index=False):
            stem = r.pair_id.removesuffix("_pos")
            num = int(stem.split("_")[1])
            rng = np.random.default_rng([int(cfg["seed"]), int(rid), num, STREAM])
            prior = (r.tile_lat, r.tile_lon)
            avoid = (hard.loc[stem, "tile_lat"], hard.loc[stem, "tile_lon"]) if stem in hard.index else None
            p, d = sample_trap(ref, prior, avoid, r.tile_size_m, cfg["hard_neg_min_dist_m"], cfg, rng)
            if p is None:
                p, d = sample_trap(ref, prior, avoid, r.tile_size_m, cfg["hard_neg_fallback_dist_m"], cfg, rng)
            if p is None:
                continue
            x = r._asdict()
            x.update(pair_id=f"{stem}_trap0", tile_path=f"tiles/{stem}_trap0.jpg", label="neg", neg_type="trap",
                     tile_lat=p[0], tile_lon=p[1], gt_x=np.nan, gt_y=np.nan, tile_offset_m=np.nan, neg_dist_m=d,
                     tile_in_map=tile_in_map_fraction(ref, *p, r.tile_size_m))
            rows.append(x)
    return pd.DataFrame(rows)[list(pairs.columns)]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/UAV_VisLoc_dataset"))
    a = ap.parse_args()
    cfg = yaml.safe_load(Path("configs/pairs.yaml").read_text(encoding="utf-8"))
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    pairs, out = pairs[pairs.split.isin(["train", "calib"])], Path("data/pairs/trap_v1.csv")
    assert not TEST & set(pairs.region)
    t = make_traps(pairs, find_root(a.root), cfg)
    t.to_csv(out, index=False)
    n_pos = pairs[pairs.label == "pos"].groupby("region").size()
    n_t = t.groupby("region").size().reindex(n_pos.index, fill_value=0)
    d = t.groupby("region").neg_dist_m.agg(["min", "median"]).reindex(n_pos.index)
    print(f"{out}: {len(t)} tuzak çifti")
    for rid in n_pos.index:
        print(f"  {rid}: {n_t[rid]} / {n_pos[rid]} kare, uzaklık min {d.loc[rid, 'min']:.0f} m, "
              f"medyan {d.loc[rid, 'median']:.0f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
