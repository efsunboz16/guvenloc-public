"""Faz 8 F8-4 – çapraz uydurmalı M1-C dönme olasılıkları (geliştirme bölgeleri; test bölgeleri okunmaz).

  python scripts/88_m1_crossfit.py          # → results/faz8/m1cv_probs.csv

Her geliştirme çifti (pairs_v1: pos, hard0, easy0) ve tuzak çifti (trap_v1), o bölgeyi/grubu GÖRMEMİŞ kat modeliyle:
{01} → m1c_D2_olcek_rot90_loro01, {04} → loro04, {05} → loro05, {08, 09} → loro0809 (F8-3a), {10} → loro10, {11} → loro11.
Tek tohum (F8-1b), TTA açık (`@tta`, Faz 6 birleşimiyle aynı TTA). Karolar 56.tiles_for ile aynı kesim (513 px), diske
yazılmadan parça parça (disk). Çıktı: pair_id, region, kind (pairs/trap), model, p0, p90, p180, p270, phi_hat.
Son sistemde (test) dönmeler 7 bölgeyle eğitilmiş 3 tohumlu birleşimden (`_dev7`) gelir; kalibrasyonda kat modelleri
(tek tohum, 6 bölge) → kalibrasyon dönmeleri testtekinden biraz kötü olabilir (temkinli yönde).
"""
from __future__ import annotations

import importlib.util
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc.io_visloc import crop_square_m, load_region


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R56 = _load("m1c56", "scripts/56_m1c_roma.py")
TEST = {"02", "03", "06"}
FOLD_MODEL = {"01": "loro01", "04": "loro04", "05": "loro05", "08": "loro0809", "09": "loro0809",
              "10": "loro10", "11": "loro11"}
OUT = Path("results/faz8/m1cv_probs.csv")
CHUNK = 512


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    p = p[p.split.isin(["train", "calib"])].assign(kind="pairs")
    t = pd.read_csv("data/pairs/trap_v1.csv", dtype={"region": str, "tile_region": str}).assign(kind="trap")
    allp = pd.concat([p, t], ignore_index=True)
    assert not TEST & (set(allp.region) | set(allp.tile_region)), "test bölgesi"
    maps = {r: load_region(R56.DATA, r) for r in sorted(allp.tile_region.unique())}
    out = []
    for mtag in sorted(set(FOLD_MODEL.values())):
        regs = [r for r, m in FOLD_MODEL.items() if m == mtag]
        sub = allp[allp.region.isin(regs)].sort_values("pair_id").reset_index(drop=True)
        model = f"D2_olcek_rot90_{mtag}@tta"
        t0 = time.time()
        for i in range(0, len(sub), CHUNK):
            ch = sub.iloc[i:i + CHUNK]
            with ThreadPoolExecutor(8) as ex:
                tiles = np.stack(list(ex.map(
                    lambda r: crop_square_m(maps[r.tile_region], r.tile_lat, r.tile_lon, r.tile_size_m, 513)[..., :3],
                    ch.itertuples())))
            pr, ph = R56.m1_rot_probs(model, ch, tiles)
            out.append(pd.DataFrame({"pair_id": ch.pair_id.to_numpy(), "region": ch.region.to_numpy(),
                                     "kind": ch.kind.to_numpy(), "model": model, "p0": pr[:, 0], "p90": pr[:, 1],
                                     "p180": pr[:, 2], "p270": pr[:, 3], "phi_hat": ph}))
        print(f"{mtag} ({'+'.join(regs)}): {len(sub)} çift, {time.time() - t0:.0f} s", flush=True)
    df = pd.concat(out, ignore_index=True)
    assert df.pair_id.is_unique and len(df) == len(allp)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"yazıldı: {OUT} ({len(df)} çift)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
