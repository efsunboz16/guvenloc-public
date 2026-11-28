"""Faz 8 G5 (F8-6) – test bölgeleri (02, 03, 06) için v2 girdi hazırlığı. DEĞERLENDİRME YOK: hiçbir hata/başarı yazdırılmaz.

  python scripts/83_faz8_prep.py      # eksik adımları sırayla üretir (var olan çıktı atlanır); v2 dondurmasından SONRA koşmaz

Adımlar (80_final_prep ve geliştirmedeki karşılıklarıyla aynı kod):
  traps     86 kuralı (öncelikten ≥ 2,8 km, hard0'dan ≥ 1 karo, RNG akışı 86)  → data/pairs/trap_v1_test.csv
  cache     30_build_cache, 4 yön                                              → cache/trap_v1 (test tuzakları)
  feats     40_baselines feats (RANSAC, 5 px)                                 → results/faz1/baselines/feats_trap_v1_test_px5.csv
  vol       80.step_vol ile aynı hacim metrikleri                             → results/faz3/m2/vol_feats_trap_v1_test.csv
  m1        son M1-C (h1_v4: _dev7, 3 tohum, TTA) olasılıkları, test çiftleri + test tuzakları
                                                                              → results/faz8/prep/m1_probs_test_v2.csv
  meas      filtre ölçümleri (71.measure; dönme = son M1-C en olası, S = h2_v3, kabul = h3_v2 ana satır)
                                                                              → results/faz8/meas_test_v2/meas_{02,03,06}
Etiketler (gt) yalnız dosya şemasını korumak için sütun olarak hesaplanır, özetlenmez.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import final_guard
from guvenloc import m2_volume as V
from guvenloc.cache import pair_file
from guvenloc.io_visloc import crop_square_m, find_root, load_region

PREP = Path("results/faz8/prep")
MEAS = Path("results/faz8/meas_test_v2")
TRAPS = Path("data/pairs/trap_v1_test.csv")
PARAMS = Path("results/faz8/params_v2/m3_params_h3_v2.json")
ROTS = (0, 90, 180, 270)
TEST = ["02", "03", "06"]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(cmd: list[str]) -> None:
    subprocess.run([sys.executable, *cmd], check=True)


def step_traps(pairs: pd.DataFrame) -> None:
    if TRAPS.exists():
        return
    T86 = _load("trap86", "scripts/86_trap_pairs.py")
    cfg = yaml.safe_load(Path("configs/pairs.yaml").read_text(encoding="utf-8"))
    t = T86.make_traps(pairs[pairs.split == "test"], find_root(Path("data/UAV_VisLoc_dataset")), cfg)
    assert set(t.region) <= set(TEST) and set(t.tile_region) <= set(TEST)
    t.to_csv(TRAPS, index=False)
    print(f"traps: {len(t)} tuzak çifti (" + ", ".join(f"{r} {n}" for r, n in t.region.value_counts().sort_index().items())
          + ")", flush=True)


def step_cache() -> None:
    if Path("results/faz1/baselines/feats_trap_v1_test_px5.csv").exists():
        return
    run(["scripts/30_build_cache.py", "data/UAV_VisLoc_dataset", "--pairs", str(TRAPS), "--cache", "cache/trap_v1",
         "--split", "test"])


def step_feats() -> None:
    out = Path("results/faz1/baselines/feats_trap_v1_test_px5.csv")
    if out.exists():
        return
    run(["scripts/40_baselines.py", "feats", "--cache", "cache/trap_v1", "--pairs", str(TRAPS), "--split", "test",
         "--ransac-px", "5", "--workers", "12"])


def step_vol() -> None:
    out = Path("results/faz3/m2/vol_feats_trap_v1_test.csv")
    if out.exists():
        return
    base = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    mcfg = yaml.safe_load(Path("configs/m2.yaml").read_text(encoding="utf-8"))
    pp = pd.read_csv(TRAPS, dtype={"region": str, "tile_region": str}).set_index("pair_id")
    jobs = [(pid, r) for pid in pp.index for r in ROTS]

    def load(job):
        pid, rot = job
        z = np.load(pair_file("cache/trap_v1", pid, rot))
        return pid, rot, {k: z[k] for k in ("u", "v", "c", "Sigma_A", "Sigma_B")}, json.loads(str(z["meta"]))

    rows = []
    with ThreadPoolExecutor(6) as ex:
        for pid, rot, z, meta in ex.map(load, jobs):
            m = pp.loc[pid]
            cfg = V.VolumeCfg(**mcfg, sigma_scale=float(base["romav2"]["sigma_scale"]) / float(meta["sigma_scale"]))
            mpp = float(m.tile_size_m) / float(m.tile_px)
            r = V.metrics(V.build_volume(z["u"], z["v"], z["c"], z["Sigma_B"], z["Sigma_A"], float(m.scale_s),
                                         meta["drone_wh"], int(m.tile_px), mpp, cfg))
            rows.append({"pair_id": pid, "rot": rot, **r, "err_m": np.nan, "heading_err": np.nan})
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"vol: {len(rows)} satır", flush=True)


def step_m1(pairs: pd.DataFrame, model: str) -> None:
    out = PREP / "m1_probs_test_v2.csv"
    if out.exists():
        return
    R56 = _load("m1c56", "scripts/56_m1c_roma.py")
    p = pairs[pairs.split == "test"].assign(kind="pairs")
    t = pd.read_csv(TRAPS, dtype={"region": str, "tile_region": str}).assign(kind="trap")
    allp = pd.concat([p, t], ignore_index=True).sort_values("pair_id").reset_index(drop=True)
    maps = {r: load_region(R56.DATA, r) for r in sorted(allp.tile_region.unique())}
    res = []
    for i in range(0, len(allp), 512):
        ch = allp.iloc[i:i + 512]
        with ThreadPoolExecutor(8) as ex:
            tiles = np.stack(list(ex.map(
                lambda r: crop_square_m(maps[r.tile_region], r.tile_lat, r.tile_lon, r.tile_size_m, 513)[..., :3],
                ch.itertuples())))
        pr, ph = R56.m1_rot_probs(model, ch, tiles)
        res.append(pd.DataFrame({"pair_id": ch.pair_id.to_numpy(), "region": ch.region.to_numpy(),
                                 "kind": ch.kind.to_numpy(), "p0": pr[:, 0], "p90": pr[:, 1], "p180": pr[:, 2],
                                 "p270": pr[:, 3], "phi_hat": ph}))
    df = pd.concat(res, ignore_index=True)
    assert df.pair_id.is_unique and len(df) == len(allp)
    df.to_csv(out, index=False)
    print(f"m1: {len(df)} çift ({(df.kind == 'trap').sum()} tuzak)", flush=True)


def step_meas(pairs: pd.DataFrame, h2: dict) -> None:
    if all((MEAS / f"meas_{r}.npz").exists() for r in TEST):
        return
    S61 = _load("m2s61", "scripts/61_m2_score.py")
    S64 = _load("m3s64", "scripts/64_m3_conformal.py")
    S71 = _load("m4s71", "scripts/71_m4_measure.py")
    S71.OUT = MEAS
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    pi = pairs.set_index("pair_id")
    tr, ts = S61.load_split("train", pi), S61.load_split("test", pi)
    ts["S"] = S61.score_frame(S64.fit_S(tr, h2), ts, h2["score_model"]["features"])
    pr = pd.read_csv(PREP / "m1_probs_test_v2.csv", dtype={"region": str})
    pr = pr[pr.kind == "pairs"]
    rot = pd.Series(np.array(ROTS)[pr[["p0", "p90", "p180", "p270"]].to_numpy().argmax(1)], index=pr.pair_id.to_numpy())
    d = S64.frame_rows(ts, rot)
    d = d[d.is_pos].reset_index(drop=True)
    S71.measure(d, pi, params, verbose=False)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if final_guard.frozen("v2"):
        sys.exit("v2 dondurulmuş: hazırlık dondurmadan ÖNCE yapılır (F8-6); yeniden hazırlık kod hatası kararı ister")
    PREP.mkdir(parents=True, exist_ok=True)
    h1 = yaml.safe_load(Path("configs/h1_v4.yaml").read_text(encoding="utf-8"))
    h2 = yaml.safe_load(Path("configs/h2_v4.yaml").read_text(encoding="utf-8"))
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    t0 = time.time()
    for name, fn in (("traps", lambda: step_traps(pairs)), ("cache", step_cache), ("feats", step_feats),
                     ("vol", step_vol), ("m1", lambda: step_m1(pairs, h1["m1_model"])),
                     ("meas", lambda: step_meas(pairs, h2))):
        print(f"[{time.time() - t0:.0f} s] adım {name}", flush=True)
        fn()
    print(f"HAZIRLIK_V2_BITTI ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
