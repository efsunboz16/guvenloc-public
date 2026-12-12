"""Makale görselleri için veri paketi — veri kümesi, önbellek ve sonuçların olduğu makinede (sunucu) çalıştırılır.

Depo kökünden:
    python scripts/96_export_figdata.py                        # → figdata/ ve figdata.zip
    python scripts/96_export_figdata.py --examples 03_0460_pos 03_0280_pos   # örnek kareleri elle seç
    python scripts/96_export_figdata.py --skip examples         # bir bölümü atla (flights, basemaps, overview, examples)

Yeni deney yok, test yeniden koşulmaz: tablolar results/faz6/final'dan kopyalanır, uçuşlar prototipin kullandığı
Faz 6 ayarlarıyla (app/core.flight) oynatılır, örnek kareler prototipin tek kare hattıyla (M1-C → RoMa v2 → M2 → M3)
yeniden hesaplanır. Paket görüntü içerir (UAV-VisLoc); yalnız makale şekilleri için, depoya eklenmez.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
import core as C

from guvenloc import m2_volume as V
from guvenloc import pipeline as P
from guvenloc.geo import EARTH_R

TEST = ["02", "03", "06"]
ALL_REGIONS = ["01", "02", "03", "04", "05", "06", "08", "09", "10", "11"]


def log(*a):
    print("[figdata]", *a, flush=True)


def save_jpg(path: Path, rgb: np.ndarray, q: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, q])


def latlon_to_en(lat0: float, lon0: float, lat, lon):
    n = np.radians(np.asarray(lat) - lat0) * EARTH_R
    e = np.radians(np.asarray(lon) - lon0) * EARTH_R * np.cos(np.radians(lat0))
    return e, n


# ---------------------------------------------------------------- 1. tablolar
def export_tables(out: Path) -> None:
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    srcs = [ROOT / "results/faz6/final/ablation_long_test.csv", ROOT / "results/faz6/final/h4_test_7.csv",
            ROOT / "results/faz8/final/ablation_long_test.csv", ROOT / "data/pairs/pairs_v1.csv"]
    srcs += sorted((ROOT / "results/faz6/final").glob("roma_row4_decisions_*_test.csv"))
    for s in srcs:
        if s.exists():
            dst = d / (("faz8_" if "faz8" in str(s) else "") + s.name)
            shutil.copy2(s, dst)
            log("tablo", dst.name)
        else:
            log("YOK (atlandı):", s.relative_to(ROOT))


# ---------------------------------------------------------------- 2. uçuşlar (Faz 6 filtresi, prototiple aynı)
def export_flights(out: Path, n_snaps: int = 8, n_particles: int = 1500) -> None:
    d = out / "flights"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for rid in TEST:
        fl = C.flight(rid)
        df = fl["df"]
        df.to_csv(d / f"{rid}.csv", index=False)
        meta = {k: fl[k] for k in ("kappa", "gamma", "lat0", "lon0", "tile_region")}
        meta["nums"] = [int(x) for x in fl["nums"]]
        (d / f"{rid}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        snaps = {}
        for k in np.linspace(0, len(fl["nums"]) - 1, n_snaps).round().astype(int):
            sn = fl["snaps"].get(fl["nums"][k])
            if sn is None:
                continue
            x, w = sn
            idx = rng.choice(len(w), size=min(n_particles, len(w)), replace=False, p=w / w.sum())
            snaps[f"k{k}"] = x[idx].astype(np.float32)
        np.savez_compressed(d / f"{rid}_particles.npz", **snaps)
        log("uçuş", rid, len(df), "kare,", len(snaps), "parçacık anlık görüntüsü")


# ---------------------------------------------------------------- 3. test uçuşlarının altlık haritaları
def export_basemaps(out: Path, px: int = 3000, margin_m: float = 300.0) -> None:
    d = out / "basemaps"
    for rid in TEST:
        meta = json.loads((out / "flights" / f"{rid}.json").read_text(encoding="utf-8"))
        df = pd.read_csv(out / "flights" / f"{rid}.csv")
        lat, lon = C.en_to_latlon(meta["lat0"], meta["lon0"], df["ge"].to_numpy(), df["gn"].to_numpy())
        latc, lonc = float((lat.min() + lat.max()) / 2), float((lon.min() + lon.max()) / 2)
        ec, nc = latlon_to_en(meta["lat0"], meta["lon0"], latc, lonc)
        size = float(max(df["ge"].max() - df["ge"].min(), df["gn"].max() - df["gn"].min()) + 2 * margin_m)
        img = C.crop_square_m(C.region(meta["tile_region"]), latc, lonc, size, px)
        save_jpg(d / f"{rid}.jpg", img, 88)
        (d / f"{rid}.json").write_text(json.dumps({"lat_c": latc, "lon_c": lonc, "e_c": float(ec), "n_c": float(nc),
                                                   "size_m": size, "px": px, "lat0": meta["lat0"],
                                                   "lon0": meta["lon0"]}, indent=1), encoding="utf-8")
        log("altlık", rid, f"{size:.0f} m")


# ---------------------------------------------------------------- 4. veri kümesi genel görünümü
def export_overview(out: Path, px: int = 1400, margin_m: float = 200.0) -> None:
    d = out / "overview"
    for rid in ALL_REGIONS:
        reg = C.region(rid)
        fr = reg.frames
        lat, lon = fr["lat"].to_numpy(float), fr["lon"].to_numpy(float)
        ok = np.isfinite(lat) & np.isfinite(lon)
        latc, lonc = float(np.median(lat[ok])), float(np.median(lon[ok]))
        e, n = latlon_to_en(latc, lonc, lat, lon)
        half = float(max(np.abs(e[ok]).max(), np.abs(n[ok]).max()) + margin_m)
        img = C.crop_square_m(reg, latc, lonc, 2 * half, px)
        save_jpg(d / f"{rid}.jpg", img, 85)
        pd.DataFrame({"num": fr["num"], "e": e, "n": n, "height": fr.get("height")}).to_csv(d / f"{rid}.csv",
                                                                                          index=False)
        (d / f"{rid}.json").write_text(json.dumps({"lat_c": latc, "lon_c": lonc, "size_m": 2 * half, "px": px}),
                                       encoding="utf-8")
        log("genel görünüm", rid, f"{2 * half:.0f} m", len(fr), "kare")


# ---------------------------------------------------------------- 5. örnek kareler (eşleşmeler, hacim, karar)
def pick_examples(out: Path) -> list[str]:
    L = pd.read_csv(out / "tables/ablation_long_test.csv", dtype={"region": str, "row": str})
    r6 = L[(L.row == "6") & L.is_pos.astype(bool)].copy()
    picks = []
    for rid in TEST:
        g = r6[r6.region == rid]
        good = g[g.accept.astype(bool) & (g.err_m <= 15)].sort_values("score", ascending=False)
        rej = g[~g.accept.astype(bool) & (g.err_m > 200)].sort_values("score")
        picks += good.pair_id.head(1).tolist() + rej.pair_id.iloc[len(rej) // 2:len(rej) // 2 + 1].tolist()
    wrong = r6[r6.accept.astype(bool) & (r6.err_m > 100)].sort_values("score", ascending=False)
    picks += wrong.pair_id.head(1).tolist()           # güvenle yanlış kabul (FAR örneği)
    return list(dict.fromkeys(picks))


def export_examples(out: Path, pair_ids: list[str], n_keep: int = 4000) -> None:
    d = out / "examples"
    d.mkdir(parents=True, exist_ok=True)
    eng = C.Engine()
    rng = np.random.default_rng(0)
    for pid in pair_ids:
        try:
            r = C.pairs().loc[pid]
        except KeyError:
            log("örnek bulunamadı (yalnız pozitif çiftler):", pid)
            continue
        reg = C.region(r.tile_region)
        rgb = cv2.cvtColor(cv2.imread(str(C.DATA / r.drone_path)), cv2.COLOR_BGR2RGB)
        bgr4 = cv2.imread(str(C.DATA / r.drone_path), cv2.IMREAD_REDUCED_COLOR_4)
        tile_px = int(r.tile_px)
        tile = np.ascontiguousarray(C.crop_square_m(reg, r.tile_lat, r.tile_lon, r.tile_size_m, tile_px)[..., :3])
        mpp = float(r.tile_size_m) / tile_px
        probs = np.asarray(eng.m1(bgr4, C.crop_square_m(reg, r.tile_lat, r.tile_lon, r.tile_size_m, 513)), float)
        rot = P.ROTS[int(np.argmax(probs))]
        ms = eng.loc.matcher.match(rgb, tile, rot, eng.loc.n_matches)
        f = P.feature_row(ms, float(r.scale_s), tile_px, mpp, eng.loc.vcfg, float(eng.loc.p.get("ransac_px", 5.0)))
        dec = eng.loc.decide(f, rot, mpp, {"tile_lat": r.tile_lat, "tile_lon": r.tile_lon,
                                            "tile_size_m": float(r.tile_size_m), "tile_px": tile_px})
        Vd = V.build_volume(ms.u, ms.v, ms.c, ms.Sigma_B, ms.Sigma_A, float(r.scale_s), ms.meta["drone_wh"],
                            tile_px, mpp, eng.loc.vcfg)
        vol = Vd["vol"]
        pxy = (vol.sum(0) / max(float(vol.sum()), 1e-12)).float().cpu().numpy()
        # GT ayak izi (app/core.single ile aynı)
        k = float(r.drone_m_per_px) / mpp
        hh, ww = rgb.shape[:2]
        c = np.array([[-ww / 2, -hh / 2], [ww / 2, -hh / 2], [ww / 2, hh / 2], [-ww / 2, hh / 2]]) * k
        t = np.radians(float(r.gt_heading))
        foot = c @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + [float(r.gt_x), float(r.gt_y)]
        sel = rng.choice(len(ms.c), size=min(n_keep, len(ms.c)), replace=False)
        thumb_w = 1600
        sc = thumb_w / rgb.shape[1]
        save_jpg(d / f"{pid}_drone.jpg", cv2.resize(rgb, (thumb_w, round(rgb.shape[0] * sc)),
                                                    interpolation=cv2.INTER_AREA))
        save_jpg(d / f"{pid}_tile.jpg", tile)
        np.savez_compressed(d / f"{pid}.npz", u=ms.u[sel] * sc, v=ms.v[sel], c=ms.c[sel], pxy=pxy.astype(np.float16),
                            footprint=foot.astype(np.float32))
        info = {"pair_id": pid, "region": str(r.region), "terrain": str(r.terrain), "tile_px": tile_px,
                "tile_size_m": float(r.tile_size_m), "mpp": mpp, "cell_px": float(Vd["cell_px"]),
                "gt_xy": [float(r.gt_x), float(r.gt_y)], "gt_heading": float(r.gt_heading),
                "drone_scale": sc, "rot": int(rot), "m1_probs": probs.tolist(),
                "decision": {k2: (list(v2) if isinstance(v2, tuple) else v2) for k2, v2 in dec.to_dict().items()},
                "tau": float(eng.params["tau"]),
                "err_m": float(np.hypot(dec.xy[0] - r.gt_x, dec.xy[1] - r.gt_y) * mpp)}
        (d / f"{pid}.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
        log("örnek", pid, "kabul" if dec.accept else "ret", f"hata {info['err_m']:.1f} m")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figdata")
    ap.add_argument("--examples", nargs="*", default=None, help="pair_id listesi (ör. 03_0460_pos)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["tables", "flights", "basemaps", "overview",
                                                              "examples"])
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    steps = [("tables", lambda: export_tables(out)), ("flights", lambda: export_flights(out)),
             ("basemaps", lambda: export_basemaps(out)), ("overview", lambda: export_overview(out)),
             ("examples", lambda: export_examples(out, a.examples if a.examples else pick_examples(out)))]
    failed = []
    for name, fn in steps:
        if name in a.skip:
            continue
        log("==", name)
        try:
            fn()
        except Exception:  # noqa: BLE001 — bir bölüm bozulsa da paket çıksın
            failed.append(name)
            traceback.print_exc()
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out.parent))
    log(f"paket: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)", "| hatalı bölümler:", failed or "yok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())