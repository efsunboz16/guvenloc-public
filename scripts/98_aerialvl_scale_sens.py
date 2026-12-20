"""AerialVL ölçek (GSD) duyarlılığı — POST HOC. Ön-kayıtlı tek koşu değildir ve onun dosyalarına yazmaz.

  python scripts/98_aerialvl_scale_sens.py --run          # ×0,9 ve ×1,1 (GPU, ölçek başına ≈ 35 dk; yarıda kalırsa sürer)
  python scripts/98_aerialvl_scale_sens.py --report       # özet (GPU yok) → results/post/aerialvl_scale_sens/{summary.md, summary.json}

Neden: uçuş ölçeği, konum etiketini de veren GPS'ten kestirildi. Burada sisteme verilen ölçek bilerek bozulur; etiketler, karo
merkezleri (öncül, negatif, tuzak), kareler ve bütün model/eşik/filtre parametreleri aynı kalır. Değişenler: karo kenarı
(ayak izi köşegeni + 400 m), kare/karo ölçek oranı ve odometrinin m/piksel değeri. Karo değiştiği için M1-C ve RoMa yeniden çalışır;
ardışık kare eşleşmeleri ölçekten bağımsızdır ve kilitli koşunun önbelleğinden okunur. ×1,0 = kilitli koşunun raporu.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("avlrun", ROOT / "scripts/99_aerialvl_run.py")
R = importlib.util.module_from_spec(spec)
sys.modules["avlrun"] = R
spec.loader.exec_module(R)
from guvenloc.pairs import tile_in_map_fraction

OUT = Path("results/post/aerialvl_scale_sens")
CACHE = Path("cache/aerialvl_scale_sens")
FACTORS = (0.9, 1.1)
OFFICIAL = Path("docs/sonuclar/post/aerialvl_test.json")


def rescale(t: pd.DataFrame, f: float, regions: dict) -> pd.DataFrame:
    """Varsayılan ölçek × f: karo merkezi ve gerçek konum aynı yerde, karo boyu ve piksel koordinatları yeni ölçekte."""
    t = t.copy()
    old = t.tile_size_m / t.tile_px
    t["drone_m_per_px"] *= f
    t["tile_size_m"] = [R.A.tile_size_m(m, 200.0) for m in t.drone_m_per_px]
    new = t.tile_size_m / t.tile_px
    for c in ("gt_x", "gt_y"):
        t[c] = t.tile_px / 2 + (t[c] - t.tile_px / 2) * old / new
    t["scale_s"] = t.drone_m_per_px / new
    t["tile_in_map"] = [tile_in_map_fraction(regions[r.tile_region].georef, r.tile_lat, r.tile_lon, r.tile_size_m) for r in t.itertuples()]
    return t


def data(f: float):
    D = R.data_aerialvl()
    if f == 1.0:                                                   # denetim: dönüşüm ×1'de hiçbir şeyi değiştirmemeli
        return D
    D.pairs, D.traps = rescale(D.pairs, f, D.regions), rescale(D.traps, f, D.regions)
    D.name = f"AerialVL, ölçek × {f}"
    registered = D.cache
    D.cache = D.trap_cache = CACHE / f"x{f}"
    D.out = OUT / f"x{f}"
    D.cache.mkdir(parents=True, exist_ok=True)
    D.out.mkdir(parents=True, exist_ok=True)
    if not (D.cache / "seq").exists():
        (D.cache / "seq").symlink_to((registered / "seq").resolve())  # yalnız okunur: bütün dosyalar var, match_all atlar
    missing = [j for j in R.seq_jobs(D.pairs) if not R.seq_file(D.cache, *j[:3]).exists()]
    assert not missing, f"kilitli koşunun ardışık eşleşmeleri eksik: {missing[:3]}"
    return D


def check_identity() -> None:
    D = R.data_aerialvl()
    for t in (D.pairs, D.traps):
        a = rescale(t, 1.0, D.regions)
        cols = ["gt_x", "gt_y", "scale_s", "tile_size_m", "tile_in_map", "drone_m_per_px"]
        assert (a[cols] - t[cols]).abs().max().fillna(0).max() < 1e-9
    assert R.A.tile_size_m(0.12, 200.0) == 0.12 * 2560 + 400


def run() -> None:
    check_identity()
    model = R._json(R.PARAMS)["m1_model"]
    for f in FACTORS:
        t0, D = time.time(), data(f)
        if (D.out / "report.json").exists():
            print(f"×{f}: var, atlandı", flush=True)
            continue
        pf = D.out / "m1_probs.csv"
        if not pf.exists():
            R.m1_probs(D, model).to_csv(pf)
        probs = pd.read_csv(pf).set_index("pair_id")
        R.match_all(D, R.top_rot(probs))
        R.evaluate(D, probs)
        print(f"×{f}: bitti ({(time.time() - t0) / 60:.0f} dk)", flush=True)


def report() -> None:
    res = {0.9: R._json(OUT / "x0.9/report.json"), 1.0: R._json(OFFICIAL), 1.1: R._json(OUT / "x1.1/report.json")}
    rows = []
    for f, r in res.items():
        for k in ("2", "6", "6-tuzak", "7"):
            x = r["rows"][k]
            c = r["conformal"]["pooled"].get(k, {})
            rows.append({"scale": f, "row": k, "succ25": x["succ25"], "succ25_ci": x["succ25_ci"], "succ50": x["succ50"], "med_err": x["med_err"],
                         "far_neg": x["far_neg"], "far_neg_cp": c.get("far_neg_cp"), "coverage": x.get("coverage")})
    e1 = {f: {k: r["filter"]["7"]["pooled"][k] for k in ("med6", "med7", "reduction", "reduction_ci", "wilcoxon_p", "coverage7")} for f, r in res.items()}
    (OUT / "summary.json").write_text(json.dumps({"rows": rows, "fusion": e1, "note": "post hoc; 1.0 = ön-kayıtlı tek koşu"}, indent=2, ensure_ascii=False), encoding="utf-8")
    n = lambda v, d=3: "–" if v is None or pd.isna(v) else f"{v:.{d}f}"
    L = ["# AerialVL ölçek duyarlılığı (post hoc)", "", "Sisteme verilen uçuş ölçeği × 0,9 / × 1,1; × 1,0 ön-kayıtlı tek koşudur.", "",
         "| ölçek | satır | başarı@25 [blok bootstrap] | başarı@50 | medyan hata (m) | FAR-neg [Clopper–Pearson] | kapsama |", "|---|---|---|---|---|---|---|"]
    for x in rows:
        cp = f" [{x['far_neg_cp'][0]:.3f}, {x['far_neg_cp'][1]:.3f}]" if x["far_neg_cp"] else ""
        L.append(f"| × {x['scale']} | R{x['row']} | {x['succ25']:.3f} [{x['succ25_ci'][0]:.3f}, {x['succ25_ci'][1]:.3f}] | {x['succ50']:.3f} | "
                 f"{x['med_err']:.1f} | {n(x['far_neg'])}{cp} | {n(x['coverage'])} |")
    L += ["", "| ölçek | R6 → R7 medyan (m) | azalma [blok bootstrap] | Wilcoxon p | kapsama R7 |", "|---|---|---|---|---|"]
    L += [f"| × {f} | {e['med6']:.1f} → {e['med7']:.1f} | {e['reduction']:.3f} [{e['reduction_ci'][0]:.3f}, {e['reduction_ci'][1]:.3f}] | {e['wilcoxon_p']:.1e} | "
          f"{e['coverage7']:.3f} |" for f, e in e1.items()]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true")
    g.add_argument("--report", action="store_true")
    g.add_argument("--check", action="store_true", help="dönüşümün ×1'de özdeşlik olduğunu denetle")
    a = ap.parse_args()
    if a.run:
        run()
    elif a.report:
        report()
    else:
        check_identity()
        for f in FACTORS:
            D = data(f)
            print(f, D.pairs.groupby("region").tile_size_m.first().round(0).tolist(), "gt karo içinde:",
                  D.pairs[D.pairs.label == "pos"][["gt_x", "gt_y"]].stack().between(0, 1024).mean())
