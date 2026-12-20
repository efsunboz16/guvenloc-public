"""Yayın revizyonu (kontrol listesi: "tek tohum, tek koşu") — parçacık filtresinin tohum duyarlılığı. TEST KOŞUSU DEĞİL.

  python scripts/98_filter_seeds.py                 # tohum 0–4, calib (05, 11) ve test (02, 03, 06)
  python scripts/98_filter_seeds.py --seeds 0 1 2 3 4 5 6 7 8 9

Faz 6 ayarı (results/faz5/m4/tune.json), κ (h4_dry.json) ve ölçümler (meas_*.npz, seq_motion_test.csv) değişmez;
yalnız FilterCfg.seed değişir. final_guard'a dokunmaz, Faz 6 dosyalarının üzerine yazmaz.
Tohum 0, Faz 6'nın resmî sonucunu (med7 28.1 m, kapsama 0.906) yeniden üretmeli — üretmezse durun ve bildirin.
→ results/post/filter_seeds/{seeds.md, seeds.json, per_seed.csv}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import m4_filter as F


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P72 = _load("m4f72", "scripts/72_m4_filter.py")
OUT = Path("results/post/filter_seeds")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    h4 = yaml.safe_load(Path("configs/h4.yaml").read_text(encoding="utf-8"))
    params = json.loads(Path("results/faz4/m3/m3_params_h3_v1.json").read_text(encoding="utf-8"))
    m4 = Path("results/faz5/m4")
    cfg0 = F.FilterCfg(**json.loads((m4 / "tune.json").read_text(encoding="utf-8"))["selected"])
    kappa = json.loads((m4 / "h4_dry.json").read_text(encoding="utf-8"))["7"]["pooled_in_sample"]["kappa"]
    sets = {"calib": h4["calibration_regions"], "test": sorted(P72.TEST)}
    regs = {r: P72.load_region(r, params, final=True) for rs in sets.values() for r in rs}   # yalnız okuma
    rows, res = [], {}
    for name, rs in sets.items():
        res[name] = {}
        for s in a.seeds:
            cfg = replace(cfg0, seed=int(s))
            df = pd.concat([P72.run(regs[r], cfg, "7") for r in rs], ignore_index=True)
            x = P72.summarize(df, kappa)
            res[name][int(s)] = x
            rows.append({"set": name, "seed": int(s), "med6": x["med6"], "med7": x["med7"],
                         "reduction": x["reduction"], "wilcoxon_p": x["wilcoxon_p"], "coverage7": x["coverage7"],
                         "succ25_7": x["succ25"][1], "succ50_7": x["succ50"][1],
                         **{f"med7_{r}": v["med7"] for r, v in x["per_region"].items()}})
            print(f"{name} tohum {s}: med7 {x['med7']:.1f} m, azalma {x['reduction']:.3f}, p {x['wilcoxon_p']:.1e}, "
                  f"kapsama {x['coverage7']:.3f}, başarı@25 {x['succ25'][1]:.3f}")
    T = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "per_seed.csv", index=False)
    agg = T.groupby("set").agg(["mean", "std", "min", "max"])
    L = ["# Parçacık filtresi tohum duyarlılığı (post hoc; Faz 6 ayarı, yalnız tohum değişir)", "",
         f"κ = {kappa:.2f}, tohumlar {a.seeds}", ""]
    for name in sets:
        g = T[T.set == name]
        L.append(f"- **{name}**: med7 {g.med7.mean():.1f} ± {g.med7.std(ddof=1):.1f} m "
                 f"[{g.med7.min():.1f}, {g.med7.max():.1f}]; kapsama {g.coverage7.mean():.3f} ± {g.coverage7.std(ddof=1):.3f}; "
                 f"başarı@25 {g.succ25_7.mean():.3f} ± {g.succ25_7.std(ddof=1):.3f}; azalma {g.reduction.mean():.3f}; "
                 f"p < 0,05 olan tohum: {(g.wilcoxon_p < 0.05).sum()}/{len(g)}")
    t0 = T[(T.set == "test") & (T.seed == 0)]
    if len(t0):
        ok = abs(float(t0.med7.iloc[0]) - 28.1) < 0.15 and abs(float(t0.coverage7.iloc[0]) - 0.906) < 0.002
        L.append("")
        L.append(f"Tohum 0 Faz 6 resmî sonucunu {'yeniden üretti ✓' if ok else 'YENİDEN ÜRETMEDİ ✗ — durun ve bildirin'}.")
    (OUT / "seeds.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "seeds.json").write_text(json.dumps({"kappa": kappa, "results": res,
                                               "aggregate": json.loads(agg.to_json())},
                                              indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(L))
    print(f"\nyazıldı: {OUT}/ — bu klasörü gönderin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
