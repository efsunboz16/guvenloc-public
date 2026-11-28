"""Faz 8 G5 – H4 v2 kod yolu denetimi ve etken ayrıştırması (TESTTEN SONRA; karar değil, ikinci koşu değil).

  python scripts/84_faz8_h4_audit.py      # → results/faz8/final/h4_audit.json/.md (kilitlere dokunmaz)

Amaç (F6-4 ile aynı ruh): v2 H4 düşüşü (özellikle 02) bir kod hatasından mı, yoksa ön-kayıtlı değişikliklerden mi?
Dört bileşim, test bölgelerinde, 72.run ile:
  A  Faz 6 ölçümleri (results/faz5/m4/meas_*) + Faz 6 ayarı/κ/q/kabul        → Faz 6 resmî sonucunu birebir vermeli
  B  v2 ölçümleri (yeni M1 dönmesi; results/faz8/meas_test_v2) + Faz 6 ayarı/κ/q/kabul
  C  Faz 6 ölçümleri + v2 ayarı/κ/q/kabul
  D  v2 ölçümleri + v2 ayarı/κ/q/kabul                                        → v2 resmî sonucunu birebir vermeli
Sonuçlar resmî tabloları DEĞİŞTİRMEZ; raporda "test sonrası açıklayıcı analiz" olarak verilir.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import m4_filter as F
from guvenloc.m3_conformal import Calibration, volume_usable


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S72 = _load("m4f72", "scripts/72_m4_filter.py")
OUT = Path("results/faz8/final")


def setting(v: str) -> tuple[F.FilterCfg, float, dict]:
    if v == "v1":
        cfg = F.FilterCfg(**json.loads(Path("results/faz5/m4/tune.json").read_text(encoding="utf-8"))["selected"])
        kappa = json.loads(Path("results/faz6/final/h4_test.json").read_text(encoding="utf-8"))["kappa"]
        params = json.loads(Path("results/faz4/m3/m3_params_h3_v1.json").read_text(encoding="utf-8"))
    else:
        fp = json.loads(Path("results/faz8/params_v2/filter_h4_v2.json").read_text(encoding="utf-8"))
        cfg, kappa = F.FilterCfg(**fp["selected"]), float(fp["kappa"])
        params = json.loads(Path("results/faz8/params_v2/m3_params_h3_v2.json").read_text(encoding="utf-8"))
    return cfg, float(kappa), params


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    meas = {"v1": Path("results/faz5/m4"), "v2": Path("results/faz8/meas_test_v2")}
    res = {}
    for key, (m, s) in {"A": ("v1", "v1"), "B": ("v2", "v1"), "C": ("v1", "v2"), "D": ("v2", "v2")}.items():
        cfg, kappa, params = setting(s)
        S72.OUT = meas[m]
        cal = Calibration.from_params(params)
        dfs = {}
        for r in ("02", "03", "06"):
            R = S72.load_region(r, params, final=True)
            d = R["d"]
            d["accept"] = volume_usable(d.x, d.y, d.theta, d.mass) & cal.accept(d.S, d.sigma_hat)
            dfs[r] = S72.run(R, cfg)
        df = pd.concat(dfs.values(), ignore_index=True)
        res[key] = {"meas": m, "setting": s, "pooled": S72.summarize(df, kappa)} | {
            r: S72.summarize(g, kappa) for r, g in dfs.items()}
        v = res[key]["pooled"]
        print(f"{key} (ölçüm {m}, ayar {s}): med7 {v['med7']:.1f} m, azalma {v['reduction']:.3f}, "
              f"p {v['wilcoxon_p']:.1e}, kapsama {v['coverage7']:.3f}; 02 med7 {res[key]['02']['med7']:.1f}", flush=True)
    off = {k: json.loads(Path(f"results/{p}/final/h4_test.json").read_text(encoding="utf-8"))["results"]["7"]["pooled"]
           for k, p in (("A", "faz6"), ("D", "faz8"))}
    check = {k: abs(res[k]["pooled"]["med7"] - off[k]["med7"]) < 1e-9 and
             abs(res[k]["pooled"]["coverage7"] - off[k]["coverage7"]) < 1e-12 for k in off}
    L = ["# Faz 8 — H4 v2 denetimi ve etken ayrıştırması (test SONRASI, açıklayıcı; resmî sonuç değişmez)", "",
         f"A ve D resmî sonuçlarla birebir mi: A {'✓' if check['A'] else '✗'}, D {'✓' if check['D'] else '✗'}.", "",
         "| bileşim | ölçüm (dönme) | ayar/κ/q/kabul | med6 | med7 | azalma | Wilcoxon p | kapsama | 02 med7 | 02 kapsama | 06 med7 | 06 kapsama |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in res.items():
        v = x["pooled"]
        L.append(f"| {k} | {x['meas']} | {x['setting']} | {v['med6']:.1f} | {v['med7']:.1f} | {v['reduction']:.3f} | "
                 f"{v['wilcoxon_p']:.1e} | {v['coverage7']:.3f} | {x['02']['med7']:.1f} | {x['02']['coverage7']:.3f} | "
                 f"{x['06']['med7']:.1f} | {x['06']['coverage7']:.3f} |")
    (OUT / "h4_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "h4_audit.json").write_text(json.dumps({"results": res, "check": check}, indent=2, default=float),
                                       encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
