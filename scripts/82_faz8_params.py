"""Faz 8 ön-kayıt (G4) – son sistemin parametreleri, YALNIZ geliştirme bölgelerinden (01, 04, 05, 08, 09, 10, 11).

  python scripts/82_faz8_params.py     # → results/faz8/params_v2/*.json + docs/sonuclar/faz8/params_v2.md

Tanımlar configs/h1_v4.yaml, h2_v4.yaml, h3_v2.yaml, h4_v2.yaml (F8-6). LORO'daki F8-4 mantığının dışarıda kat olmadan hâli:
  S      h2_v3 lojistik, bütün eğitim bölgeleri (Faz 6 ile aynı); çapraz S: eğitim bölgesi t → eğitim \\ {t}
  dönme  çapraz uydurmalı M1-C 4a (88; her bölge onu görmemiş kat modeliyle)
  M3     τ: calib (05, 11) negatifleri, S bütün eğitim; q̂: 7 bölgenin kabul edilmiş pozitifleri, çapraz S
         ikincil satırlar 6-std, 6-M, 6-inl aynı kaynaklarla; 6-tuzak: q̂ 7 bölge, her bölge kendi tuzak τ'su (n < 50 → τ)
  H2     5a eşiği: calib'de başarı@25'i 4a'nınkine (τ₄ₐ = 709 inlier) eşit/büyük yapan en büyük S (61.match_tau)
  M4     filtre ayarı: eğitim bölgeleri (72 GRID, 72 ölçütü), kabul h3_v2; κ: 7 bölge, %90; γ = 50 m (F5-7)
Test bölgeleri okunmaz (assert).
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import m3_conformal as C
from guvenloc.metrics import log_run


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


L87 = _load("trap87", "scripts/87_trap_loro.py")
L85 = L87.L85                       # tek kopya (alt süreçler fork ile _tune_one'ı bu modülden bulur)
S61, S64, S72 = L85.S61, L85.S64, L85.S72
TRAIN, CALIB, DEV, TEST = L85.TRAIN, L85.CALIB, L85.DEV, L85.TEST
OUT = Path("results/faz8/params_v2")
DOC = Path("docs/sonuclar/faz8/params_v2.md")


def cfg(name: str) -> dict:
    return yaml.safe_load(Path(f"configs/{name}.yaml").read_text(encoding="utf-8"))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    h1, h2, h3, h4 = cfg("h1_v4"), cfg("h2_v4"), cfg("h3_v2"), cfg("h4_v2")
    h2_v3, h3_v1 = cfg("h2"), cfg("h3")
    assert h2["score_model"] == h2_v3["score_model"], "S modeli h2_v3 ile aynı olmalı (F8-4)"
    a, b, floor = float(h3["alpha"]), float(h3["beta"]), float(h3["system"]["sigma_floor_m"])
    params_v1 = json.loads(Path("results/faz4/m3/m3_params_h3_v1.json").read_text(encoding="utf-8"))
    d, rot = L85.dev_rows(h3_v1, "m1cv")
    assert not TEST & set(d.region)
    feats = h2["score_model"]["features"]
    sm = S64.fit_S(d[d.region.isin(TRAIN)], h2)
    S_by = {"features": feats} | {r: (S64.fit_S(d[d.region.isin([t for t in TRAIN if t != r])], h2)
                                      if r in TRAIN else sm) for r in DEV}
    fr = {r: L87.scored_frames(d, rot, [r], S_by) for r in DEV}
    cal_f = pd.concat([fr[r] for r in CALIB], ignore_index=True)
    rows = {}
    for row in ("6", "6-std", "6-M", "6-inl"):
        s_c, _, _, _, _ = S64.variants(cal_f, floor)[row]
        p_c = cal_f.is_pos.to_numpy()
        tau = C.reject_threshold(s_c[~p_c], a)
        es, gs = [], []
        for r in DEV:
            s, e, g, _, _ = S64.variants(fr[r], floor)[row]
            p = fr[r].is_pos.to_numpy()
            ok = C.accepted_scores(s[p], tau)
            es.append(e[p][ok])
            gs.append(g[p][ok])
        e, g = np.concatenate(es), np.concatenate(gs)
        mb = S64.variants(cal_f, floor)[row][4]
        edges = C.sigma_edges(g, mb, 50) if mb else np.array([])
        grp = np.searchsorted(edges, g, side="right")
        q = np.array([C.radius_quantile(e[grp == k] / g[grp == k], b) for k in range(len(edges) + 1)])
        rows[row] = C.Calibration(tau=tau, q=q, edges=edges, n_neg=int((~p_c).sum()),
                                  n_pos_acc=np.bincount(grp, minlength=len(edges) + 1)).to_params()
    # 6-tuzak: q̂ 7 bölgeden, her bölge kendi tuzak τ'su (n < 50 → ana τ)
    t, trot = L87.trap_rows("m1cv")
    trap_tau, es, gs = {}, [], []
    for r in DEV:
        tr_r = t[t.region == r]
        if tr_r.pair_id.nunique() < L87.N_TRAP_MIN:
            trap_tau[r] = (rows["6"]["tau"], int(tr_r.pair_id.nunique()), "ana τ (tuzak < 50)")
        else:
            st = L87.arrays(L87.scored_frames(t, trot, [r], S_by), floor)[0]
            trap_tau[r] = (C.reject_threshold(st, a), len(st), "tuzak")
        s, e, g, p = L87.arrays(fr[r], floor)
        ok = C.accepted_scores(s[p], trap_tau[r][0])
        es.append(e[p][ok])
        gs.append(g[p][ok])
    rows["6-tuzak"] = {"tau": "bölge başına (test: bölgenin kendi tuzak çiftleri)",
                       "q": C.q_to_json([C.radius_quantile(np.concatenate(es) / np.concatenate(gs), b)]),
                       "edges": [], "dev_trap_tau": {r: [float(x[0]), x[1], x[2]] for r, x in trap_tau.items()}}
    # H2: 5a eşiği (calib, 61 ile aynı eşleme), 2v Faz 6 ile aynı (M1'den bağımsız)
    isp = cal_f.is_pos.to_numpy()
    ok_r = cal_f.ok_ransac.to_numpy()
    tgt = float(((cal_f.n_inliers.to_numpy() >= S61.TAU_4A) & ok_r)[isp].mean())
    tau5a = S61.match_tau(cal_f.S.to_numpy(float), ok_r, isp, tgt)
    h2v3 = json.loads(Path("results/faz3/m2/h2_calib.json").read_text(encoding="utf-8"))
    h2taus = {"4a": S61.TAU_4A, "5a": tau5a, "2v": h2v3["rows"]["2v"]["tau"], "4a_success@25_calib": tgt}
    # M4: filtre ayarı (eğitim) ve κ (7 bölge), kabul = ana satır (geçerli hacim ∧ S > τ ∧ sonlu q̂)
    S72.OUT = L85.MEAS_M1CV
    cal6 = C.Calibration.from_params(rows["6"])
    S_series = {r: pd.Series(S61.score_frame(S_by[r], d[d.region == r], feats),
                             index=pd.MultiIndex.from_frame(d.loc[d.region == r, ["pair_id", "rot"]])) for r in DEV}
    regs = {r: L85.region_meas(r, S_series[r], cal6, params_v1) for r in DEV}
    fcfg = L85.tune({r: regs[r] for r in TRAIN})
    df_k = pd.concat([S72.run(regs[r], fcfg) for r in DEV], ignore_index=True)
    kappa = S72.kappa_for(df_k)
    gamma = float(h4["gamma_m"])
    # Localizer parametreleri (67.export biçimi) + ikincil satırlar
    base, mcfg = cfg("base"), cfg("m2")
    loc = {"version": h3["version"], "h2_version": h2["version"], "m1_model": h1["m1_model"], "q_4e": h1["q"],
           "alpha": a, "beta": b, "tau_regions": h3["calibration"]["tau_regions"],
           "q_regions": h3["calibration"]["q_regions"],
           "score_model": {"features": feats, "w": sm["w"].tolist(), "mu": sm["mu"].tolist(), "sd": sm["sd"].tolist()},
           "entropy_fill": sm["entropy_fill"], **rows["6"], "sigma_floor_m": floor, "ransac_px": 5.0,
           "volume_cfg": mcfg | {"sigma_scale": float(base["romav2"]["sigma_scale"])},
           "romav2": {"setting": base["romav2"]["setting_cache"], "n_matches": int(base["romav2"]["n_matches"]),
                      "sigma_scale_matcher": 1.0},
           "secondary_rows": {k: v for k, v in rows.items() if k != "6"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m3_params_h3_v2.json").write_text(json.dumps(loc, indent=2, ensure_ascii=False, allow_nan=False),
                                              encoding="utf-8")
    (OUT / "h2_v4_taus.json").write_text(json.dumps(h2taus, indent=2), encoding="utf-8")
    (OUT / "filter_h4_v2.json").write_text(json.dumps(
        {"selected": {k: getattr(fcfg, k) for k in fcfg.__dataclass_fields__}, "kappa": kappa, "gamma_m": gamma,
         "tune_regions": TRAIN, "kappa_regions": DEV, "kappa_dev_coverage": float(
             (df_k[df_k.started].err7 <= kappa * df_k[df_k.started].spread).mean())}, indent=2), encoding="utf-8")
    shutil.copy("results/faz8/q_sel_dev7.json", OUT / "q_sel_dev7.json")
    L = ["# Faz 8 ön-kayıt — son parametreler (yalnız geliştirme bölgeleri; `82_faz8_params.py`)", "",
         "Tanımlar: `configs/h1_v4.yaml`, `h2_v4.yaml`, `h3_v2.yaml`, `h4_v2.yaml`. Dosyalar `results/faz8/params_v2/`.", "",
         "| parametre | değer |", "|---|---|",
         f"| M1-C | `{h1['m1_model']}` |", f"| 4e q | {h1['q']} |",
         (f"| H2 eşikleri | 4a ≥ {h2taus['4a']:.0f} inlier; 5a S ≥ {h2taus['5a']:.4f} (calib başarı@25 hedefi "
         f"{tgt:.3f}); 2v S ≥ {h2taus['2v']:.4f} |")]
    for k, v in rows.items():
        if k == "6-tuzak":
            L.append(f"| M3 {k} | q̂ = {v['q'][0]:.3f}; geliştirme τ'ları: " + ", ".join(
                f"{r} {x[0]:.2f} ({x[2]})" for r, x in v["dev_trap_tau"].items()) + " |")
        else:
            L.append(f"| M3 {k} | τ = {v['tau']:.4f}, q̂ = " + "/".join(f"{x:.3f}" if x is not None else "∞"
                                                               for x in v["q"]) + f", n⁺ kabul {v['n_pos_acc']} |")
    L += ["| M4 filtre ayarı | " + ", ".join(f"{k} {getattr(fcfg, k):g}" for k in S72.GRID) + " |",
          f"| M4 κ | {kappa:.3f} (7 bölgede kapsama {(df_k[df_k.started].err7 <= kappa * df_k[df_k.started].spread).mean():.3f}) |",
          f"| M4 γ | {gamma:.0f} m |"]
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    log_run("82_faz8_params.py", Path("configs/h3_v2.yaml"), 0, "dev7", "tau", round(rows["6"]["tau"], 5))
    log_run("82_faz8_params.py", Path("configs/h3_v2.yaml"), 0, "dev7", "qhat", round(rows["6"]["q"][0], 5))
    log_run("82_faz8_params.py", Path("configs/h4_v2.yaml"), 0, "dev7", "kappa", round(kappa, 5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
