"""Faz 8 §2 – geliştirme bölgelerinde bölge-dışarıda (LORO) değerlendirme: Faz 6 sistemi (h2_v3 / h3_v1 / h4) değişmeden.

  python scripts/85_loro.py --check        # bu betiğin makinesi Faz 4/5 kuru denemelerini birebir üretiyor mu
  python scripts/85_loro.py                # 7 kat → results/faz8/loro_v1.json + docs/sonuclar/faz8/loro_v1.md
  python scripts/85_loro.py --groups       # 6 grup katı (08+09 birlikte; F8-3a) → loro_v1g
  python scripts/85_loro.py --rot m1cv --build-meas            # F8-4: M1-C çapraz uydurmalı dönmeyle ölçüm hacimleri
  python scripts/85_loro.py --groups --rot m1cv --system f84   # F8-4 sistemi, grup LORO → loro_v3g

--rot m1cv: her çiftin dönmesi, o bölgeyi görmemiş kat modelinin en olası yönü (4a; results/faz8/m1cv_probs.csv, 88).
Ölçüm hacimleri (satır 7) bu dönmeyle results/faz8/meas_m1cv/'de (Faz 5 dosyalarına dokunulmaz).
--system f84 (satır 7): kabul τ Faz 6 kuralı (calib dışındakiler), q̂ diğer geliştirme bölgelerinden (çapraz S), filtre
ayarı eğitim dışındakiler, κ diğer bütün geliştirme bölgelerinden (§4c).

7 geliştirme bölgesi: eğitim 01, 04, 08, 09, 10 + calib 05, 11. Test bölgeleri (02, 03, 06) okunmaz (assert).
Kat r (r dışarıda), Faz 6 tarifi r olmadan yeniden kurulur:
  S   (h2_v3 lojistik) ← eğitim \\ {r}
  τ, q̂ (h3_v1, satır 6) ← calib \\ {r}          (r = 05 → yalnız 11; r = 11 → yalnız 05)
  filtre ayarı (72 GRID) ← eğitim \\ {r};  κ ← calib \\ {r};  γ yok (satır 7)
  değerlendirme: r (satır 6: FAR-neg, kapsama, zor çeyrek; satır 7: medyan hata, azalma, kapsama)
Dönme (F8-1a): calib bölgeleri → M1-C birleşimi 4a kararı (Faz 6 modeli; M1-C eğitiminde yok); eğitim bölgeleri →
en çok inlier'lı dönme (satır 2) — M1-C bu bölgelerde örneklem içi (71_m4_measure ile aynı kural). M1'in kendi LORO'su
yeniden eğitim ister, ayrı aşama (loro_v1_m1).
Filtre ayarında eğitim bölgesi t'nin S'si eğitim \\ {r, t} ile (71'deki bölge-dışarıda S'nin kat içi karşılığı).
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import m3_conformal as C
from guvenloc import m4_filter as F
from guvenloc.metrics import log_run


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S61 = _load("m2s61", "scripts/61_m2_score.py")
S64 = _load("m3s64", "scripts/64_m3_conformal.py")
S72 = _load("m4f72", "scripts/72_m4_filter.py")

TEST = {"02", "03", "06"}
TRAIN = ["01", "04", "08", "09", "10"]
CALIB = ["05", "11"]
DEV = sorted(TRAIN + CALIB)
OUT = Path("results/faz8")
DOC = Path("docs/sonuclar/faz8")
VERSION = "loro_v1"
MEAS_M1CV = Path("results/faz8/meas_m1cv")
GROUPS = [["01"], ["04"], ["05"], ["08", "09"], ["10"], ["11"]]          # F8-3a: split.yaml groups (huzhou3)


def fold_list(groups: bool) -> list[list[str]]:
    return GROUPS if groups else [[r] for r in DEV]


def key(out: list[str]) -> str:
    return "+".join(out)


def cfgs():
    h2 = yaml.safe_load(Path("configs/h2.yaml").read_text(encoding="utf-8"))
    h3 = yaml.safe_load(Path("configs/h3.yaml").read_text(encoding="utf-8"))
    h4 = yaml.safe_load(Path("configs/h4.yaml").read_text(encoding="utf-8"))
    assert h3["calibration_regions"] == CALIB and h4["calibration_regions"] == CALIB
    assert h4["tuning_regions"] == TRAIN
    return h2, h3, h4


def dev_rows(h3: dict, rot_src: str = "f81a") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(çift, dönme) satırları (S'siz) + çift başına seçilen dönme (F8-1a ya da m1cv)."""
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str}).set_index("pair_id")
    tr, ca = S61.load_split("train", pairs), S61.load_split("calib", pairs)
    d = pd.concat([tr, ca], ignore_index=True).join(pairs[["terrain", "agl_m"]], on="pair_id")
    assert not TEST & set(d.region) and set(d.region) == set(DEV)
    dec = pd.read_csv(S61.M1_DECISIONS.format(model=h3["system"]["m1_model"]))
    rot_ca = dec[dec.row == "4a"].set_index("pair_id").rot
    t = tr.loc[tr.groupby("pair_id").n_inliers.idxmax()].set_index("pair_id").rot
    rot = pd.concat([t, rot_ca[rot_ca.index.isin(ca.pair_id)]])
    if rot_src == "m1cv":
        rot = m1cv_rot("pairs")
    assert rot.index.is_unique and set(rot.index) == set(d.pair_id)
    return d, rot


def m1cv_rot(kind: str) -> pd.Series:
    pr = pd.read_csv("results/faz8/m1cv_probs.csv", dtype={"region": str})
    pr = pr[pr.kind == kind]
    assert not TEST & set(pr.region)
    return pd.Series(np.array([0, 90, 180, 270])[pr[["p0", "p90", "p180", "p270"]].to_numpy().argmax(1)],
                     index=pr.pair_id.to_numpy(), name="rot")


def build_meas(d: pd.DataFrame, rot: pd.Series, h2: dict, params: dict) -> int:
    """71.measure ile aynı ölçüm, yeni dönmeyle; S: calib → bütün eğitim, eğitim t → eğitim \\ {t} (71 ile aynı)."""
    S71 = _load("m4m71", "scripts/71_m4_measure.py")
    S71.OUT = MEAS_M1CV
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str}).set_index("pair_id")
    d = d.copy()
    d["S"] = np.nan
    for r in DEV:
        m = d.region.eq(r).to_numpy()
        d.loc[m, "S"] = score(d, [t for t in TRAIN if t != r], h2)[m]
    f = frames(d, rot, DEV)
    f = f[f.is_pos].reset_index(drop=True).drop(columns=["terrain"])          # measure pairs'tan ekler
    S71.measure(f, pairs, params, verbose=False)
    seq = MEAS_M1CV / "seq_stats.csv"
    if not seq.exists():
        seq.write_bytes(Path("results/faz5/m4/seq_stats.csv").read_bytes())
    return 0


def score(d: pd.DataFrame, fit_regions, h2: dict) -> np.ndarray:
    sm = S64.fit_S(d[d.region.isin(fit_regions)], h2)
    return S61.score_frame(sm, d, h2["score_model"]["features"])


def frames(d: pd.DataFrame, rot: pd.Series, regions) -> pd.DataFrame:
    x = d[d.region.isin(regions)]
    return S64.frame_rows(x, rot[rot.index.isin(x.pair_id)])


def calibration(cal_f: pd.DataFrame, h3: dict) -> C.Calibration:
    """Satır 6 kalibrasyonu (64.run_pair'deki '6' varyantı ile aynı)."""
    s, e, sg, _, mb = S64.variants(cal_f, float(h3["system"]["sigma_floor_m"]))["6"]
    p = cal_f.is_pos.to_numpy()
    return C.fit(s[~p], s[p], e[p], sg[p], float(h3["alpha"]), float(h3["beta"]), mondrian_bins=mb)


# ---------------------------------------------------------------- M4 (satır 7)

def region_meas(rid: str, S: pd.Series, cal: C.Calibration, params: dict) -> dict:
    """72.load_region + katın kabulü (geçerli hacim ∧ S > τ ∧ sonlu q̂) ve q̂'sı."""
    R = S72.load_region(rid, params)
    d = R["d"]
    key = pd.MultiIndex.from_arrays([d.pair_id, d.rot])
    s = S.reindex(key).to_numpy(float)
    assert np.isfinite(s).all(), f"{rid}: ölçüm tablosunun dönmesi kat çerçevesinde yok"
    d["S"] = s
    d["accept"] = C.volume_usable(d.x, d.y, d.theta, d.mass) & cal.accept(s, d.sigma_hat)
    R["q"] = float(cal.q[0])
    return R


_REGS: dict = {}                                    # fork ile alt süreçlere miras (ölçüm dizileri pickle edilmez)
WORKERS = 16


def _tune_one(vals):
    cfg = replace(F.FilterCfg(), **dict(zip(S72.GRID, vals, strict=True)))
    df = pd.concat([S72.run(R, cfg) for R in _REGS.values()])
    return float(df.err7.median())


def tune(regs: dict) -> F.FilterCfg:
    """72.tune ile aynı ölçüt (havuzlanmış medyan hata, satır 7; en küçük, eşitlikte ızgara sırası); dosya yazmaz."""
    keys = list(S72.GRID)
    grid = list(itertools.product(*S72.GRID.values()))
    _REGS.clear()
    _REGS.update(regs)
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("fork")) as pool:
        med = list(pool.map(_tune_one, grid))
    best = grid[int(np.argmin(med))]
    return replace(F.FilterCfg(), **dict(zip(keys, best, strict=True)))


def S_cross(d: pd.DataFrame, t: str, tr_r: list[str], h2: dict, S_fold: pd.Series) -> pd.Series:
    """Bölge t'nin S'si: eğitim bölgesiyse eğitim \\ {dışarıdakiler, t}, değilse kat S'si."""
    if t not in TRAIN:
        return S_fold
    m = d.region.eq(t).to_numpy()
    return pd.Series(score(d, [u for u in tr_r if u != t], h2)[m],
                     index=pd.MultiIndex.from_frame(d.loc[m, ["pair_id", "rot"]]))


def qhat_dev(d: pd.DataFrame, rot: pd.Series, out: list[str], tau: float, h2: dict, h3: dict,
             S_fold: pd.Series) -> float:
    """§4c: q̂, dışarıdakiler hariç bütün geliştirme bölgelerinin kabul edilmiş pozitiflerinden (çapraz S)."""
    tr_r = [t for t in TRAIN if t not in out]
    rs = []
    for x in [r for r in DEV if r not in out]:
        Sx = S_cross(d, x, tr_r, h2, S_fold)
        fx = frames(d.assign(S=Sx.reindex(pd.MultiIndex.from_frame(d[["pair_id", "rot"]])).to_numpy()), rot, [x])
        s, e, sg, _, _ = S64.variants(fx, float(h3["system"]["sigma_floor_m"]))["6"]
        p = fx.is_pos.to_numpy()
        ok = C.accepted_scores(s[p], tau)
        rs.append(e[p][ok] / sg[p][ok])
    return C.radius_quantile(np.concatenate(rs), float(h3["beta"]))


def m4_fold(out: list[str], d: pd.DataFrame, h2: dict, cal: C.Calibration, S_fold: pd.Series, params: dict,
            system: str = "faz6") -> dict:
    tr_r = [t for t in TRAIN if t not in out]
    ca_r = [c for c in CALIB if c not in out]
    regs_tune = {t: region_meas(t, S_cross(d, t, tr_r, h2, S_fold), cal, params) for t in tr_r}
    t0 = time.time()
    cfg = tune(regs_tune)
    k_regs = ca_r if system == "faz6" else [r for r in DEV if r not in out]
    df_k = pd.concat([S72.run(region_meas(c, S_cross(d, c, tr_r, h2, S_fold), cal, params), cfg) for c in k_regs],
                     ignore_index=True)
    kappa = S72.kappa_for(df_k)
    df_r = pd.concat([S72.run(region_meas(r, S_fold, cal, params), cfg) for r in out], ignore_index=True)
    res = S72.summarize(df_r, kappa)
    res.pop("per_region")
    res |= {"cfg": {k: getattr(cfg, k) for k in S72.GRID}, "kappa_regions": k_regs, "tune_regions": tr_r,
            "q": float(cal.q[0]), "tau": float(cal.tau),
            "tune_sec": round(time.time() - t0, 1)}
    return res


# ---------------------------------------------------------------- katlar

def fold(out: list[str], d: pd.DataFrame, rot: pd.Series, h2, h3, params, with_m4: bool,
         system: str = "faz6", rot_src: str = "f81a") -> dict:
    tr_r = [t for t in TRAIN if t not in out]
    ca_r = [c for c in CALIB if c not in out]
    d = d.copy()
    d["S"] = score(d, tr_r, h2)
    S_fold = pd.Series(d.S.to_numpy(), index=pd.MultiIndex.from_frame(d[["pair_id", "rot"]]))
    cal_f, ev_f = frames(d, rot, ca_r), frames(d, rot, out)
    m3 = S64.run_pair(cal_f, ev_f, h3)
    res = {"region": key(out), "terrain": "/".join(sorted(ev_f.terrain.unique())),
           "rot_source": ("M1-C 4a (çapraz)" if rot_src == "m1cv" else
                          "M1-C 4a" if set(out) <= set(CALIB) else "satır 2"),
           "n_pos": int(ev_f.is_pos.sum()), "n_neg": int((~ev_f.is_pos).sum()), "S_regions": tr_r,
           "cal_regions": ca_r, "m3": m3}
    if with_m4:
        cal = calibration(cal_f, h3)
        if system == "f84":                               # τ Faz 6 kuralı, q̂ diğer geliştirme bölgelerinden (§4c)
            cal = C.Calibration(tau=cal.tau, q=np.array([qhat_dev(d, rot, out, cal.tau, h2, h3, S_fold)]))
        res["m4"] = m4_fold(out, d, h2, cal, S_fold, params, system)
    return res


def check(d, rot, h2, h3, h4, params) -> int:
    """Faz 4 h3_dry (05 → 11, 11 → 05) ve Faz 5 h4_dry (κ 05 → 11, 11 → 05) bu makineyle birebir mi?"""
    d = d.copy()
    d["S"] = score(d, TRAIN, h2)
    old3 = json.loads(Path("results/faz4/m3/h3_dry.json").read_text(encoding="utf-8"))
    old4 = json.loads(Path("results/faz5/m4/h4_dry.json").read_text(encoding="utf-8"))["7"]
    cfg = F.FilterCfg(**json.loads(Path("results/faz5/m4/tune.json").read_text(encoding="utf-8"))["selected"])
    S_all = pd.Series(d.S.to_numpy(), index=pd.MultiIndex.from_frame(d[["pair_id", "rot"]]))
    cal = calibration(frames(d, rot, CALIB), h3)
    assert math.isclose(cal.tau, params["tau"]) and np.allclose(cal.q, C.q_from_json(params["q"]))
    ok = True
    for a, b in (("05", "11"), ("11", "05")):
        new = S64.run_pair(frames(d, rot, [a]), frames(d, rot, [b]), h3)
        for row in ("6", "6-std", "6-inl"):
            for m in ("far_neg", "coverage", "coverage_hard", "tau"):
                same = math.isclose(new[row][m], old3[f"{a} → {b}"][row][m], rel_tol=1e-9, abs_tol=1e-12)
                ok &= same
                if not same:
                    print(f"FARK h3 {a}→{b} {row} {m}: {new[row][m]} ≠ {old3[f'{a} → {b}'][row][m]}")
        dk = S72.run(region_meas(a, S_all, cal, params), cfg)
        db = S72.run(region_meas(b, S_all, cal, params), cfg)
        v = S72.summarize(db, S72.kappa_for(dk))
        for m in ("med6", "med7", "coverage7", "kappa"):
            same = math.isclose(v[m], old4[f"kappa {a} → {b}"][m], rel_tol=1e-9)
            ok &= same
            if not same:
                print(f"FARK h4 κ {a}→{b} {m}: {v[m]} ≠ {old4[f'kappa {a} → {b}'][m]}")
    print("denetim:", "birebir aynı ✓" if ok else "FARK VAR ✗")
    return 0 if ok else 1


def report(res: dict, h3: dict, h4: dict) -> list[str]:
    c3, c4 = h3["criteria"], h4["criteria"]
    L = [f"# Faz 8 §2 — Faz 6 sisteminin LORO değerlendirmesi (`{VERSION}`, geliştirme bölgeleri; test değil)", "",
         ("Katlar: " + ("grup başına, 08+09 birlikte dışarıda (F8-3a). " if VERSION.endswith("g") else
          "bölge başına (08/09 katları grup sızıntılı, F8-3a). ") + "Her katta dışarıdakiler hariç; S eğitim \\ {r}, τ/q̂ calib \\ {r}, filtre ayarı eğitim \\ {r}, "
          "κ calib \\ {r}. Dönme: calib bölgelerinde M1-C 4a, eğitim bölgelerinde satır 2 (F8-1a). "
          f"Ölçütler H3: FAR-neg ≤ {c3['far_neg_max']}, kapsama ≥ {c3['coverage_min']}, zor çeyrek ≥ "
          f"{c3['coverage_hard_min']}; H4: azalma ≥ {c4['median_reduction_min']} (p < {c4['wilcoxon_p_max']}), "
          f"kapsama ≥ {c4['coverage_min']}. GA: Clopper–Pearson %95."), "",
         "## Satır 6 (M3, σ̂ normalize conformal)", "",
         ("| dışarıda | arazi | dönme | τ/q̂ bölgeleri | n⁺ / n⁻ | FAR-neg [GA] | kabul (poz.) | kapsama [GA] | "
         "zor çeyrek | yarıçap medyan | H3 (i)(ii)(iii) |"), "|---|" + "---|" * 10]
    for r, x in res["folds"].items():
        v = x["m3"]["6"]
        ok = (v["far_neg"] <= c3["far_neg_max"], v["coverage"] >= c3["coverage_min"],
              v["coverage_hard"] >= c3["coverage_hard_min"])
        L.append(f"| {r} | {x['terrain']} | {x['rot_source']} | {'+'.join(x['cal_regions'])} | "
                 f"{x['n_pos']} / {x['n_neg']} | {v['far_neg']:.3f} [{v['far_neg_cp'][0]:.3f}, "
                 f"{v['far_neg_cp'][1]:.3f}] | {v['accept_pos']:.3f} | {v['coverage']:.3f} [{v['coverage_cp'][0]:.3f}, "
                 f"{v['coverage_cp'][1]:.3f}] (n {v['n_pos_acc']}) | {v['coverage_hard']:.3f} | "
                 f"{v['radius_median_m']:.0f} m | " + " ".join("✓" if o else "✗" for o in ok) + " |")
    L += ["", "İkincil satırlar (FAR-neg / kapsama): " + "; ".join(
        f"{r}: " + ", ".join(f"{row} {x['m3'][row]['far_neg']:.3f}/{x['m3'][row]['coverage']:.3f}"
                             for row in ("6-std", "6-M", "6-inl")) for r, x in res["folds"].items()), ""]
    if all("m4" in x for x in res["folds"].values()):
        L += ["## Satır 7 (M4, filtre)", "",
              ("| dışarıda | n | med6 | med7 | azalma [GA] | Wilcoxon p | κ (bölgeler) | kapsama 7 | "
              "yarıçap medyan | ayar (lik_power, σ_pos_rate, eps, θ_σ, reset) | H4 (i)(ii) |"), "|---|" + "---|" * 10]
        for r, x in res["folds"].items():
            v = x["m4"]
            ok = (v["reduction"] >= c4["median_reduction_min"] and v["wilcoxon_p"] < c4["wilcoxon_p_max"],
                  v["coverage7"] >= c4["coverage_min"])
            cfg = ", ".join(f"{v['cfg'][k]:g}" for k in S72.GRID)
            L.append(f"| {r} | {v['n']} | {v['med6']:.1f} | {v['med7']:.1f} | {v['reduction']:.3f} "
                     f"[{v['reduction_ci'][0]:.3f}, {v['reduction_ci'][1]:.3f}] | {v['wilcoxon_p']:.1e} | "
                     f"{v['kappa']:.2f} ({'+'.join(v['kappa_regions'])}) | {v['coverage7']:.3f} | "
                     f"{v['radius7_median']:.0f} m | {cfg} | " + " ".join("✓" if o else "✗" for o in ok) + " |")
        L.append("")
    s = res["summary"]
    L += ["## Özet", "",
          (f"- Satır 6 FAR-neg: ortalama |FAR − α| = {s['far_mean_abs_dev']:.3f}, en büyük {s['far_max']:.3f} "
          f"({s['far_max_region']}); FAR > {c3['far_neg_max']} olan katlar: {', '.join(s['far_fail']) or 'yok'}."),
          (f"- Satır 6 kapsama < {c3['coverage_min']} olan katlar: {', '.join(s['cov_fail']) or 'yok'}; zor çeyrek < "
          f"{c3['coverage_hard_min']}: {', '.join(s['hard_fail']) or 'yok'}.")]
    if "m4_fail" in s:
        L.append(f"- Satır 7 H4'ü sağlamayan katlar: {', '.join(s['m4_fail']) or 'yok'}.")
    L.append("- M1 (yön hatası): bu tabloda yok — M1-C'nin LORO'su yeniden eğitim ister (ayrı aşama, F8-1a).")
    return L


def summary(res: dict, h3: dict, h4: dict) -> dict:
    a, c3, c4 = float(h3["alpha"]), h3["criteria"], h4["criteria"]
    f = res["folds"]
    far = {r: x["m3"]["6"]["far_neg"] for r, x in f.items()}
    s = {"far_mean_abs_dev": float(np.mean([abs(v - a) for v in far.values()])), "far_max": max(far.values()),
         "far_max_region": max(far, key=far.get),
         "far_fail": [r for r, v in far.items() if v > c3["far_neg_max"]],
         "cov_fail": [r for r, x in f.items() if not x["m3"]["6"]["coverage"] >= c3["coverage_min"]],
         "hard_fail": [r for r, x in f.items() if not x["m3"]["6"]["coverage_hard"] >= c3["coverage_hard_min"]]}
    if all("m4" in x for x in f.values()):
        s["m4_fail"] = [r for r, x in f.items()
                        if not (x["m4"]["reduction"] >= c4["median_reduction_min"]
                                and x["m4"]["wilcoxon_p"] < c4["wilcoxon_p_max"]
                                and x["m4"]["coverage7"] >= c4["coverage_min"])]
    return s


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-m4", action="store_true", help="yalnız satır 6 (hızlı)")
    ap.add_argument("--only", nargs="*", help="yalnız bu katlar")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--groups", action="store_true", help="grup katları (08+09 birlikte, F8-3a)")
    ap.add_argument("--rot", choices=["f81a", "m1cv"], default="f81a")
    ap.add_argument("--system", choices=["faz6", "f84"], default="faz6")
    ap.add_argument("--build-meas", action="store_true")
    a = ap.parse_args()
    global VERSION
    if a.system == "f84" and a.rot != "m1cv":
        sys.exit("--system f84 için --rot m1cv gerekli (F8-4)")
    VERSION = ("loro_v3" if a.system == "f84" else VERSION) + ("g" if a.groups else "")
    if a.rot == "m1cv":
        S72.OUT = MEAS_M1CV
    h2, h3, h4 = cfgs()
    params = json.loads(Path("results/faz4/m3/m3_params_h3_v1.json").read_text(encoding="utf-8"))
    d, rot = dev_rows(h3, a.rot)
    if a.build_meas:
        return build_meas(d, rot, h2, params)
    global WORKERS
    WORKERS = a.workers
    if a.check:
        return check(d, rot, h2, h3, h4, params)
    res = {"version": VERSION, "system": {"h2": h2["version"], "h3": h3["version"], "rot": a.rot, "m4": a.system,
                                          "m1_model": h3["system"]["m1_model"] if a.rot == "f81a" else "m1cv (88)"},
           "folds": {}}
    for out in fold_list(a.groups):
        r = key(out)
        if a.only and r not in a.only:
            continue
        t0 = time.time()
        res["folds"][r] = fold(out, d, rot, h2, h3, params, not a.no_m4, a.system, a.rot)
        v = res["folds"][r]["m3"]["6"]
        m4 = res["folds"][r].get("m4")
        print(f"kat {r}: FAR-neg {v['far_neg']:.3f}, kapsama {v['coverage']:.3f}, zor {v['coverage_hard']:.3f}"
              + (f"; satır 7 med {m4['med6']:.1f} → {m4['med7']:.1f} m, kapsama {m4['coverage7']:.3f}" if m4 else "")
              + f" [{time.time() - t0:.0f} s]", flush=True)
    if a.only:
        print(json.dumps(res, indent=1, default=float)[:2000])
        return 0
    res["summary"] = summary(res, h3, h4)
    L = report(res, h3, h4)
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    (OUT / f"{VERSION}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (DOC / f"{VERSION}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    for r, x in res["folds"].items():
        for m in ("far_neg", "coverage", "coverage_hard"):
            log_run("85_loro.py", Path("configs/h3.yaml"), 0, f"loro_{r}", f"row6_{m}", round(x["m3"]["6"][m], 5))
        if "m4" in x:
            for m in ("med7", "reduction", "coverage7"):
                log_run("85_loro.py", Path("configs/h4.yaml"), 0, f"loro_{r}", f"row7_{m}", round(x["m4"][m], 5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
