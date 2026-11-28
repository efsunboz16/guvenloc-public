"""Faz 8 §4b–4c (G2) – bölge içi tuzak eşiği ve 6 bölgeden q̂, LORO (F8-2a). Test bölgeleri okunmaz.

  python scripts/87_trap_loro.py --m1        # calib tuzak karolarında M1-C 4a dönmesi (GPU, bir kez)
  python scripts/87_trap_loro.py             # 7 kat × 4 değişken → results/faz8/loro_v2_m3.json + docs/sonuclar/faz8/loro_v2_m3.md
  python scripts/87_trap_loro.py --groups    # 6 grup katı (08+09 birlikte; F8-3a) → loro_v2g_m3
  python scripts/87_trap_loro.py --groups --rot m1cv   # F8-4: çapraz uydurmalı M1-C dönmesi (çift + tuzak) → loro_v3g_m3

Değişkenler (satır 6; konum hacim tepesi, σ̂ = spread_m, S = h2_v3 ailesi):
  A  τ Faz 6 (calib \\ {r} negatifleri),  q̂ calib \\ {r}          = loro_v1 satır 6 (birebir denetlenir)
  B  τ tuzak (bölgenin kendi tuzakları), q̂ calib \\ {r}
  C  τ Faz 6,                            q̂ 6 geliştirme bölgesi
  D  τ tuzak,                            q̂ 6 geliştirme bölgesi   (F8-2a adayı)
Tuzak τ_t: t'nin tuzak skorlarının ⌈(n+1)(1−α)⌉-inci sıra istatistiği; n < 50 → τ Faz 6 (calib \\ {r}).
q̂ 6 bölge: t ∈ dev \\ {r} kabul edilmiş pozitifleri (her biri kendi τ'su ile), S çapraz uydurmalı (eğitim t: eğitim \\ {r, t}).
Seçim (F8-2a): D'nin A'ya göre ortalama |FAR − α| ve en büyük FAR'ı düşürmesi, havuz başarı@25'in göreli düşüşü ≤ %10.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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


L85 = _load("loro85", "scripts/85_loro.py")
S61, S64 = L85.S61, L85.S64
TRAIN, CALIB, DEV, TEST = L85.TRAIN, L85.CALIB, L85.DEV, L85.TEST
TRAP_PAIRS = Path("data/pairs/trap_v1.csv")
TRAP_ROT = Path("results/faz8/trap_m1_rot_calib.csv")
OUT, DOC = L85.OUT, L85.DOC
VERSION = "loro_v2_m3"
N_TRAP_MIN = 50
VARIANTS = {"A": ("faz6", "calib"), "B": ("trap", "calib"), "C": ("faz6", "dev6"), "D": ("trap", "dev6")}


def m1_trap_rot(h3: dict) -> int:
    """calib tuzak çiftlerinde M1-C birleşimi en olası dönme (4a; negatiflerle aynı kural)."""
    R56 = _load("m1c56", "scripts/56_m1c_roma.py")
    tp = pd.read_csv(TRAP_PAIRS, dtype={"region": str, "tile_region": str})
    p = tp[tp.region.isin(CALIB)].sort_values("pair_id").reset_index(drop=True)
    tiles = R56.tiles_for(p, Path("data/m1/trap_calib_pairs_513.npy"))
    probs, _ = R56.m1_rot_probs(h3["system"]["m1_model"], p, tiles)
    out = pd.DataFrame({"pair_id": p.pair_id, "rot": [S64.ROTS[i] for i in probs.argmax(1)]})
    TRAP_ROT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(TRAP_ROT, index=False)
    print(f"yazıldı: {TRAP_ROT} ({len(out)} çift)", out.rot.value_counts().to_dict())
    return 0


def trap_rows(rot_src: str = "f81a") -> tuple[pd.DataFrame, pd.Series]:
    tp = pd.read_csv(TRAP_PAIRS, dtype={"region": str, "tile_region": str}).set_index("pair_id")
    t = pd.concat([S61.load_split(s, tp, tag="trap_v1") for s in ("train", "calib")], ignore_index=True)
    assert not TEST & set(t.region) and not t.is_pos.any()
    rt = t[t.region.isin(TRAIN)]
    rot_tr = rt.loc[rt.groupby("pair_id").n_inliers.idxmax()].set_index("pair_id").rot
    rot_ca = pd.read_csv(TRAP_ROT).set_index("pair_id").rot
    rot = pd.concat([rot_tr, rot_ca]) if rot_src == "f81a" else L85.m1cv_rot("trap")
    assert rot.index.is_unique and set(rot.index) == set(t.pair_id)
    return t, rot


def scored_frames(d, rot, regions, S_by_region: dict) -> pd.DataFrame:
    """Her bölge kendi S modeliyle (çapraz uydurma) puanlanmış, seçilen dönmede satırlar."""
    out = []
    for t in regions:
        x = d[d.region == t].copy()
        x["S"] = S61.score_frame(S_by_region[t], x, S_by_region["features"])
        out.append(S64.frame_rows(x, rot[rot.index.isin(x.pair_id)]))
    return pd.concat(out, ignore_index=True)


def arrays(f: pd.DataFrame, floor: float):
    s, e, sg, _, _ = S64.variants(f, floor)["6"]
    return s, e, sg, f.is_pos.to_numpy()


def evaluate(tau, q: float, f: pd.DataFrame, floor: float) -> dict:
    """tau: sayı ya da {bölge: τ} (grup katında her dışarıdaki bölge kendi tuzak τ'su ile)."""
    s, e, sg, pos = arrays(f, floor)
    if isinstance(tau, dict):
        trow = f.region.map(tau).to_numpy(float)
        r = {}
        acc = np.isfinite(s) & (s > trow) & math.isfinite(q)
        ap = acc & pos
        rad = q * sg
        cov = e[ap] <= rad[ap]
        hard = sg[ap] >= np.quantile(sg[ap], 0.75) if ap.sum() else np.zeros(0, bool)
        r = {"far_neg": float(acc[~pos].mean()), "n_neg": int((~pos).sum()), "k_neg_acc": int(acc[~pos].sum()),
             "accept_pos": float(acc[pos].mean()), "n_pos_acc": int(ap.sum()),
             "coverage": float(cov.mean()) if ap.sum() else math.nan, "k_cov": int(cov.sum()),
             "coverage_hard": float(cov[hard].mean()) if hard.sum() else math.nan, "n_hard": int(hard.sum()),
             "k_cov_hard": int(cov[hard].sum()), "radius_mean_m": float(rad[ap].mean()) if ap.sum() else math.nan,
             "radius_median_m": float(np.median(rad[ap])) if ap.sum() else math.nan}
        tau = {k: float(v) for k, v in tau.items()}
    else:
        cal = C.Calibration(tau=tau, q=np.array([q]))
        r = C.evaluate(cal, s, pos, e, sg)
        acc = cal.accept(s, sg)
    r["succ25"] = float((acc & pos & (np.nan_to_num(e, nan=np.inf) <= 25))[pos].mean())
    r["k_succ25"] = int((acc & pos & (np.nan_to_num(e, nan=np.inf) <= 25)).sum())
    r["far_neg_cp"] = S64.cp(r["k_neg_acc"], r["n_neg"])
    r["coverage_cp"] = S64.cp(r["k_cov"], r["n_pos_acc"])
    r["tau"], r["q"] = tau, (q if math.isfinite(q) else None)
    return r


def fold(out: list[str], d, rot, t, trot, h2, h3) -> dict:
    a, b, floor = float(h3["alpha"]), float(h3["beta"]), float(h3["system"]["sigma_floor_m"])
    tr_r, ca_r = [x for x in TRAIN if x not in out], [x for x in CALIB if x not in out]
    dev_r = [x for x in DEV if x not in out]
    feats = h2["score_model"]["features"]
    fit = lambda regs: S64.fit_S(d[d.region.isin(regs)], h2)
    sm_r = fit(tr_r)
    S_eval = {"features": feats} | {x: sm_r for x in [*out, *ca_r]}               # dışarıdakiler ve calib: eğitim \ {r}
    S_cross = {"features": feats} | {x: (fit([u for u in tr_r if u != x]) if x in TRAIN else sm_r) for x in dev_r}
    ev = scored_frames(d, rot, out, S_eval)
    cal_f = scored_frames(d, rot, ca_r, S_eval)
    s_c, e_c, sg_c, p_c = arrays(cal_f, floor)
    tau_faz6 = C.reject_threshold(s_c[~p_c], a)

    def trap_tau(x: str, S_by) -> tuple[float, int, str]:
        tx = t[t.region == x]
        if tx.pair_id.nunique() < N_TRAP_MIN:
            return tau_faz6, int(tx.pair_id.nunique()), "faz6 (tuzak < 50)"
        sx = arrays(scored_frames(t, trot, [x], S_by), floor)[0]
        return C.reject_threshold(sx, a), len(sx), "tuzak"

    # tuzak τ'su bölgenin kendi S'siyle: r ve calib → eğitim \ {r}; eğitim bölgesi t → eğitim \ {r, t}
    taus = {"faz6": {x: (tau_faz6, 0, "faz6") for x in [*out, *dev_r]},
            "trap": {x: trap_tau(x, S_eval if x in (*out, *ca_r) else S_cross) for x in [*out, *dev_r]}}

    def qhat(tau_src: str, q_src: str) -> float:
        if q_src == "calib":
            if tau_src == "faz6":
                acc = C.accepted_scores(s_c[p_c], tau_faz6)
                return C.radius_quantile(e_c[p_c][acc] / sg_c[p_c][acc], b)
            rs = []
            for c in ca_r:                                    # her calib bölgesi kendi tuzak τ'su ile
                sc, ec, gc, pc = arrays(cal_f[cal_f.region == c], floor)
                ok = C.accepted_scores(sc[pc], taus["trap"][c][0])
                rs.append(ec[pc][ok] / gc[pc][ok])
            return C.radius_quantile(np.concatenate(rs), b)
        rs = []
        for x in dev_r:
            fx = scored_frames(d, rot, [x], S_cross)
            sx, ex, gx, px = arrays(fx, floor)
            tx = taus[tau_src][x][0]
            ok = C.accepted_scores(sx[px], tx)
            rs.append(ex[px][ok] / gx[px][ok])
        return C.radius_quantile(np.concatenate(rs), b)

    res = {"region": L85.key(out), "terrain": "/".join(sorted(ev.terrain.unique())),
           "n_trap": sum(taus["trap"][x][1] for x in out),
           "tau_src_r": "/".join(sorted({taus["trap"][x][2] for x in out})), "variants": {}}
    for k, (ts, qs) in VARIANTS.items():
        tau = taus[ts][out[0]][0] if len(out) == 1 else {x: taus[ts][x][0] for x in out}
        res["variants"][k] = evaluate(tau, qhat(ts, qs), ev, floor)
    return res


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", action="store_true")
    ap.add_argument("--groups", action="store_true", help="grup katları (08+09 birlikte, F8-3a)")
    ap.add_argument("--rot", choices=["f81a", "m1cv"], default="f81a")
    a = ap.parse_args()
    global VERSION
    v = "loro_v3" if a.rot == "m1cv" else "loro_v2"
    VERSION = f"{v}{'g' if a.groups else ''}_m3"
    ref = ("loro_v3" if a.rot == "m1cv" else "loro_v1") + ("g" if a.groups else "") + ".json"
    h2, h3, _ = L85.cfgs()
    if a.m1:
        return m1_trap_rot(h3)
    d, rot = L85.dev_rows(h3, a.rot)
    t, trot = trap_rows(a.rot)
    loro1 = json.loads((OUT / ref).read_text(encoding="utf-8"))["folds"]
    res = {}
    folds = L85.fold_list(a.groups)
    keys = [L85.key(o) for o in folds]
    for out in folds:
        r = L85.key(out)
        res[r] = fold(out, d, rot, t, trot, h2, h3)
        A, old = res[r]["variants"]["A"], loro1[r]["m3"]["6"]
        for m in ("far_neg", "coverage", "coverage_hard"):     # A = loro_v1 satır 6
            assert math.isclose(A[m], old[m], rel_tol=1e-12) or (math.isnan(A[m]) and math.isnan(old[m])), (r, m)
        print(f"kat {r}: " + "; ".join(f"{k} FAR {v['far_neg']:.3f} kaps {v['coverage']:.3f} b@25 {v['succ25']:.3f}"
                                       for k, v in res[r]["variants"].items()), flush=True)
    alpha = float(h3["alpha"])
    n_pos = {r: loro1[r]["n_pos"] for r in keys}
    summ = {}
    for k in VARIANTS:
        far = {r: res[r]["variants"][k]["far_neg"] for r in keys}
        summ[k] = {"far_mean_abs_dev": float(np.mean([abs(v - alpha) for v in far.values()])),
                   "far_max": max(far.values()), "far_max_region": max(far, key=far.get),
                   "succ25_pooled": sum(res[r]["variants"][k]["k_succ25"] for r in keys) / sum(n_pos.values()),
                   "coverage_min": min(res[r]["variants"][k]["coverage"] for r in keys),
                   "coverage_mean": float(np.mean([res[r]["variants"][k]["coverage"] for r in keys]))}
    A, D = summ["A"], summ["D"]
    sel = {"lower_mean_abs_dev": D["far_mean_abs_dev"] < A["far_mean_abs_dev"], "lower_max": D["far_max"] < A["far_max"],
           "succ25_rel_drop": 1 - D["succ25_pooled"] / A["succ25_pooled"]}
    sel["succ25_ok"] = sel["succ25_rel_drop"] <= 0.10
    sel["selected"] = bool(sel["lower_mean_abs_dev"] and sel["lower_max"] and sel["succ25_ok"])
    out = {"version": VERSION, "folds": res, "summary": summ, "selection": sel, "n_trap_min": N_TRAP_MIN}
    L = [f"# Faz 8 G2 — bölge içi tuzak eşiği ve 6 bölgeden q̂, LORO (`{VERSION}`; geliştirme, test değil)", "",
         ("Satır 6 (σ̂ normalize conformal). A = Faz 6 (τ ve q̂ calib \\ {r}; `loro_v1` ile birebir), B = tuzak τ, "
          "C = q̂ 6 bölge, D = ikisi (F8-2a adayı). Başarı@25 = kabul ∧ hata ≤ 25 m, bütün pozitiflerde."), "",
         "| dışarıda | arazi | tuzak (n) | " + " | ".join(f"{k} FAR / kapsama / b@25" for k in VARIANTS) + " |",
         "|---|---|---|" + "---|" * len(VARIANTS)]
    for r, x in res.items():
        L.append(f"| {r} | {x['terrain']} | {x['tau_src_r']} ({x['n_trap']}) | " + " | ".join(
            f"{v['far_neg']:.3f} / {v['coverage']:.3f} / {v['succ25']:.3f}" for v in x["variants"].values()) + " |")
    L += ["", "| değişken | ort. \\|FAR − α\\| | en büyük FAR | havuz başarı@25 | kapsama ort. / en küçük |",
          "|---|---|---|---|---|"]
    for k, v in summ.items():
        L.append(f"| {k} | {v['far_mean_abs_dev']:.3f} | {v['far_max']:.3f} ({v['far_max_region']}) | "
                 f"{v['succ25_pooled']:.3f} | {v['coverage_mean']:.3f} / {v['coverage_min']:.3f} |")
    L += ["", (f"**F8-2a seçimi (D, A'ya göre):** ort. |FAR − α| düşer {'✓' if sel['lower_mean_abs_dev'] else '✗'}; "
               f"en büyük FAR düşer {'✓' if sel['lower_max'] else '✗'}; başarı@25 göreli düşüş "
               f"{sel['succ25_rel_drop']:.3f} ≤ 0,10 {'✓' if sel['succ25_ok'] else '✗'} → "
               f"**{'tuzak eşiği seçildi' if sel['selected'] else 'tuzak eşiği seçilmedi (Faz 6 τ kuralı kalır)'}**.")]
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    (OUT / f"{VERSION}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (DOC / f"{VERSION}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    for k, v in summ.items():
        for m in ("far_mean_abs_dev", "far_max", "succ25_pooled"):
            log_run("87_trap_loro.py", Path("configs/h3.yaml"), 0, f"loro_{k}", m, round(v[m], 5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
