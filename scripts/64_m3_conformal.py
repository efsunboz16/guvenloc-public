"""Faz 4 – Modül 3 split conformal: H3 kuru denemeleri (bölge kayması), `configs/h3.yaml`.

  python scripts/64_m3_conformal.py            # dry_runs (05→11, 11→05, 05+11→04) + calib içi tam uyum
  python scripts/64_m3_conformal.py --final    # Faz 6: 05+11 → test (02, 03, 06), tek sefer (guvenloc/final_guard)

Satır 6 = satır 5a (h2_v3 skoru S, M1-C en olası dönme, hacim tepesi, σ̂ = spread_m) + conformal (τ, q̂).
04 için S, 04 dışarıda bırakılarak yeniden eğitilir; dönme M1-C birleşiminin 04 tahmininden (04 M1-C eğitiminde yok).
→ results/faz4/m3/h3_dry.md / .json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import m3_conformal as C
from guvenloc import stats as ST
from guvenloc.metrics import log_run


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S61 = _load("m2s61", "scripts/61_m2_score.py")
OUT = Path("results/faz4/m3")
TEST = {"02", "03", "06"}
ROTS = (0, 90, 180, 270)


def fit_S(tr: pd.DataFrame, h2: dict):
    sm = h2["score_model"]
    tcol = {"peak": "ok_m2", "shared": "ok_ransac"}[sm.get("target_label", "peak")]
    return S61.fit_frame_score(tr, sm["features"], tcol, float(sm["C"]))


def frame_rows(df: pd.DataFrame, rot: pd.Series) -> pd.DataFrame:
    """(çift, dönme) satırlarından her çift için M1-C'nin seçtiği dönme."""
    return df.set_index(["pair_id", "rot"]).loc[list(zip(rot.index, rot.to_numpy(), strict=True))].reset_index()


def m1_rot_04(model: str, pairs_all: pd.DataFrame) -> pd.Series:
    R56 = _load("m1c56", "scripts/56_m1c_roma.py")
    p = pairs_all[pairs_all.region == "04"].sort_values("pair_id").reset_index(drop=True)
    tiles = R56.tiles_for(p, Path("data/m1/val04_pairs_513.npy"))
    probs, _ = R56.m1_rot_probs(model, p, tiles)
    return pd.Series([ROTS[i] for i in probs.argmax(1)], index=p.pair_id)


def variants(d: pd.DataFrame, floor: float) -> dict:
    """satır → (skor, hata, σ̂ kalibrasyonda, zor dilim ölçütü)."""
    sig = np.maximum(d.spread_m.fillna(50.0).to_numpy(float), floor)
    err_v = np.where(d.is_pos, d.err_m.fillna(np.inf), np.nan)
    err_r = d.err_ransac.to_numpy(float)
    one = np.ones(len(d))
    scores = np.where(C.volume_usable(d.x, d.y, d.theta, d.mass) & np.isfinite(d.S), d.S, -np.inf)
    return {"6": (scores, err_v, sig, sig, None),
            "6-std": (scores, err_v, one, sig, None),
            "6-M": (scores, err_v, sig, sig, 4),
            "6-inl": (d.n_inliers.to_numpy(float), err_r, sig, sig, None)}


def cp(k, n):
    return list(ST.clopper_pearson(int(k), int(n))) if n else [np.nan, np.nan]


def run_pair(fit_d: pd.DataFrame, ev_d: pd.DataFrame, h3: dict) -> dict:
    fl = float(h3["system"]["sigma_floor_m"])
    a, b = float(h3["alpha"]), float(h3["beta"])
    vf, ve = variants(fit_d, fl), variants(ev_d, fl)
    pf, pe = fit_d.is_pos.to_numpy(), ev_d.is_pos.to_numpy()
    out = {}
    for row, (s, e, sg, _hb, mb) in vf.items():
        cal = C.fit(s[~pf], s[pf], e[pf], sg[pf], a, b, mondrian_bins=mb)
        s2, e2, sg2, hb2, _ = ve[row]
        r = C.evaluate(cal, s2, pe, e2, sg2, hard_by=hb2)
        r.update({"tau": cal.tau, "q": C.q_to_json(cal.q), "edges": cal.edges.tolist(),
                  "far_neg_cp": cp(r["k_neg_acc"], r["n_neg"]), "coverage_cp": cp(r["k_cov"], r["n_pos_acc"]),
                  "coverage_hard_cp": cp(r["k_cov_hard"], r["n_hard"])})
        acc = cal.accept(s2, sg2)
        r["terrain"] = {t: {"far_neg": float(acc[(~pe) & m].mean()) if ((~pe) & m).sum() else np.nan,
                            "coverage": float((e2 <= cal.radius(sg2))[acc & pe & m].mean())
                            if (acc & pe & m).sum() else np.nan, "n_pos_acc": int((acc & pe & m).sum())}
                        for t in sorted(ev_d.terrain.unique()) for m in [(ev_d.terrain == t).to_numpy()]}
        out[row] = r
    return out


def eval_fixed(cal: C.Calibration, ev_d: pd.DataFrame, row: str, floor: float, tau_row=None) -> dict:
    """Sabit (ön-kayıtlı) kalibrasyonla satır değerlendirmesi — run_pair'in iç döngüsünün kalibrasyonsuz karşılığı.
    tau_row: satır başına τ (6-tuzak: her bölge kendi tuzak τ'su)."""
    s, e, sg, hb, _ = variants(ev_d, floor)[row]
    pe = ev_d.is_pos.to_numpy()
    if tau_row is not None:
        cal = C.Calibration(tau=0.0, q=cal.q, edges=cal.edges)
        s = np.where(np.isfinite(s) & (s > tau_row), 1.0, -1.0)            # kabul ⇔ S > τ_bölge (τ = 0'a eşlenir)
    r = C.evaluate(cal, s, pe, e, sg, hard_by=hb)
    r.update({"far_neg_cp": cp(r["k_neg_acc"], r["n_neg"]), "coverage_cp": cp(r["k_cov"], r["n_pos_acc"]),
              "coverage_hard_cp": cp(r["k_cov_hard"], r["n_hard"])})
    acc = cal.accept(s, sg)
    r["terrain"] = {t: {"far_neg": float(acc[(~pe) & m].mean()) if ((~pe) & m).sum() else np.nan,
                        "coverage": float((e <= cal.radius(sg))[acc & pe & m].mean())
                        if (acc & pe & m).sum() else np.nan, "n_pos_acc": int((acc & pe & m).sum())}
                    for t in sorted(ev_d.terrain.unique()) for m in [(ev_d.terrain == t).to_numpy()]}
    return r


def final_v2(h3: dict, h2: dict, rehearse: bool = False) -> int:
    """H3 v2 (Faz 8, F8-6): ön-kayıtlı parametreler (results/faz8/params_v2, 82) test bölgelerinde; kalibrasyon YOK.
    6-tuzak: her test bölgesinin τ'su kendi tuzak çiftlerinden (83 hazırlığı; etiketsiz), n < 50 → ana τ.
    rehearse: aynı kod calib'de (dönmeler 88, tuzaklar trap_v1), koruyucusuz → results/faz8/rehearsal."""
    from guvenloc import final_guard
    if not rehearse:
        final_guard.check("64_h3", "v2")
    out = Path("results/faz8/rehearsal" if rehearse else "results/faz8/final")
    out.mkdir(parents=True, exist_ok=True)
    split = "calib" if rehearse else "test"
    P = json.loads(Path(h3["calibration"]["params"]).read_text(encoding="utf-8"))
    pairs_all = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    pairs = pairs_all.set_index("pair_id")
    feats, model = h2["score_model"]["features"], h3["system"]["m1_model"]
    tr, te = S61.load_split("train", pairs), S61.load_split(split, pairs)
    sm = fit_S(tr, h2)
    assert np.allclose(sm["w"], P["score_model"]["w"]), "S modeli ön-kayıttakiyle aynı değil"
    te["S"] = S61.score_frame(sm, te, feats)
    dec = pd.read_csv(out / f"roma_row4_decisions_{model}_{split}.csv")
    te_f = frame_rows(te, dec[dec.row == "4a"].set_index("pair_id").rot).join(pairs[["terrain", "agl_m"]], on="pair_id")
    floor = float(P["sigma_floor_m"])
    cals = {"6": C.Calibration.from_params(P)} | {k: C.Calibration.from_params(v) for k, v in P["secondary_rows"].items()
                                                   if k != "6-tuzak"}
    # 6-tuzak: test (ya da prova) tuzakları, dönme = M1-C en olası (tuzak karosunda)
    tp = pd.read_csv("data/pairs/trap_v1_test.csv" if not rehearse else "data/pairs/trap_v1.csv",
                     dtype={"region": str, "tile_region": str})
    tp = tp[tp.split == split].set_index("pair_id")
    tt = S61.load_split(split, tp, tag="trap_v1")
    tt = tt[tt.pair_id.isin(tp.index)]
    tt["S"] = S61.score_frame(sm, tt, feats)
    src = "results/faz8/m1cv_probs.csv" if rehearse else "results/faz8/prep/m1_probs_test_v2.csv"
    pr = pd.read_csv(src, dtype={"region": str})
    pr = pr[(pr.kind == "trap") & pr.pair_id.isin(tt.pair_id)]
    trot = pd.Series(np.array(ROTS)[pr[["p0", "p90", "p180", "p270"]].to_numpy().argmax(1)], index=pr.pair_id.to_numpy())
    tf = frame_rows(tt, trot)
    trap_tau = {}
    for r in sorted(te_f.region.unique()):
        s = variants(tf[tf.region == r], floor)["6"][0] if (tf.region == r).any() else np.array([])
        trap_tau[r] = (C.reject_threshold(s, float(h3["alpha"])), len(s), "tuzak") if len(s) >= 50 else \
            (cals["6"].tau, len(s), "ana τ (tuzak < 50)")
    cal_t = C.Calibration(tau=cals["6"].tau, q=C.q_from_json(P["secondary_rows"]["6-tuzak"]["q"]))

    def block(ev):
        res = {row: eval_fixed(c, ev, row if row != "6-tuzak" else "6", floor) for row, c in cals.items()}
        res["6-tuzak"] = eval_fixed(cal_t, ev, "6", floor, ev.region.map({k: v[0] for k, v in trap_tau.items()}).to_numpy())
        for row, c in cals.items():
            res[row]["tau"], res[row]["q"] = c.tau, C.q_to_json(c.q)
        res["6-tuzak"]["tau"] = {k: float(v[0]) for k, v in trap_tau.items()}
        return res

    res = {"test": block(te_f)}
    for r in sorted(te_f.region.unique()):
        res[r] = block(te_f[te_f.region == r])
    crit = h3["criteria"]
    v = res["test"][h3["rows"]["main"]]
    h3res = {"far_neg": v["far_neg"], "coverage": v["coverage"], "coverage_hard": v["coverage_hard"],
             "i": v["far_neg"] <= crit["far_neg_max"], "ii": v["coverage"] >= crit["coverage_min"],
             "iii": v["coverage_hard"] >= crit["coverage_hard_min"]}
    h3res["H3"] = bool(h3res["i"] and h3res["ii"] and h3res["iii"])
    lines = [f"# Faz 8 ikinci değerlendirme — H3 {'PROVA (calib)' if rehearse else 'TEST (02, 03, 06)'}, `{h3['version']}`",
             "", (f"Ön-kayıtlı parametreler (`{h3['calibration']['params']}`; τ = {cals['6'].tau:.4f}, q̂ = "
                  f"{cals['6'].q[0]:.3f}); kalibrasyon yeniden yapılmadı. 6-tuzak τ'ları: " + ", ".join(
                      f"{k} {x[0]:.3f} ({x[2]}, n {x[1]})" for k, x in trap_tau.items()) + ". Tek sefer."), ""]
    for key, rows in res.items():
        lines += [f"## {key}", "", ("| satır | FAR-neg [GA] | kabul (poz.) | kapsama [GA] | zor çeyrek [GA] | "
                  "yarıçap medyan / ort. | ölçütler |"), "|---|---|---|---|---|---|---|"]
        for row, x in rows.items():
            ok = (x["far_neg"] <= crit["far_neg_max"], x["coverage"] >= crit["coverage_min"],
                  x["coverage_hard"] >= crit["coverage_hard_min"])
            lines.append(f"| {row} | {x['far_neg']:.3f} [{x['far_neg_cp'][0]:.3f}, {x['far_neg_cp'][1]:.3f}] | "
                         f"{x['accept_pos']:.3f} | {x['coverage']:.3f} [{x['coverage_cp'][0]:.3f}, "
                         f"{x['coverage_cp'][1]:.3f}] (n {x['n_pos_acc']}) | {x['coverage_hard']:.3f} "
                         f"[{x['coverage_hard_cp'][0]:.3f}, {x['coverage_hard_cp'][1]:.3f}] | "
                         f"{x['radius_median_m']:.0f} / {x['radius_mean_m']:.0f} m | "
                         + " ".join("✓" if o else "✗" for o in ok) + " |")
        lines += ["", "Arazi (satır 6): " + "; ".join(
            f"{t}: FAR-neg {x['far_neg']:.3f}, kapsama {x['coverage']:.3f} (n {x['n_pos_acc']})"
            for t, x in rows["6"]["terrain"].items()), ""]
    lines.append(f"**H3 {'sağlandı' if h3res['H3'] else 'sağlanmadı'}** (satır {h3['rows']['main']}): "
                 f"(i) FAR-neg {h3res['far_neg']:.3f} ≤ {crit['far_neg_max']} {'✓' if h3res['i'] else '✗'}; "
                 f"(ii) kapsama {h3res['coverage']:.3f} ≥ {crit['coverage_min']} {'✓' if h3res['ii'] else '✗'}; "
                 f"(iii) zor çeyrek {h3res['coverage_hard']:.3f} ≥ {crit['coverage_hard_min']} "
                 f"{'✓' if h3res['iii'] else '✗'}.")
    tag = "calib" if rehearse else "test"
    (out / f"h3_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"h3_{tag}.json").write_text(json.dumps({"results": res, "h3": h3res,
                                                    "trap_tau": {k: list(v) for k, v in trap_tau.items()}},
                                                   indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(lines))
    if not rehearse:
        for m in ("far_neg", "coverage", "coverage_hard"):
            log_run("64_m3_conformal.py", Path("configs/h3_v2.yaml"), 0, "test", f"row6_{m}", round(h3res[m], 5))
        final_guard.done("64_h3", "v2")
    return 0


def final(h3: dict, h2: dict, rehearse: bool = False) -> int:
    """H3 TEST: kalibrasyon 05+11 (calib, 4a dönmesi) → değerlendirme 02+03+06 (test, M1-C 4a dönmesi, Faz 6 56 kararı)."""
    from guvenloc import final_guard
    if not rehearse:
        final_guard.check("64_h3")
    out = Path("results/faz6/rehearsal" if rehearse else "results/faz6/final")
    pairs_all = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    pairs = pairs_all.set_index("pair_id")
    feats, model = h2["score_model"]["features"], h3["system"]["m1_model"]
    tr, ca, te = (S61.load_split(s, pairs) for s in ("train", "calib", "calib" if rehearse else "test"))
    sm = fit_S(tr, h2)
    ca["S"] = S61.score_frame(sm, ca, feats)
    te["S"] = S61.score_frame(sm, te, feats)
    dec_c = pd.read_csv(S61.M1_DECISIONS.format(model=model))
    dec_t = pd.read_csv(S61.M1_DECISIONS.format(model=model) if rehearse
                        else out / f"roma_row4_decisions_{model}_test.csv")
    ca_f = frame_rows(ca, dec_c[dec_c.row == "4a"].set_index("pair_id").rot)
    te_f = frame_rows(te, dec_t[dec_t.row == "4a"].set_index("pair_id").rot)
    ca_f = ca_f[ca_f.region.isin(h3["calibration_regions"])].join(pairs[["terrain", "agl_m"]], on="pair_id")
    te_f = te_f.join(pairs[["terrain", "agl_m"]], on="pair_id")
    res = {"05+11 → test": run_pair(ca_f, te_f, h3)}
    for r in sorted(te_f.region.unique()):
        res[f"05+11 → {r}"] = run_pair(ca_f, te_f[te_f.region == r], h3)
    crit = h3["criteria"]
    v = res["05+11 → test"][h3["rows"]["main"]]
    h3res = {"far_neg": v["far_neg"], "coverage": v["coverage"], "coverage_hard": v["coverage_hard"],
             "i": v["far_neg"] <= crit["far_neg_max"], "ii": v["coverage"] >= crit["coverage_min"],
             "iii": v["coverage_hard"] >= crit["coverage_hard_min"]}
    h3res["H3"] = bool(h3res["i"] and h3res["ii"] and h3res["iii"])
    lines = [f"# Faz 6 — H3 {'PROVA (calib)' if rehearse else 'TEST (02, 03, 06)'}, `configs/h3.yaml` {h3['version']}", "",
             f"Kalibrasyon 05+11 (calib), değerlendirme test; α = {h3['alpha']}, β = {h3['beta']}. Tek sefer.", ""]
    for key, rows in res.items():
        lines += [f"## {key}", "", ("| satır | FAR-neg [GA] | kabul (poz.) | kapsama [GA] | zor çeyrek [GA] | "
                  "yarıçap medyan / ort. | ölçütler |"), "|---|---|---|---|---|---|---|"]
        for row, x in rows.items():
            ok = (x["far_neg"] <= crit["far_neg_max"], x["coverage"] >= crit["coverage_min"],
                  x["coverage_hard"] >= crit["coverage_hard_min"])
            lines.append(f"| {row} | {x['far_neg']:.3f} [{x['far_neg_cp'][0]:.3f}, {x['far_neg_cp'][1]:.3f}] | "
                         f"{x['accept_pos']:.3f} | {x['coverage']:.3f} [{x['coverage_cp'][0]:.3f}, "
                         f"{x['coverage_cp'][1]:.3f}] (n {x['n_pos_acc']}) | {x['coverage_hard']:.3f} "
                         f"[{x['coverage_hard_cp'][0]:.3f}, {x['coverage_hard_cp'][1]:.3f}] | "
                         f"{x['radius_median_m']:.0f} / {x['radius_mean_m']:.0f} m | "
                         + " ".join("✓" if o else "✗" for o in ok) + " |")
        lines += ["", "Arazi (satır 6): " + "; ".join(
            f"{t}: FAR-neg {x['far_neg']:.3f}, kapsama {x['coverage']:.3f} (n {x['n_pos_acc']})"
            for t, x in rows["6"]["terrain"].items()), ""]
    lines.append(f"**H3 {'sağlandı' if h3res['H3'] else 'sağlanmadı'}** (satır {h3['rows']['main']}): "
                 f"(i) FAR-neg {h3res['far_neg']:.3f} ≤ {crit['far_neg_max']} {'✓' if h3res['i'] else '✗'}; "
                 f"(ii) kapsama {h3res['coverage']:.3f} ≥ {crit['coverage_min']} {'✓' if h3res['ii'] else '✗'}; "
                 f"(iii) zor çeyrek {h3res['coverage_hard']:.3f} ≥ {crit['coverage_hard_min']} "
                 f"{'✓' if h3res['iii'] else '✗'}.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "h3_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "h3_test.json").write_text(json.dumps({"results": res, "h3": h3res}, indent=2, ensure_ascii=False,
                                                 default=float), encoding="utf-8")
    print("\n".join(lines))
    if not rehearse:
        for m in ("far_neg", "coverage", "coverage_hard"):
            log_run("64_m3_conformal.py", Path("configs/h3.yaml"), 0, "test", f"row6_{m}", round(h3res[m], 5))
        final_guard.done("64_h3")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    h3 = yaml.safe_load(Path("configs/h3.yaml").read_text(encoding="utf-8"))
    h2 = yaml.safe_load(Path("configs/h2.yaml").read_text(encoding="utf-8"))
    if "--v2" in sys.argv:                      # Faz 8 ikinci değerlendirmesi (F8-6)
        h3v2 = yaml.safe_load(Path("configs/h3_v2.yaml").read_text(encoding="utf-8"))
        h2v4 = yaml.safe_load(Path("configs/h2_v4.yaml").read_text(encoding="utf-8"))
        if not ("--final" in sys.argv or "--rehearse" in sys.argv):
            sys.exit("--v2 yalnız --final ya da --rehearse ile")
        return final_v2(h3v2, h2v4, rehearse="--rehearse" in sys.argv)
    if "--final" in sys.argv or "--rehearse" in sys.argv:
        return final(h3, h2, rehearse="--rehearse" in sys.argv)
    for dr in h3["dry_runs"]:
        if TEST & set(dr["fit"] + dr["eval"]):
            sys.exit("test bölgeleri Faz 6'da (h3.yaml)")
    pairs_all = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    pairs = pairs_all.set_index("pair_id")
    feats = h2["score_model"]["features"]
    model = h3["system"]["m1_model"]

    tr, ca = S61.load_split("train", pairs), S61.load_split("calib", pairs)
    ca["S"] = S61.score_frame(fit_S(tr, h2), ca, feats)
    dec = pd.read_csv(S61.M1_DECISIONS.format(model=model))
    ca_f = frame_rows(ca, dec[dec.row == "4a"].set_index("pair_id").rot)
    v04 = tr[tr.region == "04"].copy()
    v04["S"] = S61.score_frame(fit_S(tr[tr.region != "04"], h2), v04, feats)
    rot04 = m1_rot_04(model, pairs_all)
    v04_f = frame_rows(v04, rot04)
    data = pd.concat([ca_f, v04_f], ignore_index=True)
    data = data.join(pairs[["terrain", "agl_m"]], on="pair_id")

    res = {}
    for dr in h3["dry_runs"] + [{"fit": ["05", "11"], "eval": ["05", "11"]}]:
        key = "+".join(dr["fit"]) + " → " + "+".join(dr["eval"])
        f, e = data[data.region.isin(dr["fit"])], data[data.region.isin(dr["eval"])]
        res[key] = run_pair(f, e, h3)
        print(f"{key}: " + ", ".join(f"{r} FAR-neg {v['far_neg']:.3f} kapsama {v['coverage']:.3f} "
                                     f"zor {v['coverage_hard']:.3f} yarıçap {v['radius_median_m']:.0f} m"
                                     for r, v in res[key].items()))
    crit = h3["criteria"]
    lines = ["# Faz 4 — H3 kuru denemeleri (bölge kayması; test değil), `configs/h3.yaml`", "",
             (f"Satır 6 = 5a (h2_v3 S, M1-C birleşimi 4a dönmesi, hacim tepesi, σ̂ = spread_m ≥ "
             f"{h3['system']['sigma_floor_m']} m) + split conformal; α = {h3['alpha']}, β = {h3['beta']}. "
             "Kapsama kabul koşullu (pozitif ∧ kabul). Zor çeyrek: kabul edilmiş pozitiflerde σ̂'nin en büyük %25'i. "
             "GA: Clopper–Pearson %95. Son blok (05+11 → 05+11) örneklem içi, yalnız denetim."), ""]
    for key, rows in res.items():
        lines += [f"## {key}", "", ("| satır | FAR-neg [GA] | kabul (poz.) | kapsama [GA] | zor çeyrek [GA] | "
                  "yarıçap medyan / ort. | q̂ | H3 ölçütleri |"), "|---|---|---|---|---|---|---|---|"]
        for row, v in rows.items():
            ok = (v["far_neg"] <= crit["far_neg_max"], v["coverage"] >= crit["coverage_min"],
                  v["coverage_hard"] >= crit["coverage_hard_min"])
            lines.append(f"| {row} | {v['far_neg']:.3f} [{v['far_neg_cp'][0]:.3f}, {v['far_neg_cp'][1]:.3f}] | "
                         f"{v['accept_pos']:.3f} | {v['coverage']:.3f} [{v['coverage_cp'][0]:.3f}, "
                         f"{v['coverage_cp'][1]:.3f}] (n {v['n_pos_acc']}) | {v['coverage_hard']:.3f} "
                         f"[{v['coverage_hard_cp'][0]:.3f}, {v['coverage_hard_cp'][1]:.3f}] | "
                         f"{v['radius_median_m']:.0f} / {v['radius_mean_m']:.0f} m | "
                         + "/".join(f"{q:.2f}" for q in v["q"]) + " | " + " ".join("✓" if o else "✗" for o in ok) + " |")
        lines.append("")
        lines.append("Arazi (satır 6): " + "; ".join(f"{t}: FAR-neg {x['far_neg']:.3f}, kapsama {x['coverage']:.3f} "
                                                     f"(n {x['n_pos_acc']})" for t, x in rows["6"]["terrain"].items()))
        lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h3_dry.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "h3_dry.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(lines))
    for key, rows in res.items():
        for m in ("far_neg", "coverage", "coverage_hard"):
            log_run("64_m3_conformal.py", Path("configs/h3.yaml"), 0, key, f"row6_{m}", round(rows["6"][m], 5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
