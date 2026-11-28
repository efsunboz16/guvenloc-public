"""Faz 8 F8-4 (3. adım) – 4e'nin q eşiği 7 geliştirme bölgesinde ve H1'in grup LORO ölçümleri. Test okunmaz.

  python scripts/89_h1_dev.py      # → results/faz8/q_sel_dev7.json, results/faz8/h1_loro.json, docs/sonuclar/faz8/h1_loro.md

Olasılıklar: results/faz8/m1cv_probs.csv (88; her bölge onu görmemiş kat modeliyle, TTA). Politika 56.policy_4e,
eşikler 56.train_taus (eğitim negatifleri, Faz 6 ile aynı). q kuralı F2-10 ile aynı: pozitif kare başına çağrı ≤ 1,45
olanlar arasında başarı@25 en büyük (eşitlikte az çağrı), ızgara 56.Q_GRID; yalnız bölge kümesi val 04 yerine 7 bölge.
LORO (iç içe): kat g için q, g dışındaki katlarda seçilir, g'de ölçülür: (i) medyan yön hatası (pozitif, 0°),
(ii) çağrı/pozitif kare, (iii) başarı@25 farkı (4e − satır 2). Son sistem q'su: 7 bölgenin hepsinden (ön-kayda girer).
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
from guvenloc.metrics import log_run


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R56 = _load("m1c56", "scripts/56_m1c_roma.py")
TEST = {"02", "03", "06"}
GROUPS = [["01"], ["04"], ["05"], ["08", "09"], ["10"], ["11"]]
OUT, DOC = Path("results/faz8"), Path("docs/sonuclar/faz8")
ROTS = R56.ROTS


def table() -> tuple[pd.DataFrame, dict]:
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    pairs = pairs[pairs.split.isin(["train", "calib"])].set_index("pair_id")
    feats = pd.concat([pd.read_csv(f"results/faz1/baselines/feats_v1_{s}_px5.csv") for s in ("train", "calib")])
    feats = feats[feats.pair_id.isin(pairs.index)]
    pr = pd.read_csv("results/faz8/m1cv_probs.csv", dtype={"region": str})
    pr = pr[pr.kind == "pairs"].set_index("pair_id")
    assert not TEST & set(pr.region) and set(pr.index) == set(pairs.index)
    lab = pd.read_csv("data/m1/labels_v2.csv", dtype={"region": str})
    lab = lab.set_index(lab.region + "_" + lab.num.astype(int).map("{:04d}".format)).phi_corr
    fg = {pid: g.set_index("rot") for pid, g in feats.groupby("pair_id")}
    rows = []
    for pid, m in pairs.iterrows():
        g = fg[pid]
        p = pr.loc[pid, ["p0", "p90", "p180", "p270"]].to_numpy(float)
        mpp = m.tile_size_m / m.tile_px
        err = {r: (np.hypot(g.loc[r].cx - m.gt_x, g.loc[r].cy - m.gt_y) * mpp
                   if m.label == "pos" and g.loc[r].valid and g.loc[r].n_inliers > 0 else np.inf) for r in ROTS}
        stem = pid.rsplit("_", 1)[0]
        he = (abs((pr.loc[pid, "phi_hat"] - lab[stem] + 180) % 360 - 180) if m.label == "pos" else np.nan)
        rows.append({"pair_id": pid, "region": m.region, "is_pos": m.label == "pos", "probs": p,
                     "inl": g.n_inliers.to_dict(), "err": err, "heading_err": he,
                     "block": f"{m.region}_{int(pid.split('_')[1]) // 50}"})
    return pd.DataFrame(rows), R56.tau_k(R56.train_taus(*taus_args()))


def taus_args() -> tuple[float, int]:
    sel = yaml.safe_load(Path("configs/baselines.yaml").read_text(encoding="utf-8"))
    return float(sel["alpha_far_neg"]), int({int(k): v for k, v in sel["tau_inliers"].items()}[2])


def run_q(t: pd.DataFrame, q: float, tk: dict) -> pd.DataFrame:
    out = []
    for x in t.itertuples():
        j = np.argsort(-x.probs, kind="stable")
        r, c, acc = R56.policy_4e([ROTS[i] for i in j], x.probs[j], x.inl, q, tk)
        out.append((c, acc, acc and x.err[r] <= 25))
    return pd.DataFrame(out, columns=["calls", "accept", "ok25"], index=t.index)


def summarize(t: pd.DataFrame, res: pd.DataFrame) -> dict:
    p = t.is_pos.to_numpy()
    return {"success@25": float(res.ok25[p].mean()), "calls_pos": float(res.calls[p].mean()),
            "calls_neg": float(res.calls[~p].mean()), "far_neg": float(res.accept[~p].mean()), "n_pos": int(p.sum())}


def select(t: pd.DataFrame, grid: dict, calls_max: float) -> dict:
    stats = [{"q": q} | summarize(t, r.loc[t.index]) for q, r in grid.items()]
    feas = [s for s in stats if s["calls_pos"] <= calls_max]
    return max(feas, key=lambda s: (s["success@25"], -s["calls_pos"]))


def row2(t: pd.DataFrame, tau2: int) -> pd.Series:
    """Satır 2 (4 yön + en çok inlier, eşik τ₂): pozitiflerde başarı@25."""
    def ok(x):
        r = max(ROTS, key=lambda k: x.inl[k])
        return x.inl[r] >= tau2 and x.err[r] <= 25
    return pd.Series([ok(x) for x in t.itertuples()], index=t.index)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    h1 = yaml.safe_load(Path("configs/h1.yaml").read_text(encoding="utf-8"))
    calls_max = float(h1["q_selection"]["calls_max"])
    crit = h1["criteria"]
    t, tk = table()
    grid = {q: run_q(t, q, tk) for q in R56.Q_GRID}
    ok2 = row2(t, taus_args()[1])
    sel_all = select(t, grid, calls_max)
    folds = {}
    for g in GROUPS:
        key = "+".join(g)
        inn, out = t[~t.region.isin(g)], t[t.region.isin(g)]
        s = select(inn, grid, calls_max)
        r = grid[s["q"]].loc[out.index]
        v = summarize(out, r)
        pos = out.is_pos.to_numpy()
        d = r.ok25[pos].to_numpy(float) - ok2.loc[out.index][pos].to_numpy(float)
        blocks = out.block[pos].to_numpy()
        ub = np.unique(blocks)
        rng = np.random.default_rng(0)
        boots = [d[np.isin(blocks, rng.choice(ub, len(ub)))].mean() for _ in range(int(h1["bootstrap"]["B"]))]
        folds[key] = v | {"q": s["q"], "heading_median": float(np.nanmedian(out.heading_err[pos])),
                          "heading_le10": float((out.heading_err[pos] <= 10).mean()),
                          "row2_success@25": float(ok2.loc[out.index][pos].mean()), "diff": float(d.mean()),
                          "diff_ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}
        print(f"kat {key}: q {s['q']}, yön medyan {folds[key]['heading_median']:.1f}°, çağrı/poz {v['calls_pos']:.2f}, "
              f"başarı@25 {v['success@25']:.3f} (satır 2: {folds[key]['row2_success@25']:.3f})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    (OUT / "q_sel_dev7.json").write_text(json.dumps(
        {"rule": "F2-10 kuralı, 7 geliştirme bölgesi, çapraz uydurmalı olasılıklar (F8-4)", "calls_max": calls_max,
         "tau_k": tk, "selected": sel_all,
         "grid": [{"q": q} | summarize(t, r) for q, r in grid.items()]}, indent=2, default=float), encoding="utf-8")
    (OUT / "h1_loro.json").write_text(json.dumps(folds, indent=2, default=float), encoding="utf-8")
    L = ["# Faz 8 — H1 grup LORO (4e, çapraz uydurmalı M1-C; geliştirme, test değil)", "",
         (f"q her katta diğer katlarda F2-10 kuralıyla seçildi (çağrı/poz ≤ {calls_max}). Son sistem q'su 7 bölgeden: "
          f"**{sel_all['q']}** (başarı@25 {sel_all['success@25']:.3f}, çağrı/poz {sel_all['calls_pos']:.2f}). "
          f"Ölçütler: (i) yön medyanı ≤ {crit['heading_median_deg_max']}°, (ii) çağrı/poz ≤ "
          f"{crit['calls_per_pos_frame_max']}, (iii) fark GA alt sınırı > −{crit['noninferiority_margin']}."), "",
         "| dışarıda | q | yön medyan (≤ 10° oranı) | çağrı/poz | başarı@25 4e / satır 2 | fark [GA] | FAR-neg | (i)(ii)(iii) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in folds.items():
        ok = (v["heading_median"] <= crit["heading_median_deg_max"], v["calls_pos"] <= crit["calls_per_pos_frame_max"],
              v["diff_ci"][0] > -crit["noninferiority_margin"])
        L.append(f"| {k} | {v['q']} | {v['heading_median']:.1f}° ({v['heading_le10']:.2f}) | {v['calls_pos']:.2f} | "
                 f"{v['success@25']:.3f} / {v['row2_success@25']:.3f} | {v['diff']:+.3f} [{v['diff_ci'][0]:+.3f}, "
                 f"{v['diff_ci'][1]:+.3f}] | {v['far_neg']:.3f} | " + " ".join("✓" if o else "✗" for o in ok) + " |")
    (DOC / "h1_loro.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    log_run("89_h1_dev.py", Path("configs/h1.yaml"), 0, "dev7", "q_selected", sel_all["q"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
