"""Faz 3B–3C – ret skoru S (lojistik, eğitim) ve H2 kuru denemesi (calib), `configs/h2.yaml`.

  python scripts/61_m2_score.py                   # calib; M1-C dönmeleri v0.1 modelinden (F2-9)

Satırlar (aynı RoMa çağrıları):
  4a   M1-C en olası dönme; konum RANSAC, skor inlier, τ = 709 (eğitim FAR-neg ≤ 0,05; Faz 2 ile aynı)
  5a   aynı dosya; konum hacim tepesi, skor S, τ_S calib'de başarı@25(4a)'ya eşlenir (h2.yaml)
  5a-x tek metrik skorlar (destek, ρ, H) — ablasyon alt satırı, aynı eşik eşleme
  2    4 dönme, en çok inlier, τ = 1.462 (Faz 1)      |  2v  4 dönme, en yüksek S, τ eşlenir (ikincil)
Doğru = pozitif ∧ hata ≤ 25 m (kendi konumuyla); yanlış kabul = kabul ∧ ¬doğru, tüm çiftler üzerinden.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guvenloc import metrics as M
from guvenloc import stats as S
from guvenloc.m2_score import feature_vector, training_entropy_fill
from guvenloc.metrics import log_run

OUT = Path("results/faz3/m2")
BLOCK = 50
TAU_4A = 709.0      # Faz 2 satır 4a eşiği: eğitim negatifleri, 4 dönme havuzu, FAR-neg ≤ 0,05 (56_m1c_roma.py)
M1_DECISIONS = "results/faz2/m1/roma_row4_decisions_{model}_calib.csv"   # model: configs/h2.yaml m1_model


def load_split(split: str, pairs: pd.DataFrame, tag: str = "v1") -> pd.DataFrame:
    """Hacim metrikleri + RANSAC öznitelikleri + etiketler; (çift, dönme) satırları. tag: v1 | decoy_v1."""
    v = pd.read_csv(OUT / f"vol_feats_{tag}_{split}.csv")
    r = pd.read_csv(f"results/faz1/baselines/feats_{tag}_{split}_px5.csv")[["pair_id", "rot", "n_inliers", "cx", "cy", "valid"]]
    d = v.merge(r, on=["pair_id", "rot"]).join(pairs[["label", "gt_x", "gt_y", "tile_size_m", "tile_px", "region"]],
                                                on="pair_id")
    d["is_pos"] = d.label == "pos"
    d["ok_m2"] = M.good_label(d.is_pos, d.err_m)
    mpp = d.tile_size_m / d.tile_px
    e_r = np.where(d.valid & (d.n_inliers > 0), np.hypot(d.cx - d.gt_x, d.cy - d.gt_y) * mpp, np.inf)
    d["err_ransac"] = np.where(d.is_pos, e_r, np.nan)
    d["ok_ransac"] = M.good_label(d.is_pos, d.err_ransac)
    d["block"] = d.region + "_" + (d.pair_id.str.split("_").str[1].astype(int) // BLOCK).astype(str)
    return d


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float, iters: int = 50):
    """L2 lojistik (sklearn kuralı: ½‖w‖² + C Σ logloss; kesişim cezasız), Newton–IRLS."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    reg = np.r_[0.0, np.ones(Z.shape[1] - 1)] / C
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + reg * w
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg)
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"w": w, "mu": mu, "sd": sd}


def predict(model, X):
    Z = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    return Z @ model["w"]                                        # logit (sıralama için yeterli)


def fit_frame_score(train: pd.DataFrame, names, target: str, C: float) -> dict:
    entropy_fill = training_entropy_fill(train.entropy_bits)
    X = feature_vector(train, names, entropy_fill)
    return fit_logistic(X, train[target].to_numpy(float), C) | {"entropy_fill": entropy_fill}


def score_frame(model: dict, frame: pd.DataFrame, names) -> np.ndarray:
    return predict(model, feature_vector(frame, names, model["entropy_fill"]))


def match_tau(score, correct, is_pos, target: float) -> float:
    """başarı@25 ≥ target olan en büyük eşik (calib)."""
    order = np.sort(np.unique(score))[::-1]
    pos = is_pos.sum()
    for t in order:
        if ((score >= t) & correct & is_pos).sum() / pos >= target:
            return float(t)
    return float(order[-1])


def row_stats(score, correct, is_pos, tau, blocks, B, seed) -> dict:
    acc = score >= tau
    fa = acc & ~correct
    d = {"tau": tau, "success@25": float((acc & correct)[is_pos].mean()), "false_accept": float(fa.mean()),
         "far_neg": float(acc[~is_pos].mean()), "far_loc": float((acc & ~correct)[is_pos].mean()),
         "auroc": M.auroc(score, correct), "accept_rate": float(acc.mean())}
    _, lo, hi = S.cluster_bootstrap_ci(lambda i: M.auroc(score[i], correct[i]), blocks, B=B, seed=seed)
    d["auroc_ci"] = [lo, hi]
    return d


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    v2 = "--v2" in sys.argv                       # Faz 8 ikinci değerlendirmesi (h2_v4, F8-6)
    version = "v2" if v2 else "v1"
    h2 = yaml.safe_load(Path("configs/h2_v4.yaml" if v2 else "configs/h2.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    sel = yaml.safe_load(Path("configs/baselines.yaml").read_text(encoding="utf-8"))
    B, seed = int(h2["bootstrap"]["B"]), int(base["seed"])
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str}).set_index("pair_id")
    feats = h2["score_model"]["features"]

    tr, ca = load_split("train", pairs), load_split("calib", pairs)
    tcol = {"peak": "ok_m2", "shared": "ok_ransac"}[h2["score_model"].get("target_label", "peak")]
    model = fit_frame_score(tr, feats, tcol, float(h2["score_model"]["C"]))
    tr["S"] = score_frame(model, tr, feats)
    ca["S"] = score_frame(model, ca, feats)
    singles = {n: (lambda df, n=n: feature_vector(df, [n], model["entropy_fill"])[:, 0]
                 * (-1 if n in ("rho", "entropy_bits") else 1))
               for n in h2["ablation_single"]}
    for n, f in singles.items():
        ca[f"S_{n}"] = f(ca)
    print(f"S eğitim AUROC (tüm dönmeler, örneklem içi): {M.auroc(tr.S, tr[tcol]):.3f}; "
          f"inlier eğitim AUROC: {M.auroc(tr.n_inliers, tr.ok_ransac):.3f}")

    def evaluate(ev, dec, fixed=None):
        """Satırlar 4a/5a/5a-x/2/2v; fixed = {satır: τ} (test: calib'de seçilen eşikler, h2.yaml)."""
        # 4a/5a: M1-C'nin en olası dönmesi (Faz 2, v0.1 modeli)
        rot_4a = dec[dec.row == "4a"].set_index("pair_id").rot
        a4 = ev.set_index(["pair_id", "rot"]).loc[list(zip(rot_4a.index, rot_4a.to_numpy(), strict=True))].reset_index()
        tau4 = TAU_4A
        blocks = a4.block.to_numpy()
        isp = a4.is_pos.to_numpy()
        res = {"4a": row_stats(a4.n_inliers.to_numpy(float), a4.ok_ransac.to_numpy(), isp, tau4, blocks, B, seed)}
        tgt = res["4a"]["success@25"]
        for key, col in [("5a", "S")] + [(f"5a-{n}", f"S_{n}") for n in singles]:
            sc = a4[col].to_numpy(float)
            tau_k = fixed[key] if fixed else match_tau(sc, a4.ok_ransac.to_numpy(), isp, tgt)
            res[key] = row_stats(sc, a4.ok_ransac.to_numpy(), isp, tau_k, blocks, B, seed)
        fa4 = (a4.n_inliers.to_numpy() >= tau4) & ~a4.ok_ransac.to_numpy()
        fa5 = (a4.S.to_numpy() >= res["5a"]["tau"]) & ~a4.ok_ransac.to_numpy()
        mc = S.mcnemar(~fa5, ~fa4)              # a_only: 5a yanlış kabul etmedi, 4a etti
        ok4 = ok5 = a4.ok_ransac.to_numpy()        # h2_v2: ortak etiket (F3-8)
        loc = {"4a_ransac": float(a4.ok_ransac[isp].mean()), "5a_peak": float(a4.ok_m2[isp].mean())}
        sc4, sc5 = a4.n_inliers.to_numpy(float), a4.S.to_numpy(float)
        dauc = S.cluster_bootstrap_ci(lambda i: M.auroc(sc5[i], ok5[i]) - M.auroc(sc4[i], ok4[i]), blocks, B=B, seed=seed)

        # 2 / 2v: 4 dönme
        g = ev.sort_values("pair_id")
        best_i = g.loc[g.groupby("pair_id").n_inliers.idxmax()]
        best_s = g.loc[g.groupby("pair_id").S.idxmax()]
        b2 = best_i.block.to_numpy()
        res["2"] = row_stats(best_i.n_inliers.to_numpy(float), best_i.ok_ransac.to_numpy(), best_i.is_pos.to_numpy(),
                             float(sel["tau_inliers"][2]), b2, B, seed)
        sc = best_s.S.to_numpy(float)
        ok2v, isp2v = best_s.ok_ransac.to_numpy(), best_s.is_pos.to_numpy()
        ceil2v = float(ok2v[isp2v].mean())
        tgt2 = min(res["2"]["success@25"], ceil2v)
        tau_2v = fixed["2v"] if fixed else match_tau(sc, ok2v, isp2v, tgt2)
        res["2v"] = row_stats(sc, ok2v, isp2v, tau_2v, best_s.block.to_numpy(), B, seed)
        res["2v"]["fallback"] = bool(tgt2 < res["2"]["success@25"])
        fa2 = (best_i.n_inliers.to_numpy() >= res["2"]["tau"]) & ~best_i.ok_ransac.to_numpy()
        fa2v = (sc >= res["2v"]["tau"]) & ~ok2v
        mc2 = S.mcnemar(~fa2v, ~fa2)

        crit = h2["criteria"]
        h2res = {"far_p": mc["p"], "far_5a_lower": res["5a"]["false_accept"] < res["4a"]["false_accept"],
                 "dauc": list(dauc)}
        h2res["i"] = bool(h2res["far_5a_lower"] and mc["p"] < crit["far_mcnemar_alpha"])
        h2res["ii"] = bool(dauc[1] > crit["auroc_diff_ci_low"])
        h2res["H2"] = h2res["i"] and h2res["ii"]

        return res, mc, mc2, loc, dauc, h2res, tgt

    if v2:                                        # calib dönmeleri: çapraz uydurmalı M1-C 4a (88; h2_v4)
        pr = pd.read_csv("results/faz8/m1cv_probs.csv", dtype={"region": str})
        pr = pr[(pr.kind == "pairs") & pr.pair_id.isin(ca.pair_id)]
        dec = pd.DataFrame({"row": "4a", "pair_id": pr.pair_id.to_numpy(),
                            "rot": np.array([0, 90, 180, 270])[pr[["p0", "p90", "p180", "p270"]].to_numpy().argmax(1)]})
    else:
        dec = pd.read_csv(M1_DECISIONS.format(model=h2.get("m1_model", "D2_olcek_rot90_s2")))
    res, mc, mc2, loc, dauc, h2res, tgt = evaluate(ca, dec)
    if v2:                                        # ön-kayıttaki eşiklerle (82) aynı mı
        pre = json.loads(Path("results/faz8/params_v2/h2_v4_taus.json").read_text(encoding="utf-8"))
        assert abs(res["5a"]["tau"] - pre["5a"]) < 1e-9 and abs(res["2v"]["tau"] - pre["2v"]) < 1e-9, \
            (res["5a"]["tau"], res["2v"]["tau"], pre)
    split = "calib"
    if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "test":
        from guvenloc import final_guard
        final_guard.check("61_h2", version)
        split, out_dir = "test", Path("results/faz8/final" if v2 else "results/faz6/final")
        te = load_split("test", pairs)
        te["S"] = score_frame(model, te, feats)
        for n, f in singles.items():
            te[f"S_{n}"] = f(te)
        dec_t = pd.read_csv(out_dir / f"roma_row4_decisions_{h2['m1_model']}_test.csv")
        fixed = {k: v["tau"] for k, v in res.items() if k.startswith("5a") or k == "2v"}
        res, mc, mc2, loc, dauc, h2res, tgt = evaluate(te, dec_t, fixed)
    else:
        out_dir = Path("results/faz8/rehearsal") if v2 else OUT
        out_dir.mkdir(parents=True, exist_ok=True)
    crit = h2["criteria"]

    names = {"4a": "M1-C 1 çağrı · RANSAC + inlier", "5a": "M1-C 1 çağrı · hacim + S",
             **{f"5a-{n}": f"  hacim, yalnız {n}" for n in singles},
             "2": "4 yön · RANSAC + inlier", "2v": "4 yön · hacim + S (en yüksek S)"}
    lines = [("# Faz 3 — H2 kuru denemesi (calib 05, 11)" if split == "calib" else
              f"# {'Faz 8 ikinci değerlendirme' if v2 else 'Faz 6'} — H2 TEST (02, 03, 06)") + f", `{h2['version']}`", "",
             (f"S: lojistik, eğitim {len(tr)} (çift, dönme); öznitelikler {feats}. Eşik eşleme: 5a/5a-x başarı@25'i "
             f"4a'ya ({tgt:.3f}), 2v satır 2'ye. Doğru = pozitif ∧ hata ≤ 25 m, hata ortak konumdan (RANSAC "
             f"merkezi, {h2['version']}); yanlış kabul = kabul ∧ ¬doğru."), "",
             (f"Konum (bilgi, pozitiflerde ≤ 25 m): RANSAC merkezi {loc['4a_ransac']:.3f}, hacim tepesi "
              f"{loc['5a_peak']:.3f}." + (" 2v hedefi tavana indirildi (fallback)." if res['2v']['fallback'] else "")), "",
             "| satır | yöntem | τ | başarı@25 | yanlış kabul (tüm) | FAR-neg | FAR-loc | AUROC [GA] |",
             "|---|---|---|---|---|---|---|---|"]
    for k, nm in names.items():
        d = res[k]
        lines.append(f"| {k} | {nm} | {d['tau']:.3g} | {d['success@25']:.3f} | {d['false_accept']:.3f} | "
                     f"{d['far_neg']:.3f} | {d['far_loc']:.3f} | {d['auroc']:.3f} [{d['auroc_ci'][0]:.3f}, "
                     f"{d['auroc_ci'][1]:.3f}] |")
    lines += ["", (f"Yanlış kabul McNemar (5a vs 4a): yalnız 4a yanlış kabul {mc['a_only']}, yalnız 5a {mc['b_only']}, "
              f"p = {mc['p']:.2e}. 2v vs 2: yalnız 2 {mc2['a_only']}, yalnız 2v {mc2['b_only']}, p = {mc2['p']:.2e}."),
              f"AUROC farkı (5a − 4a): {dauc[0]:+.3f} [{dauc[1]:+.3f}, {dauc[2]:+.3f}].", "",
              (f"H2 (`{h2['version']}`): (i) yanlış kabul 5a < 4a ve p < {crit['far_mcnemar_alpha']} → "
              f"{'✓' if h2res['i'] else '✗'}; (ii) AUROC farkı GA alt sınırı > 0 → {'✓' if h2res['ii'] else '✗'}. "
              f"**H2 {'sağlandı' if h2res['H2'] else 'sağlanmadı'}** "
              + ("(calib; karar testte verilir)." if split == "calib" else "(TEST, Faz 6, tek sefer; eşikler calib'den).")), "",
              "S katsayıları (standartlaştırılmış): " + ", ".join(
                  f"{n} {w:+.2f}" for n, w in zip(["kesişim", *feats], model["w"], strict=True))]
    md = out_dir / f"h2_{split}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"h2_{split}.json").write_text(json.dumps(
        {"version": h2["version"], "rows": res, "localization": loc, "mcnemar_5a_4a": mc, "mcnemar_2v_2": mc2, "auroc_diff": list(dauc), "h2": h2res,
         "model": {k: np.asarray(v).tolist() for k, v in model.items()}, "features": feats},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(lines))
    for k in ("4a", "5a", "2", "2v"):
        for m in ("success@25", "false_accept", "auroc"):
            log_run("61_m2_score.py", Path("configs/h2_v4.yaml" if v2 else "configs/h2.yaml"), seed, split,
                    f"row{k}_{m}", round(res[k][m], 5))
    if split == "test":
        final_guard.done("61_h2", version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
