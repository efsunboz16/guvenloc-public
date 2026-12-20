"""Yayın revizyonu (madde 2) — conformal reddin yeni bölgelere neden aktarılamadığının analizi. TEST KOŞUSU DEĞİL.

  python scripts/98_conformal_transfer.py            # → results/post/conformal_transfer/{report.md, summary.json, negatives.csv, fig_*.pdf}

Faz 6'nın kilitli sonuçlarını DEĞİŞTİRMEZ ve final_guard'a dokunmaz: Faz 6 H3'ün (64_m3_conformal.final) kurduğu
satırları aynı kod yoluyla yeniden kurar (S: eğitim bölgelerinde lojistik, M1-C 4a dönmesi, τ: 05+11 negatifleri)
ve yalnız okur. Çıktı post hoc analizdir; makalede böyle etiketlenir.

Sorular
  A  Fazla yanlış kabul hangi negatiflerden geliyor: aynı bölgeden karo (hard) mı, başka bölgeden (easy) mi?
  B  Negatif skor dağılımı bölgeden bölgeye kayıyor mu? Bölge içi %95 yüzdelik vs. τ; KS testi (calib negatiflerine karşı).
  C  Ham inlier sayısı (6-inl) S'den daha iyi mi taşınıyor? Aynı analiz n_inliers için.
  D  İki örneklem sınıflandırıcısı: negatiflerin 8 hacim özniteliğinden "calib mi, bölge r mi" ayırt edilebiliyor mu?
     (5 katlı çapraz doğrulama AUROC; 0,5 ≈ değiştirilebilir, büyük ⇒ dağılım kayması)
  E  Yanlış kabul hangi ortak değişkenlerle artıyor (irtifa/agl, eşleşme sayısı, toplam güven, hacim entropisi)?
     Her değişkenin çeyreklerinde FAR-neg.
  F  Ortak değişkene göre Mondrian eşik (agl üçte birlikleri, calib negatiflerinden) FAR'ı α'ya yaklaştırıyor mu?
     Dilimlerin kalibrasyon bölgelerine dağılımı da yazılır (dilim = bölge ise etki irtifaya bağlanamaz).
  G  Kalibrasyon bölgeleri kendi aralarında değiştirilebilir mi? 05 ve 11 ayrı: FAR, KS D, AUROC, tek bölgeden τ.
  H  Tuzak τ'ları (Faz 8) gerçek bölge içi %95 yüzdeliğine ne kadar yakın? Aynı (Faz 8) dönmeler ve S ile.
KS p-değerleri ve rastgele katlı AUROC ardışık kareleri bağımsız sayar; blok katlı AUROC (50 kare, 20 tekrar ortalaması) esas alınır.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import m3_conformal as C
from guvenloc import metrics as M
from guvenloc import stats as ST


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H3 = _load("m3h64", "scripts/64_m3_conformal.py")
S61 = H3.S61
OUT = Path("results/post/conformal_transfer")
TEST = ["02", "03", "06"]
COVARS = ["agl_m", "n_matches", "sum_c", "entropy_bits", "frac_dropped", "n_inliers"]


def build_rows():
    """Faz 6 H3 satır 6 ile aynı: calib (05+11) ve test (02, 03, 06) çerçeve satırları, S ve kabul."""
    h3 = yaml.safe_load(Path("configs/h3.yaml").read_text(encoding="utf-8"))
    h2 = yaml.safe_load(Path("configs/h2.yaml").read_text(encoding="utf-8"))
    pairs_all = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str})
    pairs = pairs_all.set_index("pair_id")
    feats, model = h2["score_model"]["features"], h3["system"]["m1_model"]
    tr, ca, te = (S61.load_split(s, pairs) for s in ("train", "calib", "test"))
    sm = H3.fit_S(tr, h2)
    ca["S"] = S61.score_frame(sm, ca, feats)
    te["S"] = S61.score_frame(sm, te, feats)
    dec_c = pd.read_csv(S61.M1_DECISIONS.format(model=model))
    dec_t = pd.read_csv(Path("results/faz6/final") / f"roma_row4_decisions_{model}_test.csv")
    ca_f = H3.frame_rows(ca, dec_c[dec_c.row == "4a"].set_index("pair_id").rot)
    te_f = H3.frame_rows(te, dec_t[dec_t.row == "4a"].set_index("pair_id").rot)
    extra = pairs[["terrain", "agl_m", "neg_type", "tile_region", "neg_dist_m"]]
    ca_f = ca_f[ca_f.region.isin(h3["calibration_regions"])].join(extra, on="pair_id")
    te_f = te_f.join(extra, on="pair_id")
    for d in (ca_f, te_f):
        usable = C.volume_usable(d.x, d.y, d.theta, d.mass) & np.isfinite(d.S)
        d["S_eff"] = np.where(usable, d.S, -np.inf)                     # 64.variants satır 6 ile aynı
    return h3, feats, ca_f, te_f


def neg_table(ca_f, te_f, col, alpha):
    """Bir skor sütunu için: calib negatiflerinden τ; her bölgede ve neg_type'ta FAR; bölge içi %95 yüzdelik; KS."""
    cn = ca_f[~ca_f.is_pos]
    tau = C.reject_threshold(cn[col].to_numpy(float), alpha)
    rows = []
    groups = [("calib (05+11)", cn)] + [(r, te_f[(~te_f.is_pos) & (te_f.region == r)]) for r in TEST] + \
             [("test (02+03+06)", te_f[~te_f.is_pos])]
    for name, g in groups:
        s = g[col].to_numpy(float)
        fin = s[np.isfinite(s)]
        q95 = float(np.quantile(fin, 1 - alpha)) if len(fin) else np.nan
        ks = st.ks_2samp(fin, cn[col].to_numpy(float)[np.isfinite(cn[col].to_numpy(float))]) if len(fin) else None
        row = {"group": name, "n_neg": len(g), "far_neg": float((s > tau).mean()),
               "far_cp": list(ST.clopper_pearson(int((s > tau).sum()), len(g))),
               "q95_in_group": q95, "tau_calib": float(tau),
               "ks_D": float(ks.statistic) if ks else np.nan, "ks_p": float(ks.pvalue) if ks else np.nan}
        for nt in ("easy", "hard"):
            m = (g.neg_type == nt).to_numpy()
            row[f"far_{nt}"] = float((s[m] > tau).mean()) if m.any() else np.nan
            row[f"n_{nt}"] = int(m.sum())
        rows.append(row)
    return float(tau), pd.DataFrame(rows)


def two_sample_auc(a, b, feats, by_block, folds=5, repeats=20):
    """AUROC'un `repeats` ayrı kat dağılımı üzerinden ortalaması (blok katları az olduğundan tek dağılım oynak)."""
    return float(np.mean([_two_sample_auc(a, b, feats, by_block, folds, s) for s in range(repeats)]))


def _two_sample_auc(a, b, feats, by_block, folds, seed):
    """Negatiflerde 'a mı, b mi' sınıflandırıcısı; 5 katlı CV AUROC. by_block: 50 karelik bloklar bölünmez."""
    d = pd.concat([a.assign(y=0), b.assign(y=1)], ignore_index=True)
    fill = S61.training_entropy_fill(a.entropy_bits)
    X = S61.feature_vector(d, feats, fill)
    y = d.y.to_numpy(float)
    rng = np.random.default_rng(seed)
    if by_block:
        u = np.sort(d.block.unique())
        fold = d.block.map(dict(zip(u, rng.permutation(len(u)) % folds, strict=True))).to_numpy()
    else:
        fold = np.empty(len(d), int)
        fold[rng.permutation(len(d))] = np.arange(len(d)) % folds
    score = np.full(len(d), np.nan)
    for k in range(folds):
        te_i, tr_i = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        mdl = S61.fit_logistic(X[tr_i], y[tr_i], C=1.0)
        score[te_i] = S61.predict(mdl, X[te_i])
    return float(M.auroc(score, y.astype(bool)))


def covariate_far(te_f, tau, col="S_eff"):
    n = te_f[~te_f.is_pos].copy()
    n["acc"] = n[col] > tau
    out = {}
    for c in COVARS:
        if c not in n or n[c].notna().sum() < 20 or n[c].nunique() < 2:      # sabit değişken (n_matches = 10.000)
            continue
        q = pd.qcut(n[c].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        g = n.groupby(q, observed=True)
        out[c] = {str(k): {"far": float(v.acc.mean()), "n": len(v),
                           "range": [float(v[c].min()), float(v[c].max())]} for k, v in g}
        rho = st.spearmanr(n[c], n.acc.astype(float), nan_policy="omit")
        out[c]["spearman_rho"] = float(rho.statistic)
        out[c]["spearman_p"] = float(rho.pvalue)
        out[c]["spearman_by_region"] = {r: float(st.spearmanr(g[c], g.acc.astype(float), nan_policy="omit").statistic)
                                        for r, g in n.groupby("region")}
    return out


def mondrian_by_agl(ca_f, te_f, alpha, bins=3, col="S_eff"):
    cn = ca_f[~ca_f.is_pos]
    edges = np.quantile(cn.agl_m, np.linspace(0, 1, bins + 1)[1:-1])
    taus = [C.reject_threshold(cn[col].to_numpy(float)[np.searchsorted(edges, cn.agl_m, side="right") == b], alpha)
            for b in range(bins)]
    cb = np.searchsorted(edges, cn.agl_m, side="right")
    res = {"edges_m": edges.tolist(), "taus": [float(t) for t in taus],
           "calib_bins_by_region": {r: np.bincount(cb[(cn.region == r).to_numpy()], minlength=bins).tolist()
                                    for r in sorted(cn.region.unique())}}
    for name, g in [(r, te_f[(~te_f.is_pos) & (te_f.region == r)]) for r in TEST] + \
                   [("test", te_f[~te_f.is_pos])]:
        b = np.searchsorted(edges, g.agl_m, side="right")
        acc = g[col].to_numpy(float) > np.array(taus)[b]
        res[name] = {"far": float(acc.mean()), "n": len(g),
                     "bins_used": np.bincount(b, minlength=bins).tolist()}
    return res


def calib_heterogeneity(ca_f, te_f, feats, tau, alpha, col="S_eff"):
    """G: kalibrasyon bölgeleri ayrı ayrı — ortak τ'da FAR, KS D, AUROC; τ tek bölgeden seçilirse test FAR ve kabul."""
    cn, tn, tp = ca_f[~ca_f.is_pos], te_f[~te_f.is_pos], te_f[te_f.is_pos]
    regs = sorted(cn.region.unique())
    g = {r: cn[cn.region == r] for r in regs}
    a, b = (g[r] for r in regs)
    out = {"ks_D": float(st.ks_2samp(a[col], b[col]).statistic),
           "auroc_random": two_sample_auc(a, b, feats, False), "auroc_block": two_sample_auc(a, b, feats, True),
           "regions": {}, "pos_accept_pooled_tau": float((tp[col] > tau).mean())}
    for r in regs:
        t = C.reject_threshold(g[r][col].to_numpy(float), alpha)
        k, n = int((g[r][col] > tau).sum()), len(g[r])
        out["regions"][r] = {
            "n_neg": n, "far_pooled_tau": k / n, "far_cp": list(ST.clopper_pearson(k, n)),
            "far_pooled_tau_inliers": float((g[r].n_inliers > C.reject_threshold(cn.n_inliers.to_numpy(float), alpha)).mean()),
            "tau_own": float(t), "far_test_own_tau": float((tn[col] > t).mean()),
            "far_by_region_own_tau": {q: float((h[col] > t).mean()) for q, h in tn.groupby("region")},
            "pos_accept_own_tau": float((tp[col] > t).mean()),
            "auroc_block_vs_test": {q: two_sample_auc(g[r], tn[tn.region == q], feats, True) for q in TEST}}
    return out


def decoy_vs_actual(alpha):
    """H: Faz 8 tuzak τ'ları ile aynı ayarda (h2_v4 S, Faz 8 dönmeleri) gerçek negatiflerin bölge içi yüzdeliği."""
    h3 = yaml.safe_load(Path("configs/h3_v2.yaml").read_text(encoding="utf-8"))
    h2 = yaml.safe_load(Path("configs/h2_v4.yaml").read_text(encoding="utf-8"))
    off = json.loads(Path("results/faz8/final/h3_test.json").read_text(encoding="utf-8"))["results"]["test"]
    pairs = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str, "tile_region": str}).set_index("pair_id")
    tr, te = S61.load_split("train", pairs), S61.load_split("test", pairs)
    te["S"] = S61.score_frame(H3.fit_S(tr, h2), te, h2["score_model"]["features"])
    dec = pd.read_csv(f"results/faz8/final/roma_row4_decisions_{h3['system']['m1_model']}_test.csv")
    f = H3.frame_rows(te, dec[dec.row == "4a"].set_index("pair_id").rot)
    f["S_eff"] = H3.variants(f, float(h3["system"]["sigma_floor_m"]))["6"][0]
    n = f[~f.is_pos]
    out = {}
    for r, g in n.groupby("region"):
        td = off["6-tuzak"]["tau"][r]
        out[r] = {"tau_decoy": td, "tau_actual": C.reject_threshold(g.S_eff.to_numpy(float), alpha),
                  "far_decoy_tau": float((g.S_eff > td).mean()), "far_pooled_tau": float((g.S_eff > off["6"]["tau"]).mean())}
    k = sum(float((g.S_eff > out[r]["tau_decoy"]).sum()) for r, g in n.groupby("region"))
    assert abs(k / len(n) - off["6-tuzak"]["far_neg"]) < 1e-12, "Faz 8 6-tuzak FAR yeniden üretilmedi"
    return out


def paper_figure(ca_f, te_f, tau, col="S_eff"):
    """Makale şekli: kalibrasyon bölgeleri ayrı çizilir. → fig_transfer.pdf"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    style = {"05": ("0.35", "--"), "11": ("0.65", "--"), "02": ("#1b9e77", "-"), "03": ("#7570b3", "-"), "06": ("#d95f02", "-")}
    g = {r: d[(~d.is_pos) & (d.region == r)] for d, rs in ((ca_f, ["05", "11"]), (te_f, TEST)) for r in rs}
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5), constrained_layout=True)
    for r, (c, ls) in style.items():
        s = np.sort(g[r][col].to_numpy(float))
        ax[0].plot(s, 1 - np.arange(len(s)) / len(s), color=c, ls=ls, lw=1.4,
                   label=f"{r} ({'calibration' if r in ('05', '11') else 'test'})")
    ax[0].axvline(tau, color="k", lw=0.9)
    ax[0].axhline(0.05, color="k", ls=":", lw=0.8)
    ax[0].set(yscale="log", ylim=(1e-3, 1.1), xlim=(-14, 2), xlabel="score $S$ of negative pairs", ylabel="share of negatives above")
    ax[0].text(tau + 0.15, 0.75, r"$\tau$", va="center")
    ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    ax[0].set_title("(a)", loc="left", fontsize=8)
    x = np.arange(len(style))
    for dx, nt, c, lab in ((-0.19, "easy", "#9ecae1", "tile from another region"), (0.19, "hard", "#3182bd", "tile from the same region")):
        ax[1].bar(x + dx, [float((d[col][d.neg_type == nt] > tau).mean()) for d in (g[r] for r in style)], 0.36, color=c, label=lab)
    ax[1].axhline(0.05, color="k", ls=":", lw=0.8)
    ax[1].axvline(1.5, color="0.8", lw=0.8)
    ax[1].set_xticks(x, list(style))
    ax[1].set(ylabel=r"FAR-neg at pooled $\tau$", xlabel="region (05, 11: calibration)", ylim=(0, 0.2))
    ax[1].legend(frameon=False, fontsize=6.5, loc="upper left")
    ax[1].set_title("(b)", loc="left", fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_transfer.pdf")
    plt.close(fig)


def figures(ca_f, te_f, tau, col, label, fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    groups = [("calib", ca_f[~ca_f.is_pos], "0.4")] + \
             [(r, te_f[(~te_f.is_pos) & (te_f.region == r)], c) for r, c in zip(TEST, ["#1b9e77", "#7570b3", "#d95f02"])]
    for name, g, c in groups:
        s = np.sort(g[col].to_numpy(float)[np.isfinite(g[col].to_numpy(float))])
        ax[0].plot(s, 1 - np.arange(1, len(s) + 1) / len(s), color=c, lw=1.4, label=name)
    ax[0].axvline(tau, color="k", ls="--", lw=1)
    ax[0].axhline(0.05, color="k", ls=":", lw=0.8)
    ax[0].set_yscale("log")
    ax[0].set_ylim(5e-4, 1)
    ax[0].set_xlabel(label)
    ax[0].set_ylabel("share of negatives above")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("(a) negative score tails", fontsize=9, loc="left")
    names, easy, hard = [], [], []
    for r in TEST:
        g = te_f[(~te_f.is_pos) & (te_f.region == r)]
        s = g[col].to_numpy(float)
        names.append(r)
        easy.append(float((s[(g.neg_type == "easy").to_numpy()] > tau).mean()))
        hard.append(float((s[(g.neg_type == "hard").to_numpy()] > tau).mean()))
    x = np.arange(len(names))
    ax[1].bar(x - 0.18, easy, 0.36, label="other-region tile (easy)", color="#9ecae1")
    ax[1].bar(x + 0.18, hard, 0.36, label="same-region tile (hard)", color="#3182bd")
    ax[1].axhline(0.05, color="k", ls=":", lw=0.8)
    ax[1].set_xticks(x, names)
    ax[1].set_ylabel("FAR-neg")
    ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_title("(b) false accepts by negative type", fontsize=9, loc="left")
    fig.savefig(OUT / fn)
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    """tabulate gerektirmeyen markdown tablosu."""
    def f(v):
        if isinstance(v, float):
            return f"{v:.4g}"
        if isinstance(v, list):
            return "[" + ", ".join(f"{x:.3f}" for x in v) + "]"
        return str(v)
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in df.to_dict("records")]
    return "\n".join(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    h3, feats, ca_f, te_f = build_rows()
    alpha = float(h3["alpha"])
    tau_S, tabS = neg_table(ca_f, te_f, "S_eff", alpha)
    tau_I, tabI = neg_table(ca_f, te_f, "n_inliers", alpha)
    if abs(tau_S - (-4.76079774750633)) > 1e-6:
        print(f"UYARI: τ = {tau_S:.6f}, Faz 6 τ = -4.760798 ile aynı değil — girdi dosyalarını denetleyin")
    cn, tn = ca_f[~ca_f.is_pos], te_f[~te_f.is_pos]
    auc = {r: {k: two_sample_auc(cn, tn[tn.region == r], feats, b) for k, b in (("random", False), ("block", True))}
           for r in TEST}
    het = calib_heterogeneity(ca_f, te_f, feats, tau_S, alpha)
    dec = decoy_vs_actual(alpha)
    paper_figure(ca_f, te_f, tau_S)
    cov = covariate_far(te_f, tau_S)
    mond = mondrian_by_agl(ca_f, te_f, alpha)
    figures(ca_f, te_f, tau_S, "S_eff", "volume score S", "fig_score_tails_S.pdf")
    figures(ca_f, te_f, tau_I, "n_inliers", "RANSAC inliers", "fig_score_tails_inliers.pdf")
    allr = pd.concat([ca_f.assign(set="calib"), te_f.assign(set="test")], ignore_index=True)
    keep = ["set", "pair_id", "region", "tile_region", "neg_type", "terrain", "is_pos", "S_eff", *COVARS]
    allr[[k for k in dict.fromkeys(keep) if k in allr]].to_csv(OUT / "rows.csv", index=False)
    summary = {"alpha": alpha, "tau_S": tau_S, "tau_inliers": tau_I, "S": tabS.to_dict("records"),
               "inliers": tabI.to_dict("records"), "two_sample_auroc": auc, "covariates": cov,
               "mondrian_agl": mond, "calib_heterogeneity": het, "decoy_vs_actual_faz8": dec}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    L = ["# Conformal reddin aktarımı — post hoc analiz (Faz 6 satır 6; test koşusu değil)", "",
         f"τ(S) = {tau_S:.4f}, τ(inlier) = {tau_I:.1f}, α = {alpha}", "",
         "## A–B. Skor S", "", md_table(tabS), "",
         "## C. Ham inlier", "", md_table(tabI), "",
         "## D. İki örneklem AUROC (negatifler, calib vs bölge)", "",
         *[f"- {r}: rastgele kat {a['random']:.3f}, blok kat {a['block']:.3f}" for r, a in auc.items()], "",
         "## E. Ortak değişken çeyreklerinde FAR-neg (test negatifleri, S)", ""]
    for c, v in cov.items():
        L.append(f"- **{c}** (Spearman ρ = {v['spearman_rho']:.3f}, p = {v['spearman_p']:.1e}): " +
                 ", ".join(f"{q} {v[q]['far']:.3f} (n {v[q]['n']}, {v[q]['range'][0]:.0f}–{v[q]['range'][1]:.0f})"
                           for q in ("Q1", "Q2", "Q3", "Q4") if q in v) +
                 "; bölge içi ρ: " + ", ".join(f"{r} {x:.3f}" for r, x in v["spearman_by_region"].items()))
    L += ["", "## F. agl üçte birliklerinde Mondrian eşik", "",
          f"sınırlar {np.round(mond['edges_m'], 1).tolist()} m, τ {np.round(mond['taus'], 3).tolist()}", "",
          *[f"- {k}: FAR-neg {v['far']:.3f} (n {v['n']}, dilimler {v['bins_used']})"
            for k, v in mond.items() if isinstance(v, dict) and "far" in v],
          f"- calib dilimlerinin bölgeleri: {mond['calib_bins_by_region']}", "",
          "## G. Kalibrasyon bölgeleri ayrı (05 ve 11)", "",
          (f"05 vs 11: KS D = {het['ks_D']:.3f}, AUROC rastgele {het['auroc_random']:.3f}, blok {het['auroc_block']:.3f}; "
          f"test pozitif kabulü (ortak τ) {het['pos_accept_pooled_tau']:.3f}"), "",
          *[f"- {r} (n {v['n_neg']}): ortak τ'da FAR {v['far_pooled_tau']:.3f} [{v['far_cp'][0]:.3f}, {v['far_cp'][1]:.3f}] "
            f"(inlier {v['far_pooled_tau_inliers']:.3f}); kendi τ'su {v['tau_own']:.3f} → test FAR {v['far_test_own_tau']:.3f} ("
            + ", ".join(f"{q} {x:.3f}" for q, x in v["far_by_region_own_tau"].items())
            + f"), pozitif kabul {v['pos_accept_own_tau']:.3f}; blok AUROC "
            + ", ".join(f"{q} {x:.3f}" for q, x in v["auroc_block_vs_test"].items()) for r, v in het["regions"].items()], "",
          "## H. Tuzak τ'su ile gerçek bölge içi eşik (Faz 8 ayarı)", "",
          *[f"- {r}: tuzak {v['tau_decoy']:.3f}, gerçek {v['tau_actual']:.3f}; FAR tuzak τ'da {v['far_decoy_tau']:.3f}, "
            f"ortak τ'da {v['far_pooled_tau']:.3f}" for r, v in dec.items()]]
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nyazıldı: {OUT}/ (report.md, summary.json, rows.csv, fig_*.pdf) — bu klasörü gönderin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
