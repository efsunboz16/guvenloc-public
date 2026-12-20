"""Makalenin Şekil 1 (genel bakış) ve Şekil 2 (boru hattı) çizimleri — UAV-VisLoc ya da Google Earth görüntüsü içermez.

  python scripts/98_paper_figs.py      # GPU yok → results/post/paper_figs/{fig1,fig3}.{pdf,png}, fig1_examples.json

Şekil 1'deki örnekler AerialVL'nin ön-kayıtlı tek koşusunun çıktılarından, önceden yazılı kuralla seçilir:
  uçuş   R7 medyan hatası bütün karelerin medyanına en yakın uçuş
  kabul  o uçuşta R6'nın kabul ettiği karelerden hatası medyana en yakın olan;  ret: reddettiklerinden aynı kuralla
Eşleştirici çalışmaz. Filtrenin konum izi tek koşuda kaydedilmediğinden saklı ölçümlerden (m4/meas_*, seq_stats.csv) aynı tohumla
yeniden oynatılır; hata ve yarıçap long.csv ile birebir değilse betik durur. Kilitli klasöre yazılmaz.
Drone kareleri: AerialVL (He vd., 2024), CC BY 4.0. Uydu karoları rastgele üretilmiş şemadır, gerçek haritayı göstermez.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
from matplotlib.transforms import Affine2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/post/paper_figs"
RUN = ROOT / "results/post/aerialvl"
DATA = ROOT / "data/AerialVL"
CROP = 0.05                                                        # her kenardan kırpılan pay (koyu köşeler)

INK, INK2, LINE = "#1f2937", "#64748b", "#94a3b8"
SLATE, TEAL, PINK, INDIGO, VIOLET, AMBER = "#64748b", "#0891b2", "#db2777", "#4f46e5", "#7c3aed", "#d97706"
GREEN, RED, BLUE = "#059669", "#dc2626", "#1d6fd1"
for _f in Path("/usr/share/fonts/truetype/lato").glob("Lato-*.ttf"):   # yoksa DejaVu Sans'a düşer
    if _f.stem in {"Lato-Regular", "Lato-Bold"}:
        font_manager.fontManager.addfont(_f)
plt.rcParams.update({"font.family": ["Lato", "DejaVu Sans"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 6})


def J(p: str) -> dict:
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- veri (Şekil 1)
def examples() -> dict:
    L = pd.read_csv(RUN / "long.csv", dtype={"row": str})
    L = L[L.is_pos.astype(bool)]
    r7, r6 = L[L.row == "7"], L[L.row == "6"]
    med = r7.groupby("region").err_m.median()
    seq = (med - r7.err_m.median()).abs().idxmin()
    g = r6[r6.region == seq]
    ok = g.accept.astype(bool)
    pick = lambda d: d.loc[(d.err_m - d.err_m.median()).abs().idxmin()]
    m = pd.read_csv(RUN / f"m4/meas_{seq}.csv").set_index("pair_id")
    out = {"sequence": seq, "rule": __doc__.split("seçilir:\n")[1].split("Eşleştirici")[0].strip()}
    for name, r in (("accepted", pick(g[ok])), ("rejected", pick(g[~ok]))):
        q = m.loc[r.pair_id]
        out[name] = {"pair_id": r.pair_id, "err_m": float(r.err_m), "score": float(r.score), "radius_m": float(r.radius_m),
                     **{k: float(q[k]) for k in ("x", "y", "gt_x", "gt_y", "tile_size_m", "tile_px", "drone_m_per_px", "gt_heading")},
                     "drone_path": q.drone_path}
    out["tau"] = J("docs/sonuclar/post/aerialvl_test.json")["tau"]
    f, kappa = replay(seq, r7)
    out["track"] = {"n_frames": len(f), "median_err_m": float(f.err7.median()), "kappa": kappa,
                    "share_err_le_100m": float((f.err7 <= 100).mean())}
    h = J("results/faz6/final/h4_test.json")["results"]["7"]["pooled"]
    ab, sp = J("results/faz6/final/ablation_test.json")["rows"], J("results/faz6/speed.json")["rows"]
    out["uav_visloc_locked_test"] = {"n": ab["1"]["n_pos"], "med6": h["med6"], "med7": h["med7"], "coverage7": h["coverage7"],
                                     "succ25_r7": ab["7"]["succ25"], "succ25_r2": ab["2"]["succ25"], "ms_r7": sp["7"], "ms_r2": sp["2"]}
    return out | {"_f": f}


def replay(seq: str, r7: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    spec = importlib.util.spec_from_file_location("m4f72", ROOT / "scripts/72_m4_filter.py")
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    P.OUT = RUN / "m4"                                             # yalnız okunur: load_region ve run dosya yazmaz
    kappa = float(J("docs/sonuclar/post/aerialvl_test.json")["kappa"])
    cfg = P.F.FilterCfg(**J("results/faz5/m4/tune.json")["selected"])
    f = P.run(P.load_region(seq, J("results/faz4/m3/m3_params_h3_v1.json")), cfg)
    ref = r7.set_index("pair_id").loc[[f"{seq}_{n:04d}_pos" for n in f.num]]
    f["radius"] = kappa * f.spread
    np.testing.assert_allclose(f.err7, ref.err_m, rtol=0, atol=1e-6)
    np.testing.assert_allclose(f.radius, ref.radius_m, rtol=0, atol=1e-6)
    return f, kappa


# --------------------------------------------------------------------------- çizim parçaları
def schematic(ax, w: float, h: float, seed: int, road: float, tr=None, z: float = 1, clip=None) -> None:
    """Rastgele şema karo: gri zemin, parseller, yollar, birkaç yapı. Gerçek bir yere karşılık gelmez."""
    rng, t = np.random.default_rng(seed), (tr or Affine2D()) + ax.transData
    art = [ax.add_patch(Rectangle((0, 0), w, h, fc="#e5e7eb", ec="none", transform=t, zorder=z))]
    xs, ys = np.r_[0, np.sort(rng.uniform(.2, .8, 2)), 1] * w, np.r_[0, np.sort(rng.uniform(.2, .8, 2)), 1] * h
    for i in range(3):
        for j in range(3):
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
            kind = rng.integers(3)
            if kind == 0:                                           # yapı adası
                nx, ny = max(1, int((x1 - x0) / (road * 2.6))), max(1, int((y1 - y0) / (road * 2.6)))
                for a in range(nx):
                    for b in range(ny):
                        bw, bh = (x1 - x0) / nx, (y1 - y0) / ny
                        art.append(ax.add_patch(Rectangle((x0 + bw * (a + .22), y0 + bh * (b + .25)), bw * .56, bh * .5, fc="#b6bdc7",
                                                          ec="none", transform=t, zorder=z + .1)))
            else:                                                   # tarla: ince parsel çizgileri
                art.append(ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=("#dbe0e5", "#d3d9df")[kind - 1], ec="none",
                                                  transform=t, zorder=z + .05)))
                for u in np.linspace(0, 1, 5)[1:-1]:
                    p = ([x0 + u * (x1 - x0)] * 2, [y0, y1]) if kind == 1 else ([x0, x1], [y0 + u * (y1 - y0)] * 2)
                    art += ax.plot(*p, color="#c0c7d0", lw=.35, transform=t, zorder=z + .1)
    for x in xs[1:-1]:
        art.append(ax.add_patch(Rectangle((x - road / 2, 0), road, h, fc="white", ec="#b8c0ca", lw=.3, transform=t, zorder=z + .2)))
    for y in ys[1:-1]:
        art.append(ax.add_patch(Rectangle((0, y - road / 2), w, road, fc="white", ec="#b8c0ca", lw=.3, transform=t, zorder=z + .2)))
    for a in art:
        if clip is not None:
            a.set_clip_path(clip)


def north(ax, x: float, y: float, s: float, color: str = INK, fs: float = 5.5) -> None:
    ax.add_patch(Polygon([(x, y + s), (x - .33 * s, y), (x, y + .25 * s), (x + .33 * s, y)], fc=color, ec="white", lw=.3, zorder=20))
    ax.text(x, y + 1.08 * s, "N", ha="center", va="bottom", fontsize=fs, fontweight="bold", color=color, zorder=20)


def scalebar(ax, x: float, y: float, m: float, label: str) -> None:
    ax.plot([x, x + m], [y, y], color=INK, lw=1.2, solid_capstyle="butt", zorder=20)
    ax.text(x + m / 2, y, label, ha="center", va="bottom", fontsize=5, color=INK, zorder=20)


def canvas(w: float, h: float):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def chip(ax, x: float, y: float, w: float, text: str, color: str, h: float = .165, fs: float = 6.2) -> None:
    ax.add_patch(FancyBboxPatch((x + .02, y + .02), w - .04, h - .04, boxstyle="round,pad=0.02,rounding_size=0.035", fc=color, ec="none"))
    ax.text(x + .055, y + h / 2 - .003, text, color="white", fontsize=fs, fontweight="bold", va="center")


def tag(ax, x, y, text, color, **kw) -> None:
    ax.text(x, y, text, fontsize=5.8, fontweight="bold", color="white", va="top", ha="left", zorder=30, transform=ax.transAxes,
            bbox={"boxstyle": "round,pad=0.22", "fc": color, "ec": "none"}, **kw)


def note(ax, text: str, y: float = .025) -> None:
    ax.text(.5, y, text, fontsize=5.5, color=INK, va="bottom", ha="center", zorder=30, transform=ax.transAxes, linespacing=1.2,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": LINE, "lw": .4, "alpha": .95})


def inset(fig, W: float, H: float, x: float, y: float, w: float, h: float):
    a = fig.add_axes((x / W, y / H, w / W, h / H))
    a.set(xticks=[], yticks=[])
    for s in a.spines.values():
        s.set(color=LINE, linewidth=.5)
    return a


def arrow(ax, x0, y0, x1, y1, color=LINE, lw=1.3, **kw) -> None:
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


# --------------------------------------------------------------------------- Şekil 1
def photo(path: str, px: int) -> np.ndarray:
    im = Image.open(DATA / path).convert("RGB")
    im = im.crop((round(CROP * im.width), round(CROP * im.height), round((1 - CROP) * im.width), round((1 - CROP) * im.height)))
    return np.asarray(im.resize((px, round(px * im.height / im.width)), Image.Resampling.LANCZOS))


def frame_on_tile(a, q: dict, ok: bool, view: tuple[float, float, float], seed: int) -> None:
    """Karo metre ekseninde (doğu, kuzey; sol alt köşe 0). Fotoğraf, GPS konumunda ve bilinen yönünde kuzey-yukarı yerleştirilir."""
    s, n = q["tile_size_m"], q["tile_px"]
    en = lambda x, y: ((x + .5) / n * s, s - (y + .5) / n * s)
    (ge, gn), (pe_, pn) = en(q["gt_x"], q["gt_y"]), en(q["x"], q["y"])
    x0, y0, side = view if view else (0, 0, s)
    schematic(a, s, s, seed, 16)
    assert q["gt_heading"] == 90                                     # üst kenar doğuya bakar → saat yönünde 90° çevir
    img = np.rot90(photo(q["drone_path"], 480), -1)
    h, w = (q["drone_m_per_px"] * px * (1 - 2 * CROP) for px in (2048, 1536))
    a.imshow(img, extent=(ge - w / 2, ge + w / 2, gn - h / 2, gn + h / 2), zorder=3, interpolation="none")
    a.add_patch(Rectangle((ge - w / 2, gn - h / 2), w, h, fc="none", ec="white", lw=.8, zorder=4))
    col = "white" if ok else RED
    if ok:
        a.add_patch(Circle((pe_, pn), q["radius_m"], fc="none", ec="white", lw=1.3, ls=(0, (3, 1.6)), zorder=6))
    else:
        a.plot([ge, pe_], [gn, pn], color=RED, lw=.9, ls=(0, (2, 1.5)), zorder=6)
    for c, lw in ((INK, 2.6), (col, 1.4)):
        a.plot(pe_, pn, "x", ms=5, mew=lw, color=c, zorder=8)
    a.plot(ge, gn, "o", ms=3.6, mfc="#facc15", mec=INK, mew=.6, zorder=7)
    a.set(xlim=(x0, x0 + side), ylim=(y0, y0 + side))
    north(a, x0 + .93 * side, y0 + .84 * side, .075 * side)


def fig1(ex: dict) -> None:
    W, H = 6.5, 1.75
    fig, ax = canvas(W, H)
    top, y0, ph, wi = H - .18, .05, 1.44, .9
    # girdi
    chip(ax, 0, top, wi, "INPUT · no GNSS", SLATE)
    a = inset(fig, W, H, .02, y0 + ph - .66, wi - .02, .66)
    a.imshow(photo(ex["accepted"]["drone_path"], 480), aspect="auto", interpolation="none")
    tag(a, .04, .95, "drone frame", INK2)
    a = inset(fig, W, H, .02, y0, .5, .5)
    schematic(a, 1, 1, 3, .05)
    a.set(xlim=(0, 1), ylim=(0, 1))
    north(a, .86, .66, .16)
    ax.text(.02, y0 + .645, "+ north-up map tile", fontsize=5.6, color=INK, va="top", linespacing=1.18)
    ax.text(.56, y0 + .5, "near the\nprior\n(sche-\nmatic)", fontsize=5.6, color=INK, va="top", linespacing=1.18)
    arrow(ax, wi + .03, y0 + ph / 2, wi + .14, y0 + ph / 2)
    # tek kare
    x1 = wi + .16
    chip(ax, x1, top, 2 * ph + .06, "SINGLE FRAME · M1-C → RoMa v2 → M2 → M3", TEAL)
    q = ex["accepted"]
    s, n = q["tile_size_m"], q["tile_px"]
    cx, cy, side = (q["gt_x"] + .5) / n * s, s - (q["gt_y"] + .5) / n * s, 440
    a = inset(fig, W, H, x1 + .02, y0, ph, ph)
    frame_on_tile(a, q, True, (cx - side / 2, cy - side / 2 - 22, side), 3)
    tag(a, .035, .965, "ACCEPT", GREEN)
    scalebar(a, cx - .465 * side, cy - .40 * side, 50, "50 m")
    note(a, f"error {q['err_m']:.1f} m, inside the\n{q['radius_m']:.0f} m confidence circle")
    q = ex["rejected"]
    a = inset(fig, W, H, x1 + .02 + ph + .04, y0, ph, ph)
    frame_on_tile(a, q, False, (-.04 * s, -.06 * s, 1.08 * s), 8)
    tag(a, .035, .965, "REJECT", RED)
    scalebar(a, .03 * s, .03 * s, 100, "100 m")
    note(a, f"score {q['score']:.1f} < τ = {ex['tau']:.1f}".replace("-", "−") + f":\n“no match” (true error {q['err_m']:.0f} m)", .66)
    x2 = x1 + 2 * ph + .09
    arrow(ax, x2, y0 + ph / 2, x2 + .11, y0 + ph / 2)
    # uçuş
    x2 += .14
    wseq = 1.26
    chip(ax, x2, top, wseq + .02, "SEQUENCE · M4 filter", PINK)
    a = inset(fig, W, H, x2 + .02, y0, wseq - .02, ph)
    f = ex["_f"]
    e, nn = f["ge"].to_numpy(), f["gn"].to_numpy()
    a.set_facecolor("#f1f3f5")
    ae, an = np.r_[e, f.e7[f.started]], np.r_[nn, f.n7[f.started]]
    cxm, cym = (ae.min() + ae.max()) / 2, (an.min() + an.max()) / 2
    half = 1.08 * (ae.max() - ae.min()) / 2
    hh = half * ph / (wseq - .02)
    a.set(xlim=(cxm - half, cxm + half), ylim=(cym - hh, cym + hh))
    st = f[f.started]
    a.plot(e, nn, color="#9ca3af", lw=2.4, solid_capstyle="round", zorder=3)
    a.plot(st.e7, st.n7, color=BLUE, lw=.9, zorder=4)
    for k in ex["shown_regions"]:
        r = f[f.num == k].iloc[0]
        a.add_patch(Circle((r.e7, r.n7), r.radius, fc=BLUE, ec="none", alpha=.09, zorder=2))
        a.add_patch(Circle((r.e7, r.n7), r.radius, fc="none", ec=BLUE, lw=.7, ls=(0, (3, 1.5)), zorder=5))
        a.plot(r.e7, r.n7, "o", ms=2.4, color=BLUE, zorder=6)
    a.plot([], [], color="#9ca3af", lw=2.4, label="GPS track")
    a.plot([], [], color=BLUE, lw=.9, label="filter estimate")
    a.plot([], [], "o", mfc="none", mec=BLUE, mew=.7, ms=5, label="90% region")
    a.legend(loc="upper left", fontsize=5.4, frameon=True, framealpha=.95, edgecolor=LINE, borderpad=.35, labelspacing=.25, handlelength=1.5,
             bbox_to_anchor=(0, 1.0)).set_zorder(30)
    scalebar(a, cxm + .38 * half, cym - .74 * hh, 500, "500 m")
    note(a, f"AerialVL {ex['sequence']}, {len(f)} frames")
    # manşet
    x3 = x2 + wseq + .08
    v = ex["uav_visloc_locked_test"]
    chip(ax, x3, top, W - x3, "UAV-VisLoc locked test", INDIGO, fs=5.9)
    ax.text(x3 + .02, top - .03, f"{v['n']:,} frames", fontsize=5.4, color=INDIGO, va="top", fontweight="bold")
    y = top - .17
    for lab, a1, b1 in (("median error, frame → filter", f"{v['med6']:.0f} →", f"{v['med7']:.0f} m"), ("90% region coverage", "", f"{v['coverage7']:.3f}"),
                        ("success@25 m (4 headings)", "", (f"{v['succ25_r7']:.3f}", f"({v['succ25_r2']:.3f})")),
                        ("ms per frame (4 headings)", "", (f"{v['ms_r7']:.0f}", f"({v['ms_r2']:,.0f})"))):
        ax.text(x3 + .02, y, lab, fontsize=4.9, color=INK2, va="top")
        if a1:
            ax.text(x3 + .02, y - .075, a1, fontsize=9.5, fontweight="bold", color=AMBER, va="top")
            ax.text(x3 + .45, y - .075, b1, fontsize=9.5, fontweight="bold", color=PINK, va="top")
        elif isinstance(b1, tuple):
            ax.text(x3 + .02, y - .075, b1[0], fontsize=9.5, fontweight="bold", color=PINK, va="top")
            ax.text(x3 + .46, y - .115, b1[1], fontsize=6, color=INK2, va="top")
        else:
            ax.text(x3 + .02, y - .075, b1, fontsize=9.5, fontweight="bold", color=PINK, va="top")
        y -= .325
    save(fig, "fig1")


# --------------------------------------------------------------------------- Şekil 2 (dosya adı fig3: body.tex'teki yol)
def fig2() -> None:
    W, H = 6.5, 1.78
    fig, ax = canvas(W, H)
    cw, gap, yc, ch = .985, .118, .27, 1.27
    cards = [("Input", "frame $t$ + map tile", SLATE, "#f8fafc", "Nadir UAV frame and a\nnorth-up tile centred\nwithin 200 m of the truth."),
             ("M1-C", "relative rotation", VIOLET, "#f7f3ff", "C8-equivariant net\n(1 M params); 36 bins → 4\nquadrants. Picks which\nheadings to try."),
             ("RoMa v2", "frozen dense matcher", "#475569", "#f1f5f9", "Warp, confidence $c_i$, cova-\nriance $\\Sigma_i$; 10k matches per\npair. Also frame-to-frame."),
             ("M2", "voting volume", TEAL, "#effbfd", "Each match votes for the\nframe centre. Peak =\nposition, spread = $\\hat\\sigma$;\n8 features → score $S$."),
             ("M3", "conformal acceptance", AMBER, "#fffaf0", "Accept if $S>\\tau$, set for\n5% false accepts. Radius\n$\\hat q\\,\\hat\\sigma$ for 90% coverage."),
             ("M4", "particle filter", PINK, "#fef3f8", "Moves with drone-to-drone\nodometry; no update when\nM3 rejects.")]
    X = [.005 + i * (cw + gap) for i in range(6)]
    for x, (t, sub, c, bg, txt) in zip(X, cards, strict=True):
        ax.add_patch(FancyBboxPatch((x + .03, yc + .03), cw - .06, ch - .06, boxstyle="round,pad=0.03,rounding_size=0.05", fc=bg, ec=c, lw=.9, zorder=1))
        hd = FancyBboxPatch((x + .03, yc + ch - .25), cw - .06, .22, boxstyle="round,pad=0.03,rounding_size=0.05", fc=c, ec=c, lw=.9, zorder=2)
        ax.add_patch(hd)
        ax.text(x + .05, yc + ch - .085, t, fontsize=7.6, fontweight="bold", color="white", va="center", zorder=3)
        ax.text(x + .05, yc + ch - .205, sub, fontsize=5.7, color="white", va="center", zorder=3)
        ax.text(x + .05, yc + .40, txt, fontsize=5.35, color=INK, va="top", linespacing=1.2, zorder=3)
    for i in range(5):
        arrow(ax, X[i] + cw + .012, yc + ch * .55, X[i + 1] - .012, yc + ch * .55, cards[i][2])
    ym = yc + .70                                                    # resim şeridinin orta çizgisi
    # girdi: yönü bilinmeyen kare + kuzey-yukarı karo
    x = X[0]
    schematic(ax, .34, .26, 5, .022, Affine2D().translate(-.17, -.13).rotate_deg(-28).translate(x + .27, ym + .03), z=3)
    ax.add_patch(Polygon(Affine2D().translate(-.17, -.13).rotate_deg(-28).translate(x + .27, ym + .03).transform(
        [(0, 0), (.34, 0), (.34, .26), (0, .26)]), fc="none", ec=INK2, lw=.6, zorder=4))
    schematic(ax, .34, .34, 3, .022, Affine2D().translate(x + .55, ym - .14), z=3)
    ax.add_patch(Rectangle((x + .55, ym - .14), .34, .34, fc="none", ec=INK2, lw=.6, zorder=4))
    north(ax, x + .84, ym + .06, .07, fs=4.6)
    ax.text(x + .27, ym - .225, "heading ?", fontsize=5, color=INK2, ha="center", va="center", zorder=5)
    ax.text(x + .72, ym - .225, "north-up", fontsize=5, color=INK2, ha="center", va="center", zorder=5)
    # M1-C: dört çeyrek
    c, r = (X[1] + cw / 2, ym - .01), .165
    for k, col in enumerate(("#8b5cf6", "#ddd6fe", "#ede9fe", "#c4b5fd")):   # sağ, üst, sol, alt
        ax.add_patch(Wedge(c, r, -45 + 90 * k, 45 + 90 * k, fc=col, ec="white", lw=.7, zorder=3))
    ax.annotate("", (c[0] + .15 * np.cos(.16), c[1] + .15 * np.sin(.16)), c, arrowprops={"arrowstyle": "-|>", "color": INK, "lw": .9, "mutation_scale": 5, "shrinkA": 0, "shrinkB": 0}, zorder=5)
    for dx, dy, s in ((0, r + .045, "0°"), (r + .09, 0, "90°"), (0, -r - .045, "180°"), (-r - .105, 0, "270°")):
        ax.text(c[0] + dx, c[1] + dy, s, fontsize=5, color=INK2, ha="center", va="center", zorder=5)
    # RoMa: iki şema ve eşleşme çizgileri
    x, rng = X[2], np.random.default_rng(2)
    for x0 in (.07, .59):
        schematic(ax, .33, .33, 3, .022, Affine2D().translate(x + x0, ym - .165), z=3)
        ax.add_patch(Rectangle((x + x0, ym - .165), .33, .33, fc="none", ec=INK2, lw=.6, zorder=4))
    for u, v in np.column_stack([rng.uniform(.1, .9, 9), np.linspace(.08, .92, 9)]) * .33:
        ax.plot([x + .07 + u, x + .59 + u], [ym - .165 + v] * 2, color=AMBER, lw=.5, zorder=5)
        ax.plot([x + .07 + u, x + .59 + u], [ym - .165 + v] * 2, "o", ms=1.1, color=AMBER, zorder=6)
    # M2: oylama ızgarası (vektör hücreler)
    x, m, s = X[3] + cw / 2, 9, .042
    gx, gy = np.meshgrid(np.arange(m) - 4, np.arange(m) - 4)
    val = np.exp(-((gx - .4) ** 2 + (gy - .5) ** 2) / 3.2) + .22 * np.exp(-((gx + 2.6) ** 2 + (gy + 2.2) ** 2) / 2)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#ffffff", TEAL])
    for i in range(m):
        for j in range(m):
            ax.add_patch(Rectangle((x + (j - m / 2) * s, ym - .01 + (i - m / 2) * s), s, s, fc=cm(val[i, j] / val.max()), ec="#d5eef4", lw=.2, zorder=3))
    ax.add_patch(Circle((x + .4 * s, ym - .01 + .5 * s), 1.75 * s, fc="none", ec=INK, lw=.8, zorder=5))
    ax.text(x + .235, ym + .11, "peak", fontsize=5, color=INK, zorder=5)
    ax.text(x + .235, ym - .05, "$\\hat\\sigma$", fontsize=6, color=INK, zorder=5)
    # M3: skor histogramı
    x, base = X[4] + .1, ym - .165
    hgt = [.05, .12, .21, .29, .23, .13, .07, .035, .03, .06, .11, .15]
    for k, v in enumerate(hgt):
        ax.add_patch(Rectangle((x + k * .065, base), .057, v, fc="#aab4c3" if k < 8 else AMBER, ec="none", zorder=3))
    ax.plot([x + 8 * .065 - .004] * 2, [base, base + .31], color=INK, lw=.9, ls=(0, (1.5, 1)), zorder=4)
    ax.text(x + 8 * .065 + .025, base + .29, "$\\tau$", fontsize=6.5, color=INK, va="center", zorder=4)
    ax.text(x + .2, base - .045, "negatives", fontsize=5, color=INK2, ha="center", va="center", zorder=4)
    ax.text(x + .66, base - .045, "accept", fontsize=5, color=AMBER, fontweight="bold", ha="center", va="center", zorder=4)
    # M4: parçacıklar
    x, rng = X[5] + .56, np.random.default_rng(4)
    p = rng.normal(0, .06, (90, 2))
    ax.plot(x + p[:, 0], ym + p[:, 1], "o", ms=.9, color=PINK, alpha=.55, mec="none", zorder=4)
    ax.add_patch(Circle((x, ym), .155, fc="none", ec=PINK, lw=.9, ls=(0, (2.5, 1.4)), zorder=5))
    t = np.linspace(0, 1, 30)
    ax.plot(x - .44 + .44 * t, ym - .13 + .13 * t ** 2, color=INK2, lw=1, zorder=3)
    ax.plot(x, ym, "o", ms=2.4, color=INK, zorder=6)
    ax.text(x + .2, ym + .205, "$\\kappa\\cdot$spread", fontsize=5.4, color=INK, va="center", ha="center", zorder=6)
    # γ kapısı
    yg, xa, xb = H - .085, X[5] + cw / 2, X[1] + cw / 2
    ax.plot([xa, xa, xb], [yc + ch, yg, yg], color=PINK, lw=.9, ls=(0, (3, 1.6)))
    arrow(ax, xb, yg, xb, yc + ch + .005, PINK, .9)
    ax.text((xa + xb) / 2, yg, r"$\gamma$-gate: skip satellite matching (M1-C, RoMa, M2, M3) when the predicted spread $\leq\gamma$ = 50 m", fontsize=5.9,
            color=INK2, ha="center", va="center", bbox={"fc": "white", "ec": "none", "pad": 1.2})
    # alt satır
    ax.text(.01, .105, "Output per frame:", fontsize=6.2, fontweight="bold", color=INK, va="center")
    ax.text(.76, .105, "position · heading · 90% confidence radius (m) ·", fontsize=6.2, color=INK, va="center")
    ax.text(2.60, .105, "accept", fontsize=6.2, fontweight="bold", color=GREEN, va="center")
    ax.text(2.88, .105, "/", fontsize=6.2, color=INK, va="center")
    ax.text(2.93, .105, "reject", fontsize=6.2, fontweight="bold", color=RED, va="center")
    bx, bw = 3.72, 2.02
    ax.add_patch(FancyBboxPatch((bx + .02, .035), bw - .04, .14, boxstyle="round,pad=0.02,rounding_size=0.03", fc="#f1f5f9", ec="#475569", lw=.8))
    ax.text(bx + bw / 2, .104, "RoMa v2, frame $t-1$ ↔ $t$ → homography odometry", fontsize=5.7, color=INK, ha="center", va="center")
    ax.plot([bx + bw + .005, xa], [.105, .105], color="#475569", lw=1.1)
    arrow(ax, xa, .105, xa, yc - .005, "#475569", 1.1)
    ax.text(xa + .04, .17, "motion", fontsize=5.6, color=INK2, va="center")
    save(fig, "fig3")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def main() -> int:
    ex = examples()
    f = ex["_f"]
    # çizilen iki %90 bölgesi: iz sürerken (hata ≤ 100 m) reddedilen karelerin en genişi ve bütün uçuştaki en geniş bölge
    rej = f[f.started & ~f.accept & (f.err7 <= 100)]
    ex["shown_regions"] = [int(rej.loc[rej.radius.idxmax()].num), int(f.loc[f.radius.idxmax()].num)]
    ex["regions"] = {k: {"radius_m": float(f[f.num == k].radius.iloc[0]), "err_m": float(f[f.num == k].err7.iloc[0])} for k in ex["shown_regions"]}
    fig1(ex)
    fig2()
    (OUT / "fig1_examples.json").write_text(json.dumps({k: v for k, v in ex.items() if k != "_f"}, indent=2, ensure_ascii=False), encoding="utf-8")
    f[["num", "accept", "ge", "gn", "e7", "n7", "err7", "radius"]].to_csv(OUT / "fig1_track.csv", index=False)
    print(json.dumps({k: v for k, v in ex.items() if k != "_f"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
