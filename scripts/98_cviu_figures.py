"""CVIU (Elsevier) sürümünün şekilleri — son boyutlarında (metin genişliği 390 pt), en küçük yazı 7 pt.

  python scripts/98_cviu_figures.py                     # Şekil 3 ve 4 (GPU yok) → results/post/cviu_figs/fig{3,4}.pdf
  python scripts/98_cviu_figures.py --schematics        # + Şekil 1 ve 2 (pymupdf gerekir)

Şekil 3: Faz 6 kilitli testinin bölge kırılımı (docs/sonuclar/faz6/ablation_test.json, h4_test.json).
Şekil 4: Faz 6 kararlarıyla yeniden kurulan negatif skorlar (results/post/conformal_transfer/rows.csv, summary.json; post hoc).
Şekil 1 ve 2: TMLR sürümündeki iki şema (98_paper_figs.py'nin çizimleri, makale PDF'indeki boyutlarıyla
docs/sekil_kaynak/tmlr_fig{1,2}.pdf) parça parça kırpılıp yeniden yerleştirilir; kırpma koordinatları bu iki dosyaya göredir.
Yazıların hepsi 7 pt ile yeniden yazılır, eski yazılar ve gizli metin kalmaz. Şekil 1'deki drone kareleri AerialVL'dendir
(He vd., 2024; CC BY 4.0); uydu karoları şemadır. Bu betik eşleştirici çalıştırmaz ve kilitli klasörlere yazmaz.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/post/cviu_figs"
W_IN, H_IN = 390 / 72, 6 / 2.54                       # metin genişliği × 6 cm

INTER = sorted(Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"))
for _f in INTER:
    font_manager.fontManager.addfont(_f)
FAMILY = ["Inter", "DejaVu Sans"]
plt.rcParams.update({"font.family": FAMILY, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titleweight": "semibold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.it": "Inter:italic", "mathtext.rm": "Inter",
                     "savefig.bbox": "standard", "xtick.direction": "out", "ytick.direction": "out"})

C = {"R1": "#94a3b8", "R2": "#475569", "R6": "#d97706", "R7": "#db2777"}
LAB = {"R1": "R1 RoMa v2 0°", "R2": "R2 4 headings", "R6": "R6 single frame", "R7": "R7 + filter"}
REGIONS = ["02", "03", "06"]
REGION_NAMES = {"02": "02 farmland", "03": "03 urban", "06": "06 mountain"}


def J(p: str) -> dict:
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def letter(ax, s: str, dx: float) -> None:
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


# --------------------------------------------------------------------------- Şekil 3
def fig3_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    br = J("docs/sonuclar/faz6/ablation_test.json")["breakdowns"]["region"]
    a = pd.DataFrame({k: [br[r][row]["succ25"] for r in REGIONS] for k, row in (("R1", "1"), ("R2", "2"), ("R6", "6"), ("R7", "7"))},
                     index=REGIONS)
    h = J("docs/sonuclar/faz6/h4_test.json")["results"]
    keys = ["pooled"] + REGIONS
    b = pd.DataFrame({"R6": [h["7"][k]["med6"] for k in keys], "R7": [h["7"][k]["med7"] for k in keys],
                      "no_M3_gate": [h["7-noupd"][k]["med7"] for k in keys], "const_velocity": [h["7-cv"][k]["med7"] for k in keys]},
                     index=["All test"] + [REGION_NAMES[r] for r in REGIONS])
    return a, b


def fig3() -> plt.Figure:
    a, b = fig3_data()
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0.088, 0.17, 0.32, 0.70])
    bx = fig.add_axes([0.585, 0.33, 0.405, 0.54])
    x, w = np.arange(3), 0.19
    for i, k in enumerate(C):
        ax.bar(x + (i - 1.5) * w, a[k].values, w * 0.92, color=C[k], label=LAB[k], zorder=2)
    ax.set_xticks(x, [REGION_NAMES[r] for r in REGIONS])
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_xlim(-0.55, 2.55)
    ax.set_ylabel("Success@25 m"); ax.set_title("Success@25 m by test region")
    ax.legend(ncol=2, loc="upper left", handlelength=0.9, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    letter(ax, "a", -0.2)

    rows = list(b.index)[::-1]
    bx.set_xscale("log"); bx.set_xlim(8, 1400)
    bx.axvspan(8, 20, color="#e5e7eb", zorder=0, lw=0)
    for j in range(len(rows)):
        if j % 2 == 1:
            bx.axhspan(j - 0.5, j + 0.5, color="#f6f7f9", zorder=0, lw=0)
    for j, r in enumerate(rows):
        d = b.loc[r]
        if d.R6 / d.R7 > 2:
            bx.annotate("", xy=(d.R7 * 1.15, j), xytext=(d.R6 / 1.1, j),
                        arrowprops={"arrowstyle": "-|>", "color": "#ed8cb8", "lw": 1.6, "mutation_scale": 7}, zorder=1)
        bx.scatter([d.R6], [j], s=22, color=C["R6"], edgecolor="white", lw=0.6, zorder=4)
        bx.scatter([d.R7], [j], s=22, color=C["R7"], edgecolor="white", lw=0.6, zorder=5)
        bx.scatter([d.no_M3_gate], [j + 0.28], s=13, marker="v", facecolor="white", edgecolor=C["R7"], lw=0.8, zorder=3)
        bx.scatter([d.const_velocity], [j - 0.28], s=10, marker="s", facecolor="white", edgecolor=C["R2"], lw=0.8, zorder=3)
        bx.text(d.R7 / 1.2, j, f"{d.R7:.0f} m", ha="right", va="center", color=C["R7"], fontweight="bold")
        bx.text(d.R6 * 1.2, j, f"{d.R6:.0f} m", ha="left", va="center", color="#b35c00")
    bx.set_yticks(np.arange(len(rows)), rows); bx.set_ylim(-0.55, len(rows) - 0.45)
    bx.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500, 1000])); bx.xaxis.set_minor_locator(NullLocator())
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    bx.grid(axis="x", color="#e1e3e8", lw=0.5, zorder=0)
    bx.set_xlabel("Median error over all positive frames (m)"); bx.set_title("Single frame → particle filter")
    bx.tick_params(axis="y", length=0)
    h = [Line2D([], [], marker="o", ls="", color=C["R6"], ms=4.5, label="R6 single frame"),
         Line2D([], [], marker="o", ls="", color=C["R7"], ms=4.5, label="R7 particle filter"),
         Line2D([], [], marker="v", ls="", mfc="white", mec=C["R7"], ms=4, label="filter, no M3 gate"),
         Line2D([], [], marker="s", ls="", mfc="white", mec=C["R2"], ms=3.5, label="constant velocity"),
         plt.Rectangle((0, 0), 1, 1, color="#e5e7eb", label="GPS label noise")]
    fig.legend(handles=h, ncol=3, loc="lower left", bbox_to_anchor=(0.44, 0.005), columnspacing=0.8, handletextpad=0.3,
               labelspacing=0.3, handlelength=1.0, borderaxespad=0)
    letter(bx, "b", -0.34)
    return fig


# --------------------------------------------------------------------------- Şekil 4
def fig4_data() -> tuple[dict, pd.DataFrame, float]:
    rows = pd.read_csv(ROOT / "results/post/conformal_transfer/rows.csv", dtype={"region": str, "tile_region": str})
    tau = float(J("results/post/conformal_transfer/summary.json")["tau_S"])          # Faz 6 τ (05 + 11 negatifleri)
    neg = rows[~rows.is_pos.astype(bool)]
    curves = {}
    for r in ["05", "11", "02", "03", "06"]:
        s = np.sort(neg[neg.region == r].S_eff.to_numpy())
        curves[r] = (s, 1 - np.arange(len(s)) / len(s))                 # pay(S ≥ s); son nokta 1/n
    far = (neg.assign(acc=neg.S_eff > tau).groupby(["region", "neg_type"]).acc.mean().unstack()
           .reindex(["05", "11", "02", "03", "06"]))
    return curves, far, tau


def fig4() -> plt.Figure:
    curves, far, tau = fig4_data()
    style = {"05": (C["R2"], (0, (4, 1.8)), "05 (calibration)"), "11": (C["R1"], (0, (4, 1.8)), "11 (calibration)"),
             "02": ("#0891b2", "-", "02 (test)"), "03": ("#7c3aed", "-", "03 (test)"), "06": (C["R6"], "-", "06 (test)")}
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0.105, 0.17, 0.37, 0.70]); bx = fig.add_axes([0.62, 0.17, 0.37, 0.70])
    for r, (s, p) in curves.items():
        col, ls, lab = style[r]
        ax.plot(s, p, color=col, ls=ls, lw=1.1, label=lab, zorder=3 if "test" in lab else 2)
    ax.set_yscale("log"); ax.set_xlim(-16.3, 0.8); ax.set_ylim(1e-3, 1.4)
    ax.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: {1e-3: "0.001", 1e-2: "0.01", 1e-1: "0.1", 1: "1"}.get(v, "")))
    ax.axvline(tau, color="#262626", lw=0.8, zorder=1); ax.text(tau + 0.25, 0.55, "τ")
    ax.axhline(0.05, color="#262626", lw=0.7, ls=(0, (1, 2)), zorder=1); ax.text(0.6, 0.058, "α", ha="right", va="bottom")
    ax.set_xlabel("Score $S$ of negative pairs"); ax.set_ylabel("Share scoring above $S$"); ax.set_title("Negative-score tails")
    ax.legend(loc="lower left", handlelength=2.0, borderaxespad=0.2, labelspacing=0.25)
    letter(ax, "a", -0.25)
    xr, w = np.arange(5), 0.36
    bx.bar(xr - w / 2, far["easy"].values, w * 0.94, color=C["R1"], label="tile from another region", zorder=2)
    bx.bar(xr + w / 2, far["hard"].fillna(0).values, w * 0.94, color=C["R2"], label="tile from the same region", zorder=2)
    for i, v in enumerate(far["hard"].values):
        if v == 0:
            bx.plot([i + w / 2 - w * 0.45, i + w / 2 + w * 0.45], [0.0012, 0.0012], color=C["R2"], lw=1.4, solid_capstyle="butt")
            bx.text(i + w / 2, 0.006, "0", ha="center", va="bottom")
    bx.axhline(0.05, color="#262626", lw=0.7, ls=(0, (1, 2)), zorder=1); bx.text(4.72, 0.052, "α", ha="right", va="bottom")
    bx.axvline(1.5, color="#cdd0d6", lw=0.7)
    bx.set_xticks(xr, list(far.index)); bx.set_xlim(-0.6, 4.75); bx.set_ylim(0, 0.235); bx.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    bx.set_xlabel("Region (05, 11: calibration)"); bx.set_ylabel("FAR-neg at pooled τ")
    bx.set_title("False accepts by origin of the wrong tile")
    bx.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    letter(bx, "b", -0.25)
    return fig


# --------------------------------------------------------------------------- Şekil 1 ve 2 (pymupdf)
def schematics(fig1_src: Path, fig2_src: Path) -> None:
    import pymupdf as fitz

    fonts = {k: (fitz.Font(fontfile=str(f)), f"inter{k}", str(f)) for k, f in
             (("r", next(f for f in INTER if f.stem == "Inter-Regular")), ("b", next(f for f in INTER if f.stem == "Inter-Bold")),
              ("i", next(f for f in INTER if f.stem == "Inter-Italic")), ("s", next(f for f in INTER if f.stem == "Inter-SemiBold")))}
    dark = (0.12, 0.16, 0.22)

    def width(runs, size=7):
        return sum(fonts[r[1]][0].text_length(r[0], fontsize=size) for r in runs)

    def text(P, x, y, runs, size=7, color=dark, align="left"):
        x -= {"left": 0, "center": width(runs, size) / 2, "right": width(runs, size)}[align]
        for r in runs:
            font, name, file = fonts[r[1]]
            P.insert_text(fitz.Point(x, y), r[0], fontsize=size, fontname=name, fontfile=file, color=r[2] if len(r) > 2 else color)
            x += font.text_length(r[0], fontsize=size)

    def arrow(P, pts, color, w, dashes=None, head=3.0):
        for a, b in itertools.pairwise(pts):
            P.draw_line(fitz.Point(*a), fitz.Point(*b), color=color, width=w, dashes=dashes, lineCap=0)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        L = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L; px, py = -uy, ux
        tri = [fitz.Point(x1, y1), fitz.Point(x1 - ux * head + px * head * .55, y1 - uy * head + py * head * .55),
               fitz.Point(x1 - ux * head - px * head * .55, y1 - uy * head - py * head * .55)]
        P.draw_polyline(tri + [tri[0]], color=color, fill=color, width=0.1, closePath=True)

    def cleaned(src, clip=None, boxes=()):
        """Kaynak sayfanın kopyası: bütün yazılar ve (varsa) kırpma dışı her şey silinir — gizli metin kalmaz."""
        t = fitz.open(); t.insert_pdf(src, from_page=0, to_page=0); p = t[0]
        for b in boxes:
            p.add_redact_annot(fitz.Rect(b), fill=False)
        if boxes:
            p.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                               text=fitz.PDF_REDACT_TEXT_REMOVE)
        R = p.rect
        out = [] if clip is None else [fitz.Rect(R.x0, R.y0, R.x1, clip.y0), fitz.Rect(R.x0, clip.y1, R.x1, R.y1),
                                       fitz.Rect(R.x0, clip.y0, clip.x0, clip.y1), fitz.Rect(clip.x1, clip.y0, R.x1, clip.y1)]
        for rr in out:
            if rr.width > .05 and rr.height > .05:
                p.add_redact_annot(rr, fill=False)
        p.add_redact_annot(R if clip is None else clip, fill=False)
        p.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE, text=fitz.PDF_REDACT_TEXT_REMOVE)
        return t

    # ---- Şekil 2: 3 + 3 kart, tek satır açıklama; simgeler TMLR şemasından
    src2 = fitz.open(fig2_src)
    cards = [("Input", "frame + map tile", (0.392, 0.455, 0.545), (0.973, 0.98, 0.988), (2.4, 73.3), [("Frame + tile ≤ 200 m from truth", "r")]),
             ("M1-C", "relative rotation", (0.486, 0.227, 0.929), (0.969, 0.953, 1.0), (81.8, 152.7), [("C8 network ranks the headings", "r")]),
             ("RoMa v2", "frozen matcher", (0.278, 0.333, 0.412), (0.945, 0.961, 0.976), (161.2, 232.1), [("Warp, confidence, covariance", "r")]),
             ("M2", "voting volume", (0.031, 0.569, 0.698), (0.937, 0.984, 0.992), (240.6, 311.5), [("Votes → peak, spread, score ", "r"), ("S", "i")]),
             ("M3", "conformal acceptance", (0.851, 0.467, 0.024), (1.0, 0.98, 0.941), (320.0, 390.9),
              [("Accept if ", "r"), ("S", "i"), (" > ", "r"), ("τ", "i"), ("; 90% radius", "r")]),
             ("M4", "particle filter", (0.859, 0.153, 0.467), (0.996, 0.953, 0.973), (399.4, 470.4), [("Odometry; skips rejected frames", "r")])]
    W, ml, mr, gx, hc, hh = 390.0, 2.0, 11.0, 12.0, 62.0, 13.0
    cw = (W - ml - mr - 2 * gx) / 3; yg, y1, gy = 12.0, 17.0, 14.0; y2 = y1 + hc + gy; yb = y2 + hc + 5; H = yb + 16
    slate, pink = (0.392, 0.455, 0.545), (0.859, 0.153, 0.467)
    o = fitz.open(); P = o.new_page(width=W, height=H); pos = {}
    for i, (title, sub, col, tint, (cx0, cx1), desc) in enumerate(cards):
        x0 = ml + (i % 3) * (cw + gx); y0 = y1 if i < 3 else y2
        box = fitz.Rect(x0, y0, x0 + cw, y0 + hc); pos[title] = box
        P.draw_rect(box, color=col, fill=tint, width=0.8, radius=0.06)
        P.draw_rect(fitz.Rect(x0, y0, x0 + cw, y0 + hh), color=col, fill=col, width=0.8)
        text(P, x0 + 4, y0 + 9.3, [(title + "  ", "b"), (sub, "r")], color=(1, 1, 1))
        ic = fitz.Rect(cx0 + 1.5, 41.5, cx1 - 1.5, 82.5); s = min((cw - 6) / ic.width, (hc - hh - 14) / ic.height)
        ix = x0 + (cw - ic.width * s) / 2; iy = y0 + hh + 2
        P.show_pdf_page(fitz.Rect(ix, iy, ix + ic.width * s, iy + ic.height * s), cleaned(src2, ic), 0, clip=ic)
        text(P, x0 + cw / 2, y0 + hc - 4.5, desc, align="center")
    for a, b in (("Input", "M1-C"), ("M1-C", "RoMa v2"), ("M2", "M3"), ("M3", "M4")):
        A, B = pos[a], pos[b]; ym = A.y0 + hh + (hc - hh) / 2 - 6
        arrow(P, [(A.x1 + 1, ym), (B.x0 - 1, ym)], slate, 1.1)
    R_, M2 = pos["RoMa v2"], pos["M2"]; ymid = y1 + hc + gy / 2
    arrow(P, [(R_.x0 + R_.width / 2, R_.y1 + .5), (R_.x0 + R_.width / 2, ymid), (M2.x0 + M2.width / 2, ymid), (M2.x0 + M2.width / 2, M2.y0 - .5)], slate, 1.1)
    M4, M1 = pos["M4"], pos["M1-C"]
    arrow(P, [(M4.x1 + .5, M4.y0 + hc / 2), (W - 4.5, M4.y0 + hc / 2), (W - 4.5, yg), (M1.x0 + M1.width / 2, yg), (M1.x0 + M1.width / 2, M1.y0 - .5)],
          pink, 0.8, dashes="[2.2 1.6] 0")
    text(P, W / 2, 8.0, [("γ", "i"), ("-gate: skip M1-C, RoMa, M2 and M3 when the predicted spread ≤ ", "r"), ("γ", "i"), (" = 50 m", "r")],
         color=(0.35, 0.38, 0.45), align="center")
    text(P, ml, yb + 9.5, [("Output per frame: ", "b"), ("position · heading · 90% radius · ", "r"), ("accept", "s", (0.0, 0.52, 0.30)),
                           (" / ", "r"), ("reject", "s", (0.80, 0.10, 0.10))])
    ob = fitz.Rect(W - mr - 136, yb, W - mr - 1, yb + 14)
    P.draw_rect(ob, color=(0.278, 0.333, 0.412), fill=(0.945, 0.961, 0.976), width=0.7, radius=0.25)
    text(P, ob.x0 + ob.width / 2, yb + 9.5, [("RoMa v2 between frames → odometry", "r")], align="center")
    arrow(P, [(M4.x0 + M4.width / 2, ob.y0), (M4.x0 + M4.width / 2, M4.y1 + .5)], (0.278, 0.333, 0.412), 1.0, head=2.6)
    o.save(OUT / "fig2.pdf", garbage=4, deflate=True)

    # ---- Şekil 1: tek sıra (girdi | tek kare örnekleri | filtre), bütün yazılar 7 pt
    src1 = fitz.open(fig1_src)
    s1 = cleaned(src1, boxes=[(4.5, 22.5, 39.2, 31.3), (81.3, 23.6, 107.4, 32.6), (187.9, 23.6, 212.2, 32.6), (101.2, 107.8, 162.0, 124.3),
                              (201.2, 42.0, 275.1, 58.5), (306.1, 24.0, 355.7, 47.3), (317.4, 114.4, 379.2, 124.3)])
    sc, Y0, NY = 1.02, 16.0, 21.4
    grey, green, red, blue, trk, edge = (0.58, 0.639, 0.722), (0.02, 0.55, 0.34), (0.86, 0.15, 0.15), (0.114, 0.435, 0.82), (0.612, 0.639, 0.686), (0.58, 0.639, 0.722)
    img, icon = fitz.Rect(3.4, 21.6, 66.8, 69.1), fitz.Rect(3.4, 89.3, 39.4, 125.3)
    SFc, SQc = fitz.Rect(79.6, NY, 290.2, 125.5), fitz.Rect(303.5, NY, 393.2, 125.5)
    XIN, WIN = 0.0, img.width * sc; XSF = WIN + 9; XSQ = XSF + SFc.width * sc + 9
    sf = lambda xn, yn: (XSF + (xn - SFc.x0) * sc, Y0 + (yn - NY) * sc)
    sq = lambda xn, yn: (XSQ + (xn - SQc.x0) * sc, Y0 + (yn - NY) * sc)

    def tbox(P, x0, y0, lines, w):
        P.draw_rect(fitz.Rect(x0, y0, x0 + w, y0 + len(lines) * 8.3 + 2.2), color=edge, fill=(1, 1, 1), width=0.4, radius=0.15)
        for i, ln in enumerate(lines):
            text(P, x0 + w / 2, y0 + 1.2 + 8.3 * (i + .78), ln, align="center")

    o = fitz.open(); P = o.new_page(width=390, height=Y0 + 105.8 + 2)
    for x0, w, col, t in ((XIN, WIN, slate, "INPUT · no GNSS"), (XSF, SFc.width * sc, (0.031, 0.569, 0.698), "SINGLE FRAME · M1-C → RoMa v2 → M2 → M3"),
                          (XSQ, SQc.width * sc, pink, "SEQUENCE · M4 filter")):
        P.draw_rect(fitz.Rect(x0, .5, x0 + w, 12), color=col, fill=col, width=0.1, radius=0.2)
        text(P, x0 + 3.5, 8.6, [(t, "b")], color=(1, 1, 1))
    P.show_pdf_page(fitz.Rect(XIN, Y0, XIN + WIN, Y0 + img.height * sc), s1, 0, clip=img)
    yI = Y0 + img.height * sc + 11.5
    P.show_pdf_page(fitz.Rect(XIN, yI, XIN + icon.width * sc, yI + icon.height * sc), s1, 0, clip=icon)
    P.show_pdf_page(fitz.Rect(XSF, Y0, XSF + SFc.width * sc, Y0 + SFc.height * sc), s1, 0, clip=SFc)
    P.show_pdf_page(fitz.Rect(XSQ, Y0, XSQ + SQc.width * sc, Y0 + SQc.height * sc), s1, 0, clip=SQc)
    P.draw_rect(fitz.Rect(XIN + 1.3, Y0 + 1.3, XIN + 48.3, Y0 + 10.8), color=slate, fill=slate, width=0.1, radius=0.15)
    text(P, XIN + 3.8, Y0 + 8.6, [("drone frame", "b")], color=(1, 1, 1))
    text(P, XIN, Y0 + img.height * sc + 8.0, [("+ north-up tile", "r")])
    text(P, XIN + (34.4 - icon.x0) * sc, yI + (95.3 - icon.y0) * sc, [("N", "b")], align="center")
    text(P, XIN + icon.width * sc + 3, yI + 10, [("near the", "r")]); text(P, XIN + icon.width * sc + 3, yI + 18.5, [("prior", "r")])
    for (xn, yn), w, col, t in (((81.3, 23.6), 33, green, "ACCEPT"), ((187.9, 23.6), 31, red, "REJECT")):
        x, y = sf(xn, yn); P.draw_rect(fitz.Rect(x, y, x + w, y + 9.5), color=col, fill=col, width=0.1, radius=0.15)
        text(P, x + 2.4, y + 7.2, [(t, "b")], color=(1, 1, 1))
    for xn in (176.2, 282.75):
        x, y = sf(xn, 29.8); text(P, x, y - .3, [("N", "b")], align="center")
    for (xn, yn), t in (((83.7, 108.7), "50 m"), ((191.9, 115.6), "100 m")):
        x, y = sf(xn, yn); text(P, x, y, [(t, "r")])
    aR, aB = sf(183.4, 125.3)
    tbox(P, aR - 86.4, aB - 22.0, [[("error 29.6 m, inside the", "r")], [("118 m confidence circle", "r")]], 83.4)
    rL, _ = sf(186.3, 0); rR, _ = sf(290.0, 0); _, rT = sf(0, 42.0)
    tbox(P, rL + (rR - rL - 89.3) / 2, rT - 3, [[("S", "i"), (" = −7.6 < ", "r"), ("τ", "i"), (" = −4.8:", "r")],
                                              [("“no match” (error 388 m)", "r")]], 89.3)
    lx, ly = sq(305.3, 23.6)
    P.draw_rect(fitz.Rect(lx, ly, lx + 68, ly + 28), color=edge, fill=(1, 1, 1), width=0.6, radius=0.12)
    for i, (t, kind) in enumerate((("GPS track", "g"), ("filter estimate", "f"), ("90% region", "c"))):
        yy = ly + 6.5 + i * 8.2
        if kind == "c":
            P.draw_circle(fitz.Point(lx + 8.5, yy - 2.2), 2.6, color=blue, fill=(0.85, 0.89, 0.95), width=0.7)
        else:
            P.draw_line(fitz.Point(lx + 3, yy - 2.2), fitz.Point(lx + 14, yy - 2.2), color=trk if kind == "g" else blue, width=2.4 if kind == "g" else 0.9)
        text(P, lx + 17, yy, [(t, "r")])
    x, y = sq(365.6, 110.8); text(P, x + (14.1 * sc - width([("500 m", "r")])) / 2, y, [("500 m", "r")])
    bx0, by1 = sq(303.7, 125.3); bx1, _ = sq(393.0, 0)
    tbox(P, bx0 + (bx1 - bx0 - 87) / 2, by1 - 13.0, [[("AerialVL A05, 83 frames", "r")]], 87)
    ya = Y0 + (73.4 - NY) * sc
    arrow(P, [(WIN + 1.5, ya), (XSF - 1.5, ya)], grey, 1.2)
    arrow(P, [(XSF + SFc.width * sc + 1.5, ya), (XSQ - 1.5, ya)], grey, 1.2)
    o.save(OUT / "fig1.pdf", garbage=4, deflate=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--schematics", action="store_true", help="Şekil 1 ve 2'yi de üret (pymupdf gerekir)")
    ap.add_argument("--fig1-src", type=Path, default=ROOT / "docs/sekil_kaynak/tmlr_fig1.pdf")
    ap.add_argument("--fig2-src", type=Path, default=ROOT / "docs/sekil_kaynak/tmlr_fig2.pdf")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in (("fig3", fig3), ("fig4", fig4)):
        f = make(); f.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None}); plt.close(f)
    if a.schematics:
        schematics(a.fig1_src, a.fig2_src)
    print(f"→ {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
