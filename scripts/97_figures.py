"""Makale/rapor şekilleri — 96_export_figdata.py paketinden (figdata/), Türkçe ve İngilizce.

    python scripts/97_figures.py                 # → figures/tr/*.pdf|png, figures/en/*.pdf|png
    python scripts/97_figures.py --only 4 5      # yalnız bazı şekiller
    python scripts/97_figures.py --lang en

Yeni deney yok: sayılar paketteki tablolardan, belgelerdeki tanımlarla (docs/faz6_test.md, F6-3):
başarı@k = kabul ∧ hata ≤ k; medyan hata tüm pozitiflerde, konum üretilemeyen kare = ∞; GA = 50 karelik bloklarda
küme bootstrap (B = 2000, tohum 0). Şekil 1–3 ve 7 UAV-VisLoc görüntüsü içerir → figures/ depoya girmez.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import stats as ST

FD = ROOT / "figdata"
TEST = ["02", "03", "06"]
REGIONS = ["01", "02", "03", "04", "05", "06", "08", "09", "10", "11"]

# Renkler: dataviz referans paleti, ilk üç kategorik yuva (tüm çiftlerde CVD/normal görüş geçer; kontrast
# uyarısı → seriler doğrudan etiketlenir). Metin mürekkepleri seriden ayrı.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"     # mavi, turuncu, yeşil-mavi
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
HALO = [pe.withStroke(linewidth=3, foreground="white")]
HALO_DARK = [pe.withStroke(linewidth=2.6, foreground=INK)]
HALO_THIN = [pe.withStroke(linewidth=2.0, foreground="white")]
HALO_THIN_DARK = [pe.withStroke(linewidth=2.2, foreground=INK)]

T = {
    "tr": {
        "train": "eğitim", "calib": "kalibrasyon", "test": "test",
        "terrain": {"kent": "kent", "tarım": "tarım", "dağlık": "dağlık"},
        "rows": {"1": "RoMa v2 (0°) + RANSAC", "2": "4 yön + en çok inlier", "3": "4 yön + en düşük entropi",
                 "4": "+ M1-C (yön)", "5": "+ M2 (oylama hacmi)", "6": "+ M3 (conformal)", "7": "+ M4 (filtre)"},
        "phase6": "Faz 6 (birincil)", "phase8": "Faz 8 (ikinci değerlendirme)",
        "succ": "Başarı@25 (kabul ∧ hata ≤ 25 m)", "far": "Yanlış kabul oranı (FAR-neg)", "med": "Medyan hata (m)",
        "alpha": "hedef α = 0,05", "na": "yok",
        "cdf_x": "Konum hatası (m)", "cdf_y": "Hatası ≤ x olan pozitif karelerin oranı",
        "cdf_title": "Konum hatası dağılımı — test, tüm pozitif kareler (Faz 6)",
        "radius": "Güven yarıçapı q̂·σ̂ (m)", "error": "Konum hatası (m)",
        "cov": "kapsama {c} (hedef ≥ 0,88)\nkabul edilen pozitif: {n}",
        "covered": "hata ≤ yarıçap", "notcov": "hata > yarıçap",
        "gt": "gerçek konum (GPS)", "gt_fp": "gerçek ayak izi", "pred": "tahmin", "circle": "güven dairesi",
        "heat": "oylama hacmi", "drone": "Drone karesi", "tile": "Uydu karosu",
        "accepted": "KABUL", "rejected": "RET", "err": "hata {e} m", "rad": "yarıçap {r} m",
        "flight_gt": "gerçek yol", "flight_single": "tek kare (M3 kabul)", "flight_filter": "filtre (M4)",
        "particles": "parçacıklar", "start": "başlangıç",
        "time_x": "Kare", "time_y": "Konum hatası (m)", "single": "tek kare (satır 6)", "filter": "filtre (satır 7)",
        "med_short": "medyan", "km": "km", "north": "K",
        "region": "Bölge", "phase": "Faz",
    },
    "en": {
        "train": "train", "calib": "calibration", "test": "test",
        "terrain": {"kent": "urban", "tarım": "farmland", "dağlık": "mountainous"},
        "rows": {"1": "RoMa v2 (0°) + RANSAC", "2": "4 rotations + max inliers", "3": "4 rotations + min entropy",
                 "4": "+ M1-C (heading)", "5": "+ M2 (voting volume)", "6": "+ M3 (conformal)", "7": "+ M4 (filter)"},
        "phase6": "Phase 6 (primary)", "phase8": "Phase 8 (second evaluation)",
        "succ": "Success@25 (accepted ∧ error ≤ 25 m)", "far": "False acceptance rate (FAR-neg)",
        "med": "Median error (m)", "alpha": "target α = 0.05", "na": "n/a",
        "cdf_x": "Localization error (m)", "cdf_y": "Fraction of positive frames with error ≤ x",
        "cdf_title": "Localization error distribution — test, all positive frames (Phase 6)",
        "radius": "Confidence radius q̂·σ̂ (m)", "error": "Localization error (m)",
        "cov": "coverage {c} (target ≥ 0.88)\naccepted positives: {n}",
        "covered": "error ≤ radius", "notcov": "error > radius",
        "gt": "ground truth (GPS)", "gt_fp": "true footprint", "pred": "estimate", "circle": "confidence circle",
        "heat": "voting volume", "drone": "Drone frame", "tile": "Satellite tile",
        "accepted": "ACCEPTED", "rejected": "REJECTED", "err": "error {e} m", "rad": "radius {r} m",
        "flight_gt": "true path", "flight_single": "single frame (M3 accepted)", "flight_filter": "filter (M4)",
        "particles": "particles", "start": "start",
        "time_x": "Frame", "time_y": "Localization error (m)", "single": "single frame (row 6)",
        "filter": "filter (row 7)", "med_short": "median", "km": "km", "north": "N",
        "region": "Region", "phase": "Phase",
    },
}


# ---------------------------------------------------------------- yardımcılar
def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220,
        "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def num(x: float, lang: str, nd: int = 2) -> str:
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if lang == "tr" else s


def fmt_axis(lang: str, nd: int | None = None):
    def f(v, _):
        if nd is None:
            s = f"{v:g}"
        else:
            s = f"{v:.{nd}f}"
        return s.replace(".", ",") if lang == "tr" else s
    return FuncFormatter(f)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("  yazıldı:", (out / name).relative_to(ROOT))


def image_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scale_bar(ax, m_per_px: float, img_px: int, lang: str, frac: float = 0.25, north: bool = True) -> None:
    """Sol altta yuvarlak uzunlukta ölçek çubuğu + kuzey oku (görüntüler kuzey-yukarı)."""
    target = frac * img_px * m_per_px
    nice = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000]
    L = max([n for n in nice if n <= target] or [nice[0]])
    lpx = L / m_per_px
    x0, y0 = 0.05 * img_px, 0.94 * img_px
    ax.plot([x0, x0 + lpx], [y0, y0], color="white", lw=2.2, solid_capstyle="butt", path_effects=HALO_DARK)
    lab = f"{L / 1000:g} {T[lang]['km']}" if L >= 1000 else f"{L} m"
    if lang == "tr":
        lab = lab.replace(".", ",")
    ax.text(x0 + lpx / 2, y0 - 0.025 * img_px, lab, color="white", ha="center", va="bottom", fontsize=6.5,
            path_effects=HALO_DARK)
    if not north:
        return
    xn = 0.93 * img_px
    ax.annotate("", xy=(xn, 0.86 * img_px), xytext=(xn, 0.95 * img_px),
                arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.2, "path_effects": HALO_DARK})
    ax.text(xn, 0.845 * img_px, T[lang]["north"], color="white", ha="center", va="bottom", fontsize=6.5,
            fontweight="bold", path_effects=HALO_DARK)


def region_meta() -> pd.DataFrame:
    p = pd.read_csv(FD / "tables/pairs_v1.csv", dtype={"region": str},
                    usecols=["region", "split", "terrain"])
    return p.groupby("region")[["split", "terrain"]].first()


def load_long(phase: int) -> pd.DataFrame:
    f = FD / ("tables/ablation_long_test.csv" if phase == 6 else "tables/faz8_ablation_long_test.csv")
    return pd.read_csv(f, dtype={"row": str, "region": str})


def row_stats(L: pd.DataFrame, B: int = 2000) -> dict:
    """Belgedeki tanımlarla: başarı@25 [GA], FAR-neg, medyan hata (NaN = ∞), çağrı/kare."""
    out = {}
    for r, g in L.groupby("row"):
        p = g[g.is_pos]
        ok = (p.accept.to_numpy(bool) & (p.err_m.fillna(np.inf).to_numpy() <= 25))
        _, lo, hi = ST.cluster_bootstrap_ci(lambda i, o=ok: o[i].mean(), p.block.to_numpy(), B=B, seed=0)
        neg = g[~g.is_pos]
        out[r] = {"succ25": float(ok.mean()), "ci": (lo, hi),
                  "far": float(neg.accept.mean()) if len(neg) else np.nan,
                  "med": float(np.median(p.err_m.fillna(np.inf))), "calls": float(p.calls.mean())}
    return out


# ---------------------------------------------------------------- Şekil 1: veri kümesi genel görünümü
def fig1_overview(lang: str, out: Path) -> None:
    meta = region_meta()
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 3.6))
    for ax, rid in zip(axs.ravel(), REGIONS, strict=True):
        img = plt.imread(FD / f"overview/{rid}.jpg")
        js = json.loads((FD / f"overview/{rid}.json").read_text(encoding="utf-8"))
        df = pd.read_csv(FD / f"overview/{rid}.csv")
        px, size = js["px"], js["size_m"]
        x = (df.e / size + 0.5) * px
        y = (0.5 - df.n / size) * px
        ax.imshow(img, extent=(0, px, px, 0))
        ax.plot(x, y, color=C1, lw=0.75, path_effects=HALO_THIN)
        ax.plot(x.iloc[0], y.iloc[0], "o", ms=3.5, color="white", mec=INK, mew=0.8)
        ax.set_xlim(0, px)
        ax.set_ylim(px, 0)
        image_axis(ax)
        m = meta.loc[rid]
        sp = T[lang][m.split]
        ax.set_title(f"{rid} · {T[lang]['terrain'][m.terrain]}\n{sp}", fontsize=6.5, linespacing=1.1,
                     color=INK if m.split != "test" else C1, loc="left", pad=2)
        scale_bar(ax, size / px, px, lang, frac=0.3, north=False)       # kuzey-yukarı: şekil açıklamasında
    fig.subplots_adjust(wspace=0.04, hspace=0.28)
    save(fig, out, "fig1_dataset_overview")


# ---------------------------------------------------------------- Şekil 2: örnek kareler
def example_row(axd, axt, pid: str, lang: str) -> None:
    js = json.loads((FD / f"examples/{pid}.json").read_text(encoding="utf-8"))
    z = np.load(FD / f"examples/{pid}.npz")
    dec = js["decision"]
    drone = plt.imread(FD / f"examples/{pid}_drone.jpg")
    tile = plt.imread(FD / f"examples/{pid}_tile.jpg")
    tp, mpp, cp = js["tile_px"], js["mpp"], js["cell_px"]

    axd.imshow(drone)
    image_axis(axd)
    axt.imshow(tile, extent=(0, tp, tp, 0))
    pxy = z["pxy"].astype(float)
    n = pxy.shape[0]
    a = np.sqrt(np.clip(pxy / max(pxy.max(), 1e-12), 0, 1))           # tek renk tonu, yoğunluk = saydamlık
    rgba = np.zeros((n, n, 4))
    rgba[..., :3] = matplotlib.colors.to_rgb(C2)
    rgba[..., 3] = 0.85 * a
    axt.imshow(rgba, extent=(0, n * cp, n * cp, 0), interpolation="bilinear")
    fp = z["footprint"]
    axt.add_patch(Polygon(fp, closed=True, fill=False, ec=C3, lw=1.3, path_effects=HALO))
    gx, gy = js["gt_xy"]
    axt.plot(gx, gy, "o", ms=5, color=C3, mec="white", mew=0.9)
    px_, py_ = dec["xy"]
    acc = bool(dec["accept"])
    if acc:
        axt.add_patch(Circle((px_, py_), dec["radius_m"] / mpp, fill=False, ec=C1, lw=1.2, ls="-",
                             path_effects=HALO))
    axt.plot(px_, py_, "X" if acc else "x", ms=7, color=C1, mec="white" if acc else None,
             mew=0.8 if acc else 2.0, path_effects=None if acc else HALO)
    axt.set_xlim(0, tp)
    axt.set_ylim(tp, 0)
    image_axis(axt)
    scale_bar(axt, mpp, tp, lang, frac=0.22)
    tr = T[lang]
    state = tr["accepted"] if acc else tr["rejected"]
    lines = [f"{state} · {tr['err'].format(e=num(js['err_m'], lang, 0))}"]
    if acc:
        lines.append(tr["rad"].format(r=num(dec["radius_m"], lang, 0)))
    axt.text(0.98, 0.98, "\n".join(lines), transform=axt.transAxes, ha="right", va="top", fontsize=6.8,
             color=INK, bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "none", "alpha": 0.9})
    axd.text(0.02, 0.96, f"{js['region']} · {tr['terrain'][js['terrain']]}", transform=axd.transAxes,
             ha="left", va="top", fontsize=6.8, color=INK,
             bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "none", "alpha": 0.9})


def fig2_examples(lang: str, out: Path, pids: list[str], name: str) -> None:
    tr = T[lang]
    n = len(pids)
    row_h = 7.2 / 2.53                                         # karo genişliği = satır yüksekliği (kare)
    fig = plt.figure(figsize=(7.2, n * row_h * 1.06 + 0.45))
    gs = fig.add_gridspec(n, 2, width_ratios=[1.5, 1.0], wspace=0.03, hspace=0.06,
                          left=0.0, right=1.0, top=1 - 0.2 / (n * row_h * 1.06 + 0.45),
                          bottom=0.35 / (n * row_h * 1.06 + 0.45))
    for i, pid in enumerate(pids):
        axd, axt = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        example_row(axd, axt, pid, lang)
        if i == 0:
            axd.set_title(tr["drone"], fontsize=8)
            axt.set_title(tr["tile"], fontsize=8)
    h = [plt.Line2D([], [], color=C3, lw=1.3, label=tr["gt_fp"]),
         plt.Line2D([], [], marker="o", ls="", ms=5, color=C3, mec="white", label=tr["gt"]),
         plt.Line2D([], [], marker="X", ls="", ms=6, color=C1, mec="white", label=tr["pred"]),
         plt.Line2D([], [], color=C1, lw=1.2, label=tr["circle"]),
         matplotlib.patches.Patch(color=C2, alpha=0.7, label=tr["heat"])]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4,
               columnspacing=1.2)
    save(fig, out, name)


# ---------------------------------------------------------------- Şekil 3: test uçuşları
def official_flight(rid: str) -> pd.DataFrame:
    """Resmî Faz 6 satır 7 sonucu (h4_test_7.csv; docs/faz6_test.md ile aynı sayılar). flights/*.csv prototipin
    γ'lı oynatmasıdır ve 02'de farklı sonuç verir → şekillerde kullanılmaz."""
    H = pd.read_csv(FD / "tables/h4_test_7.csv", dtype={"region": str})
    return H[H.region == rid].sort_values("num").reset_index(drop=True)


def flight_panel(ax, rid: str, lang: str, show_legend: bool) -> None:
    tr = T[lang]
    bm = json.loads((FD / f"basemaps/{rid}.json").read_text(encoding="utf-8"))
    img = plt.imread(FD / f"basemaps/{rid}.jpg")
    df = official_flight(rid)
    px, size = bm["px"], bm["size_m"]

    def to_px(e, n_):
        return (np.asarray(e) - bm["e_c"]) / size * px + px / 2, px / 2 - (np.asarray(n_) - bm["n_c"]) / size * px

    ax.imshow(img, extent=(0, px, px, 0))
    st = df.started.astype(bool)
    fx, fy = to_px(df.e7.where(st), df.n7.where(st))
    ax.plot(fx, fy, color=C1, lw=0.8, path_effects=HALO_THIN, label=tr["flight_filter"], zorder=3)
    gx, gy = to_px(df["ge"], df["gn"])
    ax.plot(gx, gy, color="white", lw=0.9, path_effects=HALO_THIN_DARK, label=tr["flight_gt"], zorder=4)
    acc = df.accept.astype(bool)
    sx, sy = to_px(df.e6[acc], df.n6[acc])
    ax.plot(sx, sy, "o", ms=2.4, color=C2, mec="white", mew=0.35, ls="", label=tr["flight_single"], zorder=5)
    ax.plot(gx[0], gy[0], "o", ms=4, color="white", mec=INK, mew=0.9, zorder=7)
    ax.set_xlim(0, px)
    ax.set_ylim(px, 0)
    image_axis(ax)
    scale_bar(ax, size / px, px, lang, frac=0.25)
    meta = region_meta().loc[rid]
    ax.set_title(f"{rid} · {tr['terrain'][meta.terrain]}", fontsize=8)
    if show_legend:
        h, lab = ax.get_legend_handles_labels()
        order = [lab.index(tr["flight_gt"]), lab.index(tr["flight_single"]), lab.index(tr["flight_filter"])]
        ax.figure.legend([h[k] for k in order], [lab[k] for k in order], loc="lower center", ncol=3,
                         bbox_to_anchor=(0.5, -0.02), markerscale=2.0, handletextpad=0.4, columnspacing=1.6)


def fig3_flights(lang: str, out: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75))
    for i, (ax, rid) in enumerate(zip(axs, TEST, strict=True)):
        flight_panel(ax, rid, lang, show_legend=(i == 0))
    fig.subplots_adjust(wspace=0.04)
    save(fig, out, "fig3_test_flights")


# ---------------------------------------------------------------- Şekil 4: ablasyon (Faz 6 ve Faz 8)
def fig4_ablation(lang: str, out: Path, st6: dict, st8: dict) -> None:
    tr = T[lang]
    rows = ["1", "2", "3", "4", "5", "6", "7"]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    off = 0.17
    for st, col, dy, lab in ((st6, C1, +off, tr["phase6"]), (st8, C2, -off, tr["phase8"])):
        s = np.array([st[r]["succ25"] for r in rows])
        lo = np.array([st[r]["ci"][0] for r in rows])
        hi = np.array([st[r]["ci"][1] for r in rows])
        axs[0].hlines(y + dy, lo, hi, color=col, lw=1.4, alpha=0.55)
        axs[0].plot(s, y + dy, "o", ms=4.5, color=col, mec="white", mew=0.7, label=lab, zorder=3)
        far = np.array([st[r]["far"] for r in rows])
        axs[1].plot(far, y + dy, "o", ms=4.5, color=col, mec="white", mew=0.7, zorder=3)
        med = np.array([st[r]["med"] for r in rows])
        axs[2].plot(med, y + dy, "o", ms=4.5, color=col, mec="white", mew=0.7, zorder=3)
    # değer etiketleri (seçici: Faz 6 ve Faz 8 farklıysa ikisi, aynıysa tek)
    for i, r in enumerate(rows):
        a, b = st6[r]["succ25"], st8[r]["succ25"]
        axs[0].text(max(st6[r]["ci"][1], st8[r]["ci"][1]) + 0.012, y[i], num(a, lang, 3) if abs(a - b) < 5e-4
                    else f"{num(a, lang, 3)} / {num(b, lang, 3)}", va="center", fontsize=6.3, color=INK2)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([f"{r}  {tr['rows'][r]}" for r in rows])
    axs[0].set_xlim(0.15, 0.68)
    axs[0].set_xlabel(tr["succ"])
    axs[0].xaxis.set_major_formatter(fmt_axis(lang, 1))
    axs[1].axvline(0.05, color=INK2, lw=0.8, ls="--")
    axs[1].text(0.054, y[3], tr["alpha"], fontsize=6.3, color=INK2, va="center", rotation=90)
    axs[1].text(0.02, y[-1], tr["na"], fontsize=6.5, color=INK2, va="center")
    axs[1].set_xlim(0, 0.17)
    axs[1].set_xlabel(tr["far"])
    axs[1].xaxis.set_major_formatter(fmt_axis(lang, 2))
    axs[2].set_xscale("log")
    axs[2].set_xlim(15, 700)
    axs[2].xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    axs[2].xaxis.set_minor_formatter(NullFormatter())
    axs[2].xaxis.set_major_formatter(fmt_axis(lang))
    axs[2].set_xlabel(tr["med"])
    for ax in axs:
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for yy in y[::2]:
            ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f6", zorder=0, lw=0)
    axs[0].set_ylim(-0.6, len(rows) - 0.4)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.55, 0.97))
    fig.subplots_adjust(wspace=0.08)
    save(fig, out, "fig4_ablation")


# ---------------------------------------------------------------- Şekil 5: hata CDF
def fig5_cdf(lang: str, out: Path, L6: pd.DataFrame) -> None:
    tr = T[lang]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    xs = np.logspace(0, np.log10(3000), 400)
    for r, col in (("2", C2), ("6", C3), ("7", C1)):
        e = L6[(L6.row == r) & L6.is_pos].err_m.fillna(np.inf).to_numpy()
        cdf = np.array([(e <= x).mean() for x in xs])
        ax.plot(xs, cdf, color=col, lw=1.8, label=f"{r}  {tr['rows'][r]}")
        k = np.searchsorted(xs, 120)
        ax.text(xs[k], cdf[k] + 0.025, r, color=INK, fontsize=6.8, fontweight="bold", ha="center", va="bottom",
                path_effects=HALO_THIN)
    ax.axvline(25, color=INK2, lw=0.8, ls="--")
    ax.text(26.5, 0.02, "25 m", fontsize=6.3, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(fmt_axis(lang))
    ax.yaxis.set_major_formatter(fmt_axis(lang, 1))
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel(tr["cdf_x"])
    ax.set_ylabel(tr["cdf_y"])
    ax.set_title(tr["cdf_title"], fontsize=7)
    ax.legend(loc="lower right", handlelength=1.6)
    save(fig, out, "fig5_error_cdf")


# ---------------------------------------------------------------- Şekil 6: conformal güven yarıçapı
def fig6_conformal(lang: str, out: Path, L6: pd.DataFrame, L8: pd.DataFrame) -> None:
    tr = T[lang]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, sharex=True)
    for ax, L, title in ((axs[0], L6, tr["phase6"]), (axs[1], L8, tr["phase8"])):
        g = L[(L.row == "6") & L.is_pos & L.accept.astype(bool)]
        r, e = g.radius_m.to_numpy(float), g.err_m.to_numpy(float)
        cov = e <= r
        ax.plot(r[cov], e[cov], "o", ms=2.0, color=C1, alpha=0.45, mew=0, label=tr["covered"])
        ax.plot(r[~cov], e[~cov], "o", ms=2.4, color=C2, alpha=0.8, mew=0, label=tr["notcov"])
        lim = (40, 3000)
        ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(0.5, 5000)
        ax.xaxis.set_major_formatter(fmt_axis(lang))
        ax.yaxis.set_major_formatter(fmt_axis(lang))
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_xlabel(tr["radius"])
        ax.text(0.03, 0.97, tr["cov"].format(c=num(cov.mean(), lang, 3), n=len(g)), transform=ax.transAxes,
                ha="left", va="top", fontsize=6.6, color=INK,
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": GRID})
        ax.text(1800, 1100, "y = x", fontsize=6.3, color=INK2, ha="left", va="top")
    axs[0].set_ylabel(tr["error"])
    axs[1].legend(loc="lower right", markerscale=2.5, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.06)
    save(fig, out, "fig6_conformal_radius")


# ---------------------------------------------------------------- Şekil 7: uçuş boyunca hata
def fig7_flight_error(lang: str, out: Path) -> None:
    tr = T[lang]
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.4), sharey=True)
    for ax, rid in zip(axs, TEST, strict=True):
        df = official_flight(rid)
        ax.plot(df.num, df.err6, color=C2, lw=0.8, alpha=0.9, label=tr["single"])
        ax.plot(df.num, df.err7, color=C1, lw=1.3, label=tr["filter"])
        m6, m7 = np.median(df.err6), np.median(df.err7)
        ax.set_yscale("log")
        ax.set_ylim(1, 5000)
        ax.yaxis.set_major_formatter(fmt_axis(lang))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlim(df.num.min(), df.num.max())
        meta = region_meta().loc[rid]
        ax.set_title(f"{rid} · {tr['terrain'][meta.terrain]} — {tr['med_short']}: "
                     f"{tr['single']} {num(m6, lang, 0)} m, {tr['filter']} {num(m7, lang, 0)} m", fontsize=7.5)
    axs[1].set_ylabel(tr["time_y"])
    axs[-1].set_xlabel(tr["time_x"])
    fig.subplots_adjust(hspace=0.55, top=0.9)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.935))
    save(fig, out, "fig7_flight_error")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="*", default=["tr", "en"], choices=["tr", "en"])
    ap.add_argument("--only", nargs="*", type=int, default=None)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    if not FD.exists():
        sys.exit("figdata/ yok: önce 96_export_figdata.py (sunucuda) → figdata.zip'i depo köküne açın")
    setup_style()
    want = set(a.only) if a.only else {1, 2, 3, 4, 5, 6, 7}
    L6, L8 = load_long(6), load_long(8)
    st6 = st8 = None
    if 4 in want:
        st6, st8 = row_stats(L6), row_stats(L8)
        for r in st6:
            print(f"  satır {r}: başarı@25 {st6[r]['succ25']:.3f} [{st6[r]['ci'][0]:.3f}; {st6[r]['ci'][1]:.3f}] "
                  f"/ Faz 8 {st8[r]['succ25']:.3f}; medyan {st6[r]['med']:.0f} / {st8[r]['med']:.0f} m; "
                  f"FAR {st6[r]['far']:.3f} / {st8[r]['far']:.3f}")
    main_examples = ["03_0039_pos", "02_0484_pos", "06_0139_pos"]
    all_examples = sorted(p.stem for p in (FD / "examples").glob("*_pos.json"))
    for lang in a.lang:
        out = ROOT / a.out / lang
        print(f"== {lang}")
        if 1 in want:
            fig1_overview(lang, out)
        if 2 in want:
            fig2_examples(lang, out, main_examples, "fig2_examples")
            fig2_examples(lang, out, all_examples, "figS1_examples_all")
        if 3 in want:
            fig3_flights(lang, out)
        if 4 in want:
            fig4_ablation(lang, out, st6, st8)
        if 5 in want:
            fig5_cdf(lang, out, L6)
        if 6 in want:
            fig6_conformal(lang, out, L6, L8)
        if 7 in want:
            fig7_flight_error(lang, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
