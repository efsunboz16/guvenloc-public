"""Yayın revizyonu (madde 3) — AerialVL uçuşlarının yer ölçeği (m/piksel), eksik altimetre yerine. TEST KOŞUSU DEĞİL.

  python scripts/99_aerialvl_scale.py --validate     # UAV-VisLoc geliştirme bölgeleri: bilinen ölçekle karşılaştırma
  python scripts/99_aerialvl_scale.py --run          # AerialVL; yalnız ölçek kuralı commit edildikten SONRA

Kural: configs/aerialvl_prereg.yaml `scale`. Yalnız drone↔drone normalize çapraz korelasyon ve GPS yer değiştirmesi; RoMa, M1-C,
M2 ve uydu haritası KULLANILMAZ. Ölçek = GPS yer değiştirmesi (m) / görüntü kayması (piksel), uçuş başına medyan.
→ results/post/aerialvl_scale/{scale.json, scale.md, pairs.csv} (doğrulama: validate.md, validate.csv)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy import fft

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("results/post/aerialvl_scale")
DEV = ["01", "04", "05", "08", "09", "10", "11"]         # test bölgeleri (02, 03, 06) kullanılmaz


def en(lon0, lat0, lon1, lat1):
    return (lon1 - lon0) * 111320 * np.cos(np.radians(lat0)), (lat1 - lat0) * 110950


def prep(path: Path, width: int) -> tuple[np.ndarray, float]:
    """Gri, `width` genişliğe küçültülmüş, yerel ortalaması çıkarılmış ve yerel sapmaya bölünmüş görüntü."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    f = g.shape[1] / width
    g = cv2.resize(g, (width, round(g.shape[0] / f)), interpolation=cv2.INTER_AREA).astype(np.float32)
    s = width / 64
    d = g - cv2.GaussianBlur(g, (0, 0), s)
    return d / (np.sqrt(cv2.GaussianBlur(d * d, (0, 0), s)) + 1.0), f


def ncc_shift(a: Path, b: Path, width: int, min_overlap: float) -> tuple[float, float, float]:
    """Normalize çapraz korelasyonun (örtüşen alanda ortalama ve sapma ayrı) tepe kayması, özgün piksel; tepe değeri."""
    (x, f), (y, _) = prep(a, width), prep(b, width)
    x, y = (cv2.GaussianBlur(v, (0, 0), width / 512) for v in (x, y))
    h, w = x.shape
    shape = (fft.next_fast_len(2 * h), fft.next_fast_len(2 * w))
    one = np.ones_like(x)
    X, Y, X2, Y2, O = (fft.rfft2(v, shape) for v in (x, y, x * x, y * y, one))

    def cc(p, q):                                              # c[d] = Σ p(u) q(u + d)
        return fft.irfft2(np.conj(p) * q, shape)

    n = np.maximum(cc(O, O), 1)
    mx, my = cc(X, O) / n, cc(O, Y) / n
    var = (cc(X2, O) / n - mx ** 2) * (cc(O, Y2) / n - my ** 2)
    r = (cc(X, Y) / n - mx * my) / np.sqrt(np.maximum(var, 1e-6))
    r[n < min_overlap * h * w] = -1
    i, j = np.unravel_index(r.argmax(), r.shape)
    di, dj = (k if k < m / 2 else k - m for k, m in zip((i, j), shape, strict=True))
    return float(dj * f), float(di * f), float(r[i, j])


def measure(a: Path, b: Path, east: float, north: float, rule: dict) -> dict:
    """İki çözünürlükte kayma (özgün piksel), çözünürlükler arası göreli fark, ölçek ve ima edilen yön."""
    v, resp = [], []
    for w in rule["widths_px"]:
        dx, dy, r = ncc_shift(a, b, w, rule["min_overlap"])
        v.append((dx, dy))
        resp.append(r)
    (x0, y0), (x1, y1) = v[0], v[-1]
    px, dist = float(np.hypot(x0, y0)), float(np.hypot(east, north))
    # kamera hareketi = −görüntü kayması; görüntü üstü (−y) ileri: hareketin görüntüdeki açısı, yukarıdan saat yönünde
    ang_img = np.degrees(np.arctan2(-x0, y0))
    ang_map = np.degrees(np.arctan2(east, north))
    return {"dist_m": dist, "shift_px": px, "res_diff": float(np.hypot(x0 - x1, y0 - y1)) / max(px, 1e-6),
            "response": float(resp[0]), "m_per_px": dist / max(px, 1e-6), "heading": float((ang_map - ang_img) % 360)}


def circ_median(deg: np.ndarray) -> float:
    d = np.abs((deg[:, None] - deg[None] + 180) % 360 - 180)
    return float(deg[d.sum(1).argmin()])


def validity(d: pd.DataFrame, r: dict) -> np.ndarray:
    """Çözünürlükler tutarlı ve ima edilen yön uçuşun (dairesel) medyanına yakın."""
    ok = (d.res_diff <= r["max_res_diff"]).to_numpy()
    if not ok.any():
        return ok
    c = circ_median(d.heading.to_numpy()[ok])
    return ok & (np.abs((d.heading.to_numpy() - c + 180) % 360 - 180) <= r["max_heading_dev_deg"])


def run_jobs(jobs, rule) -> pd.DataFrame:
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda j: j[0] | measure(*j[1:], rule), jobs))
    return pd.DataFrame(res)


def summarize(d: pd.DataFrame) -> dict:
    s = d[d.valid].m_per_px                                   # satırlar zaman sırasında
    med = float(s.median())
    th = [float(x.median()) for x in (s.iloc[i] for i in np.array_split(np.arange(len(s)), 3)) if len(x)]
    return {"n_valid": len(s), "n_pairs": len(d), "m_per_px": med,
            "rel_iqr": float((s.quantile(0.75) - s.quantile(0.25)) / med) if len(s) else np.nan,
            "rel_drift": (max(th) - min(th)) / med if th else np.nan,
            "heading": circ_median(d[d.valid].heading.to_numpy()) if len(s) else np.nan}


def validate(rule: dict) -> int:
    sys.path.insert(0, str(ROOT))
    root = Path("data/UAV_VisLoc_dataset")
    ref = pd.read_csv("data/pairs/pairs_v1.csv", dtype={"region": str}).groupby("region").drone_m_per_px.median()
    jobs = []
    for r in DEV:
        c = pd.read_csv(root / r / f"{r}.csv")
        for i in np.unique(np.linspace(1, len(c) - 3, 60).round().astype(int)):     # 60: yöntemin yanlılığı
            a, b = c.iloc[i], c.iloc[i + 1]
            e, n = en(a.lon, a.lat, b.lon, b.lat)
            if np.hypot(e, n) < 20 or np.hypot(e, n) > 250:        # uçuş bandı değişimi
                continue
            jobs.append(({"seq": r, "i": int(i), "phi1": float(a.Phi1)}, root / r / "drone" / a.filename,
                         root / r / "drone" / b.filename, e, n))
    d = run_jobs(jobs, rule)
    d["valid"] = False
    L = ["# Ölçek yöntemi doğrulaması — UAV-VisLoc geliştirme bölgeleri", "",
         "| bölge | geçerli / çift | ölçek | referans (0,98·AGL/genişlik) | oran | göreli IQR |", "|---|---|---|---|---|---|"]
    for r, g in d.groupby("seq"):
        # yaw burada uçuş bandıyla değişir: yön denetimi yaw çıkarılarak
        h = g.assign(heading=(g.heading - g.phi1) % 360)
        d.loc[g.index, "valid"] = validity(h, rule)
        x = summarize(d.loc[g.index])
        L.append(f"| {r} | {x['n_valid']} / {x['n_pairs']} | {x['m_per_px']:.4f} | {ref[r]:.4f} | "
                 f"{x['m_per_px'] / ref[r]:.3f} | {x['rel_iqr']:.3f} |")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "validate.csv", index=False)
    (OUT / "validate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def run(rule: dict, root: Path) -> int:
    spec = importlib.util.spec_from_file_location("avl_fetch", ROOT / "scripts/99_aerialvl_fetch.py")
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    src = ft.SplitFile("images/VAL/")
    info = {i.filename: i for i in ft.zipfile.ZipFile(src).infolist()}
    allf, sel = ft.frames(list(info.values())), pd.read_csv(root / "selection.csv")

    def pairs_for(seq, frac):
        g, s = allf[allf.seq == seq].reset_index(drop=True), sel[sel.seq == seq].reset_index(drop=True)
        out = []
        for i in np.unique(np.round(frac * (len(s) - 2)).astype(int)):
            a = s.iloc[i]
            later = g[g.t_ms > a.t_ms]
            e, n = en(a.lon, a.lat, later.lon.to_numpy(), later.lat.to_numpy())
            k = int(np.flatnonzero(np.hypot(e, n) >= rule["baseline_m"])[0])
            out.append(({"seq": seq, "t0": int(a.t_ms), "t1": int(later.t_ms.iloc[k])}, root / a.file,
                        root / later.file.iloc[k], float(e[k]), float(n[k])))
        return out

    def get(jobs):
        need = sorted({str(p.relative_to(root)) for j in jobs for p in j[1:3]})
        with ThreadPoolExecutor(8) as ex:
            got = sum(ex.map(lambda f: ft.extract(src, info[f], root), need))
        print(f"{len(need)} kare gerekli, indirilen {got / 1e9:.2f} GB", flush=True)

    m = rule["anchors_per_sequence"]
    first, extra = np.linspace(0, 1, m), (np.arange(m - 1) + 0.5) / (m - 1)
    jobs = [j for s in sorted(sel.seq.unique()) for j in pairs_for(s, first)]
    get(jobs)
    d = run_jobs(jobs, rule)
    d["round"] = 1
    weak = [s for s, g in d.groupby("seq") if validity(g, rule).sum() < rule["min_valid_pairs"]]
    if weak:
        jobs = [j for s in weak for j in pairs_for(s, extra)]
        get(jobs)
        d = pd.concat([d, run_jobs(jobs, rule).assign(round=2)], ignore_index=True)
        d = d.drop_duplicates(["seq", "t0", "t1"], ignore_index=True)        # kısa uçuşta ara çapa = ilk çapa olabilir
    d = d.sort_values(["seq", "t0"], ignore_index=True)
    d["valid"] = False
    res = {}
    for s, g in d.groupby("seq"):
        d.loc[g.index, "valid"] = validity(g, rule)
        res[s] = summarize(d.loc[g.index])
        res[s]["status"] = "ok" if res[s]["n_valid"] >= rule["min_valid_pairs"] else "excluded"
        res[s]["per_frame_interpolation"] = bool(res[s]["rel_drift"] > rule["max_rel_drift"])
    L = ["# AerialVL uçuş ölçekleri (drone↔drone normalize çapraz korelasyon + GPS; RoMa ve harita kullanılmadı)", "",
         "| uçuş | geçerli / çift | m/piksel | ayak izi genişliği (m) | göreli IQR | kayma (üçte birlik) | görüntü üstünün yönü | durum |",
         "|---|---|---|---|---|---|---|---|"]
    for s, x in res.items():
        L.append(f"| {s} | {x['n_valid']} / {x['n_pairs']} | {x['m_per_px']:.4f} | {x['m_per_px'] * 2048:.0f} | "
                 f"{x['rel_iqr']:.3f} | {x['rel_drift']:.3f} | {x['heading']:.0f}° | {x['status']}"
                 f"{', ara değerleme' if x['per_frame_interpolation'] else ''} |")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "pairs.csv", index=False)
    (OUT / "scale.json").write_text(json.dumps({"rule": rule, "sequences": res}, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "scale.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--root", type=Path, default=Path("data/AerialVL"))
    a = ap.parse_args()
    rule = yaml.safe_load(Path("configs/aerialvl_prereg.yaml").read_text(encoding="utf-8"))["scale"]
    return validate(rule) if a.validate else run(rule, a.root)


if __name__ == "__main__":
    sys.exit(main())
