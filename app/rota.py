"""Uçuş rotası deneyleri (yalnızca deneme; kayıt/ön-kayıt yok).

Filtrenin (M4) girdisi her kare için sabit: tek kare ölçümü (meas, kabul/ret) ve ardışık kareler arası
drone↔drone hareketi (ileri m, sağ m, Δθ °; t−1 → t, t−1 karesinin çerçevesinde). Bu modül mevcut verilerle
(yeni RoMa hesabı olmadan) farklı rotalar kurar:

  orijinal        : veri setindeki sıra
  ters            : aynı yolu geri uç (hareketler tersine çevrilir)
  rastgele parça  : rastgele bir başlangıçtan, verilen uzunlukta parça
  rastgele atlama : her adımda 1..S kare atla (hareketler birleştirilir → daha seyrek, düzensiz adımlar)
  yeni rastgele rota : bölgedeki karelerden tamamen yeni bir yol (rastgele yürüyüş; kadraj boyuna göre komşu seç).
                    Her adımın drone↔drone hareketi RoMa v2 ile yeni hesaplanır (GPU; ilk seferde ≈ 0,5–1 s/adım),
                    sonuç results/rota_cache/ altına yazılır, tekrar çalıştırmada hazır gelir.

Ek olarak kare düşürme (uydu ölçümü yok sayılır) ve filtre tohumu/modu. Hareket birimi m4_filter.predict ile aynı:
dünya = ileri·(sin θ, cos θ) + sağ·(cos θ, −sin θ), sonra θ += Δθ.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

MODES = ["orijinal", "ters", "rastgele parça", "rastgele atlama", "yeni rastgele rota"]


def reverse_motion(mv):
    """t−1→t hareketinin tersi (t→t−1), t karesinin çerçevesinde. None → None."""
    if mv is None:
        return None
    f, r, dt = mv
    a = math.radians(dt)
    return (-r * math.sin(a) - f * math.cos(a), -r * math.cos(a) + f * math.sin(a), -dt)


def compose_motions(mvs):
    """Ardışık hareketleri (ilk karenin çerçevesinde) tek harekette birleştirir; biri None ise None."""
    if any(m is None for m in mvs):
        return None
    e = n = phi = 0.0
    for f, r, dt in mvs:
        p = math.radians(phi)
        e += f * math.sin(p) + r * math.cos(p)
        n += f * math.cos(p) - r * math.sin(p)
        phi += dt
    return (n, e, phi)        # ileri = kuzey bileşeni, sağ = doğu bileşeni (θ = 0 çerçevesi)


def make_route(n: int, motion: list, mode: str, rng: np.random.Generator, length: int = 200, smax: int = 4):
    """(sıra indeksleri, bu sıraya göre hareketler). motion[k] = k−1→k (orijinal sıra)."""
    if mode == "orijinal":
        idx = list(range(n))
        mot = list(motion)
    elif mode == "ters":
        idx = list(range(n - 1, -1, -1))
        mot = [None] + [reverse_motion(motion[n - k]) for k in range(1, n)]
    elif mode == "rastgele parça":
        length = int(np.clip(length, 2, n))
        a = int(rng.integers(0, n - length + 1))
        idx = list(range(a, a + length))
        mot = [None] + [motion[i] for i in idx[1:]]
    elif mode == "rastgele atlama":
        idx, mot = [0], [None]
        while idx[-1] < n - 1:
            j = min(idx[-1] + int(rng.integers(1, smax + 1)), n - 1)
            mot.append(compose_motions([motion[m] for m in range(idx[-1] + 1, j + 1)]))
            idx.append(j)
    else:
        raise ValueError(mode)
    return idx, mot


# ----------------------------------------------------------------------------- yeni rastgele rota

CACHE = Path("results/rota_cache")
PROGRESS = None          # rota_app, gr.Progress'i buraya koyar (önbelleğe girmez)
_MATCHER = None


def _matcher():
    global _MATCHER
    if _MATCHER is None:
        import json

        import core as C

        from guvenloc.matcher import Matcher
        rc = json.loads(C.PARAMS.read_text(encoding="utf-8"))["romav2"]
        _MATCHER = (Matcher(setting=rc["setting"], sigma_scale=rc["sigma_scale_matcher"], seed=0), rc["n_matches"])
    return _MATCHER


def _read_rgb(path):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _motion_from_ms(ms, ransac_px: float = 5.0) -> dict:
    """scripts/70_m4_sequences.seq_motion ile aynı hesap (t → t+1 homografisinden ileri/sağ px ve Δθ)."""
    from guvenloc import baselines as B
    out = {"n_inliers": 0, "fwd_px": float("nan"), "right_px": float("nan"), "dtheta": float("nan")}
    fit = B.fit_homography(ms, ransac_px=ransac_px)
    out["n_inliers"] = int(fit["n_inliers"])
    if fit["H"] is None:
        return out
    w, h = ms.meta["drone_wh"]
    c = np.array([[(w - 1) / 2, (h - 1) / 2]])
    try:
        Hi = np.linalg.inv(fit["H"])
    except np.linalg.LinAlgError:
        return out
    cp = B.project(Hi, c)[0]
    d = cp - c[0]
    up = B.project(Hi, c + [[0, -0.05 * h]])[0] - cp
    out.update(fwd_px=float(-d[1]), right_px=float(d[0]), dtheta=float(math.degrees(math.atan2(up[0], -up[1]))))
    return out


def pair_motion(rid: str, a: int, b: int, path_a, path_b, min_inl: int = 50) -> dict:
    """İki herhangi drone karesi arasında hareket (a → b); önce diskteki önbelleğe bakar.
    0° eşleşmesi zayıfsa 90/180/270° dönmeleri de dener (zıt yönlü şeritler için), en çok inlier'lıyı alır."""
    import json
    f = CACHE / f"{rid}_{a:04d}_{b:04d}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    matcher, n = _matcher()
    A, B_ = _read_rgb(path_a), _read_rgb(path_b)
    best = None
    for rot in (0, 90, 180, 270):
        ms = matcher.match(A, B_, rot, n)
        m = _motion_from_ms(ms)
        m["rot"] = rot
        if best is None or m["n_inliers"] > best["n_inliers"]:
            best = m
        if best["n_inliers"] >= 4 * min_inl:
            break
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(best), encoding="utf-8")
    return best


def walk(gt: np.ndarray, short_m: np.ndarray, rng: np.random.Generator, length: int,
         min_frac: float, max_frac: float, straight: float) -> list[int]:
    """Kareler üzerinde rastgele yürüyüş. Sonraki kare: ziyaret edilmemiş, uzaklığı [min, max] × kadraj kısa kenarı
    olan komşular arasından; straight > 0 ise yön korunumu tercih edilir (0 = tam rastgele). Komşu kalmazsa biter."""
    n = len(gt)
    cur = int(rng.integers(n))
    idx, seen, prev = [cur], {cur}, None
    while len(idx) < length:
        d = gt - gt[cur]
        dist = np.hypot(d[:, 0], d[:, 1])
        ok = (dist >= min_frac * short_m[cur]) & (dist <= max_frac * short_m[cur])
        ok[list(seen)] = False
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            break
        w = np.ones(len(cand))
        if prev is not None and straight > 0:
            cosang = (d[cand] @ prev) / (dist[cand] * np.hypot(*prev) + 1e-9)
            w = np.exp(straight * cosang)
        j = int(rng.choice(cand, p=w / w.sum()))
        prev = d[j].copy()
        idx.append(j)
        seen.add(j)
        cur = j
    return idx


def new_route(R: dict, rid: str, S72, rng: np.random.Generator, length: int, min_frac: float, max_frac: float,
              straight: float, data_dir):
    """(indeksler, hareketler, istatistik). Hareket kapısı (F5-3) 72_m4_filter.load_region ile aynı."""
    import cv2
    d = R["d"]
    first = cv2.imread(str(data_dir / d.drone_path.iloc[0]), cv2.IMREAD_REDUCED_COLOR_8)
    short_px = 8 * min(first.shape[:2])
    short_m = d.drone_m_per_px.to_numpy(float) * short_px
    idx = walk(R["gt"], short_m, rng, int(length), min_frac, max_frac, straight)
    mot, good, fails = [None], [], 0
    for k in range(1, len(idx)):
        a, b = idx[k - 1], idx[k]
        if PROGRESS is not None:
            PROGRESS((k, len(idx) - 1), desc="drone↔drone eşleştirme (yeni adımlar)")
        s = pair_motion(rid, int(d.num.iloc[a]), int(d.num.iloc[b]), data_dir / d.drone_path.iloc[a],
                        data_dir / d.drone_path.iloc[b], S72.MIN_INL)
        ok = s["n_inliers"] >= S72.MIN_INL and math.isfinite(s["fwd_px"])
        mpp = float(d.drone_m_per_px.iloc[a])
        mv = (s["fwd_px"] * mpp, s["right_px"] * mpp, s["dtheta"]) if ok else None
        fails += 0 if ok else 1
        if mv is not None and len(good) >= S72.ODO_WIN:
            med = float(np.median([np.hypot(g[0], g[1]) for g in good[-S72.ODO_WIN:]]))
            if not S72.ODO_LO * med <= np.hypot(mv[0], mv[1]) <= S72.ODO_HI * med:
                mv = (good[-1][0], good[-1][1], 0.0)
            else:
                good.append(mv)
        elif mv is not None:
            good.append(mv)
        elif good:
            mv = (good[-1][0], good[-1][1], 0.0)
        mot.append(mv)
    g = R["gt"][idx]
    path_m = float(np.hypot(*np.diff(g, axis=0).T).sum()) if len(idx) > 1 else 0.0
    return idx, mot, {"adim": len(idx) - 1, "basarisiz_hareket": fails, "yol_m": path_m}


@lru_cache(maxsize=4)
def _region(rid: str):
    import core as C
    S72 = C._load("m4s72_app", "scripts/72_m4_filter.py")
    import json
    params = json.loads(C.PARAMS.read_text(encoding="utf-8"))
    return S72, S72.load_region(rid, params, final=True)


@lru_cache(maxsize=24)
def routed_flight(rid: str, mode: str, seed: int, drop_pct: int, length: int, smax: int, filt: str,
                  min_pct: int = 5, max_pct: int = 50, straight: float = 1.0) -> dict:
    """core.flight(rid) ile aynı biçimde sözlük (flight_frame doğrudan kullanır)."""
    import json
    from dataclasses import replace

    import core as C
    F = C.F
    S72, R = _region(rid)
    cfg = F.FilterCfg(**json.loads((C.R5 / "tune.json").read_text(encoding="utf-8"))["selected"])
    gamma = float(json.loads((C.R5 / "gamma.json").read_text(encoding="utf-8"))["selected"])
    kappa = json.loads((C.R5 / "h4_dry.json").read_text(encoding="utf-8"))["7"]["pooled_in_sample"]["kappa"]
    d0 = R["d"]
    n = len(d0)
    rng = np.random.default_rng(seed)
    info = {}
    if mode == "yeni rastgele rota":
        idx, mot, info = new_route(R, rid, S72, rng, length, min_pct / 100, max_pct / 100, straight, C.DATA)
    else:
        idx, mot = make_route(n, R["motion"], mode, rng, length, smax)
    d = d0.iloc[idx].reset_index(drop=True)
    if drop_pct > 0:                                   # kare düşürme: bu karelerde M3 reddi gibi (ölçüm kullanılmaz)
        drop = np.random.default_rng(seed + 1).random(len(d)) < drop_pct / 100
        d.loc[drop, "accept"] = False
    R2 = {"d": d, "meas": [R["meas"][i] for i in idx], "single": R["single"][idx], "gt": R["gt"][idx],
          "motion": mot, "q": R["q"]}
    nums = d.num.tolist()
    snaps = dict.fromkeys(nums)
    df = S72.run(R2, replace(cfg, seed=int(seed)), filt, gamma, snaps)
    return {"df": df.reset_index(drop=True), "snaps": snaps, "kappa": kappa, "gamma": gamma, "nums": nums,
            "lat0": float(d0.tile_lat[0]), "lon0": float(d0.tile_lon[0]), "paths": d.drone_path.tolist(),
            "tile_region": str(C.pairs().loc[f"{rid}_{d0.num.iloc[0]:04d}_pos"].tile_region), "info": info}
