"""Yayın revizyonu (madde 3) — AerialVL dış testi: Faz 6 sistemi DEĞİŞMEDEN, ön-kayıtlı, tek koşu.

  python scripts/99_aerialvl_run.py --prep           # çift ve tuzak tabloları (eşleştirici yok)
  python scripts/99_aerialvl_run.py --smoke 4        # calib (05, 11): canlı M1-C + RoMa, cache/v1 ile karşılaştırma
  python scripts/99_aerialvl_run.py --rehearse       # calib: aynı değerlendirme kodu Faz 6 provasını üretmeli
  python scripts/99_aerialvl_run.py --check          # yalnız son provanın Faz 6 ile karşılaştırması (≈ 15 s)
  python scripts/99_aerialvl_run.py --freeze         # sha256 manifesti (status: registered şart)
  python scripts/99_aerialvl_run.py --final          # AerialVL, TEK KOŞU (final_guard anahtarı aerialvl_v1)

AerialVL karelerine eşleştirici yalnız --final ile uygulanır; --final, ön-kayıt `registered` ve commit edilmiş, manifest
değişmemiş ve kilit yoksa başlar. Yarıda kalan koşu önbellekten sürer; ara sonuç yazdırılmaz.

Satırlar: R1 RoMa 0°, R2 4 yön + en çok inlier, R4 M1-C 4e, R6 M1-C 4a + hacim + conformal (Faz 6 τ, q̂), R6-tuzak (aynı,
τ = uçuşun kendi tuzaklarından; n < 50 → Faz 6 τ), R7 filtre, R7-γ. Kararlar Faz 6 kodundan: 40 (satır 1–2), 56 (4e, M1-C),
pipeline.Localizer (S, τ, q̂), 64 (kapsama), 71 (filtre ölçümü), 70 (odometri), 72 (filtre), 90 (satır ölçütleri).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import baselines as B
from guvenloc import final_guard as G
from guvenloc import io_aerialvl as A
from guvenloc.cache import pair_file, seq_file
from guvenloc.io_visloc import crop_square_m, load_region
from guvenloc.matcher import MatchSet

KEY = "aerialvl_v1"
PREREG = Path("configs/aerialvl_prereg.yaml")
POST = Path("results/post")
FINAL = POST / "aerialvl"
G.VERSIONS[KEY] = (Path("configs/aerialvl_manifest.json"), FINAL / "locks")   # final_guard.py'ye dokunulmaz (v2'de donuk)
AVL_ROOT = Path("data/AerialVL")
SCALE = Path("docs/sonuclar/post/aerialvl_scale.json")
PAIRS, TRAPS = Path("data/pairs/aerialvl_v1.csv"), Path("data/pairs/aerialvl_trap_v1.csv")
FRAME_SHA = Path("docs/checksums/aerialvl_frames.sha256")
PARAMS = Path("results/faz4/m3/m3_params_h3_v1.json")
M4 = Path("results/faz5/m4")
ROTS = (0, 90, 180, 270)
PROB_COLS = ["p0", "p90", "p180", "p270"]
MIN_TRAPS = 50


def _load(name, file):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _json(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


@dataclass
class Data:
    name: str
    root: Path
    regions: dict                      # tile_region → Region
    pairs: pd.DataFrame
    traps: pd.DataFrame
    cache: Path
    trap_cache: Path
    out: Path
    names: dict = field(default_factory=dict)


def read_table(p) -> pd.DataFrame:
    return pd.read_csv(p, dtype={"region": str, "tile_region": str}).fillna({"terrain": ""})


def data_aerialvl() -> Data:
    return Data("AerialVL", AVL_ROOT, A.load_regions(AVL_ROOT, SCALE), read_table(PAIRS), read_table(TRAPS),
                Path("cache/aerialvl_v1"), Path("cache/aerialvl_v1"), FINAL,
                A.sequence_ids(pd.read_csv(AVL_ROOT / "selection.csv")))


def data_calib(out: Path) -> Data:
    root = Path("data/UAV_VisLoc_dataset")
    p, t = read_table("data/pairs/pairs_v1.csv"), read_table("data/pairs/trap_v1.csv")
    p, t = p[p.split == "calib"], t[t.split == "calib"]
    regs = {r: load_region(root, r) for r in sorted(set(p.tile_region) | set(t.tile_region))}
    assert not {"02", "03", "06"} & (set(regs) | set(p.region))
    return Data("UAV-VisLoc calib", root, regs, p, t, Path("cache/v1"), Path("cache/trap_v1"), out)


# ---------------------------------------------------------------------------
# Görüntü okuma ve M1-C
# ---------------------------------------------------------------------------
def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def frame_321(path: Path) -> np.ndarray:
    """51_m1_prep ön işlemesi: 1/4 boy + merkez kare 321. JPEG'de çözücünün 1/4 modu, PNG'de alan ortalaması."""
    from guvenloc.m1_canon import prep_square
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    else:
        im = cv2.imread(str(path))
        im = None if im is None else cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA)
    if im is None:
        raise FileNotFoundError(path)
    return prep_square(im, 321)


def crop(D: Data, r, px: int) -> np.ndarray:
    return np.ascontiguousarray(
        crop_square_m(D.regions[r.tile_region], r.tile_lat, r.tile_lon, r.tile_size_m, px)[..., :3])


def m1_probs(D: Data, model: str) -> pd.DataFrame:
    """Her çift (tuzaklar dahil) için 4 dönme olasılığı ve φ̂ (56_m1c_roma ile aynı ağ, TTA ve karo boyu)."""
    import torch
    live = _load("m3p67", "scripts/67_m3_pipeline.py").M1Live(model)
    al = pd.concat([D.pairs, D.traps], ignore_index=True).sort_values("drone_path", ignore_index=True)
    rows = []
    with ThreadPoolExecutor(12) as ex:
        paths = al.drone_path.unique().tolist()
        frames = dict(zip(paths, ex.map(lambda p: frame_321(D.root / p), paths), strict=True))
        for i in range(0, len(al), 64):
            g = al.iloc[i:i + 64]
            s = torch.from_numpy(np.stack(list(ex.map(lambda r: crop(D, r, 513), g.itertuples())))).cuda()
            d = torch.from_numpy(np.stack([frames[p] for p in g.drone_path])).cuda()
            pr, phi = live.R56.probs_arrays(live.nets, live.angles, d, s)
            rows.append(pd.DataFrame(pr, columns=PROB_COLS).assign(pair_id=g.pair_id.to_numpy(), phi_hat=phi))
    del live
    torch.cuda.empty_cache()
    return pd.concat(rows, ignore_index=True).set_index("pair_id")


def order_of(p: np.ndarray) -> list[int]:
    return [ROTS[j] for j in np.argsort(-p, kind="stable")]


def top_rot(probs: pd.DataFrame) -> pd.Series:
    """Politika 4a: M1-C'nin en olası yönü."""
    return pd.Series([order_of(p)[0] for p in probs[PROB_COLS].to_numpy()], index=probs.index)


# ---------------------------------------------------------------------------
# RoMa v2
# ---------------------------------------------------------------------------
def seq_jobs(pairs: pd.DataFrame) -> list[tuple]:
    pos = pairs[pairs.label == "pos"]
    pos = pos.assign(num=pos.pair_id.str.split("_").str[1].astype(int))
    out = []
    for rid, g in pos.groupby("region"):
        g = g.sort_values("num")
        n, p = g.num.tolist(), g.drone_path.tolist()
        out += [(rid, n[i], n[i + 1], p[i], p[i + 1]) for i in range(len(g) - 1)]
    return out


def match_all(D: Data, rot4a: pd.Series) -> None:
    """Pozitif/negatif çiftler × 4 yön, tuzaklar × M1-C'nin en olası yönü, ardışık kareler. Var olan dosya atlanır."""
    from guvenloc.matcher import Matcher
    seed = int(yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))["seed"])
    rc = _json(PARAMS)["romav2"]
    m, n = Matcher(setting=rc["setting"], sigma_scale=rc["sigma_scale_matcher"], seed=seed), int(rc["n_matches"])
    al = pd.concat([D.pairs, D.traps], ignore_index=True)
    ms_log, t0 = [], time.time()

    def prepare(item):
        path, g = item
        todo = []
        for r in g.itertuples():
            trap = r.neg_type == "trap"
            for rot in ((int(rot4a[r.pair_id]),) if trap else ROTS):
                f = pair_file(D.trap_cache if trap else D.cache, r.pair_id, rot)
                if not f.exists():
                    todo.append((r, rot, f))
        if not todo:
            return None, []
        tiles = {k: crop(D, r, int(r.tile_px)) for k, r in {t[0].pair_id: t[0] for t in todo}.items()}
        return read_rgb(D.root / path), [(tiles[r.pair_id], rot, f) for r, rot, f in todo]

    def timed(a, b, rot, f, kind):
        t = time.perf_counter()
        x = m.match(a, b, rot, n)
        ms_log.append((kind, (time.perf_counter() - t) * 1000))
        x.save_npz(f)

    groups = list(al.groupby("drone_path", sort=True))
    with ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(prepare, g) for g in groups[:4]]
        for i in range(len(groups)):
            img, todo = futs[i].result()
            futs[i] = None
            if i + 4 < len(groups):
                futs.append(ex.submit(prepare, groups[i + 4]))
            for tile, rot, f in todo:
                timed(img, tile, rot, f, "pair")
            if (i + 1) % 50 == 0:
                print(f"  kare {i + 1}/{len(groups)}, {time.time() - t0:.0f} s", flush=True)
    for rid, a, b, pa, pb in seq_jobs(D.pairs):
        f = seq_file(D.cache, rid, a, b)
        if not f.exists():
            timed(read_rgb(D.root / pa), read_rgb(D.root / pb), 0, f, "seq")
    if ms_log:
        p = D.out / "match_ms.csv"
        pd.DataFrame(ms_log, columns=["kind", "ms"]).to_csv(p, mode="a", header=not p.exists(), index=False)


# ---------------------------------------------------------------------------
# Öznitelikler ve kararlar
# ---------------------------------------------------------------------------
def _ransac(job) -> dict:
    cv2.setNumThreads(1)
    pid, rot, f = job
    r = B.features(MatchSet.load_npz(f), ransac_px=5.0)
    return {"pair_id": pid, "rot": rot, **{k: r[k] for k in ("n_inliers", "entropy", "cx", "cy", "bearing", "valid")}}


def _seq(job) -> dict:
    cv2.setNumThreads(1)
    rid, a, b, f = job
    return {"region": rid, "t0": a, "t1": b, **_load("m4s70", "scripts/70_m4_sequences.py").seq_motion(Path(f))}


def block_of(region: str, pair_id: str) -> str:
    return f"{region}_{int(pair_id.split('_')[1]) // 50}"


def features(D: Data, rot4a: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(çift × 4 yön RANSAC, uçuş hareketi, çift başına 4a dönmesinde hacim metrikleri + S — tuzaklar dahil)."""
    from guvenloc import m2_volume as V
    from guvenloc.pipeline import Localizer
    jobs = [(p, r, str(pair_file(D.cache, p, r))) for p in D.pairs.pair_id for r in ROTS]
    jobs += [(p, int(rot4a[p]), str(pair_file(D.trap_cache, p, int(rot4a[p])))) for p in D.traps.pair_id]
    sj = [(rid, a, b, str(seq_file(D.cache, rid, a, b))) for rid, a, b, *_ in seq_jobs(D.pairs)]
    with ProcessPoolExecutor(12, mp_context=mp.get_context("spawn")) as ex:
        feats = pd.DataFrame(ex.map(_ransac, jobs, chunksize=32))
        motion = pd.DataFrame(ex.map(_seq, sj, chunksize=16))
    loc = Localizer.load(PARAMS)
    fi = feats.set_index(["pair_id", "rot"])
    al = pd.concat([D.pairs, D.traps], ignore_index=True)

    def load(r):
        rot = int(rot4a[r.pair_id])
        return r, rot, MatchSet.load_npz(pair_file(D.trap_cache if r.neg_type == "trap" else D.cache, r.pair_id, rot))

    rows = []
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(al), 256):
            for r, rot, ms in ex.map(load, al.iloc[i:i + 256].itertuples()):
                mpp = r.tile_size_m / r.tile_px
                v = V.metrics(V.build_volume(ms.u, ms.v, ms.c, ms.Sigma_B, ms.Sigma_A, float(r.scale_s),
                                             ms.meta["drone_wh"], int(r.tile_px), mpp, loc.vcfg))
                f, pos = fi.loc[(r.pair_id, rot)], r.label == "pos"
                v |= {"n_inliers": int(f.n_inliers), "cx": f.cx, "cy": f.cy, "valid": bool(f.valid)}
                e_r = np.inf if pos else np.nan
                if pos and f.valid and f.n_inliers > 0:
                    e_r = float(np.hypot(f.cx - r.gt_x, f.cy - r.gt_y) * mpp)
                rows.append({"pair_id": r.pair_id, "rot": rot, "region": r.region, "neg_type": r.neg_type,
                             "is_pos": pos, "terrain": r.terrain, **v, "S": loc.score(v),
                             "err_m": float(np.hypot(v["x"] - r.gt_x, v["y"] - r.gt_y) * mpp) if pos else np.nan,
                             "err_ransac": e_r, "block": block_of(r.region, r.pair_id)})
    return feats, motion, pd.DataFrame(rows)


def rows_matcher(D: Data, feats: pd.DataFrame, probs: pd.DataFrame, params: dict) -> tuple[list[pd.DataFrame], dict]:
    """R1, R2 (40_baselines) ve R4 (56_m1c_roma, politika 4e)."""
    B40, R56 = _load("baselines40", "scripts/40_baselines.py"), _load("m1c56", "scripts/56_m1c_roma.py")
    sel = yaml.safe_load(Path("configs/baselines.yaml").read_text(encoding="utf-8"))
    taus = {int(k): v for k, v in sel["tau_inliers"].items()}
    tk = R56.tau_k(R56.train_taus(float(sel["alpha_far_neg"]), taus[2]))
    q = float(_json(R56.OUT / f"q_sel_{params['m1_model']}.json")["selected"]["q"])
    meta = D.pairs.set_index("pair_id")
    b = B40.evaluate_rows(feats[feats.pair_id.isin(meta.index)], D.pairs, taus)
    keep = ["pair_id", "is_pos", "accept", "score", "err_m", "block", "region"]
    out = [b[b.row == k][keep].assign(row=str(k), calls=c) for k, c in ((1, 1), (2, 4))]
    fi = feats.set_index(["pair_id", "rot"])
    inl = {p: g.set_index("rot").n_inliers.to_dict() for p, g in feats.groupby("pair_id")}
    r4 = []
    for pid, m in meta.iterrows():
        p = probs.loc[pid, PROB_COLS].to_numpy(float)
        rot, calls, acc = R56.policy_4e(order_of(p), np.sort(p)[::-1], inl[pid], q, tk)
        s, pos = fi.loc[(pid, rot)], m.label == "pos"
        err = np.nan
        if pos and s.valid and s.n_inliers > 0:
            err = np.hypot(s.cx - m.gt_x, s.cy - m.gt_y) * m.tile_size_m / m.tile_px
        r4.append({"pair_id": pid, "is_pos": pos, "accept": bool(acc), "score": s.n_inliers, "err_m": err, "row": "4",
                   "calls": calls, "region": m.region, "block": block_of(m.region, pid)})
    return [*out, pd.DataFrame(r4)], {"q_4e": q, "tau_k": tk, "tau_rows": taus}


def rows_conformal(vol: pd.DataFrame, params: dict) -> tuple[list[pd.DataFrame], dict]:
    """R6 (Faz 6 τ, q̂) ve R6-tuzak (uçuşun kendi tuzaklarından τ, aynı q̂)."""
    from guvenloc import m3_conformal as C
    S64 = _load("m3s64", "scripts/64_m3_conformal.py")
    cal, floor = C.Calibration.from_params(params), float(params["sigma_floor_m"])
    ev, tr = vol[vol.neg_type != "trap"].reset_index(drop=True), vol[vol.neg_type == "trap"]
    s6, _, sig, _, _ = S64.variants(ev, floor)["6"]
    st = S64.variants(tr, floor)["6"][0]
    tau_t = {}
    for r in sorted(ev.region.unique()):
        x = st[(tr.region == r).to_numpy()]
        own = len(x) >= MIN_TRAPS
        tau_t[r] = {"tau": C.reject_threshold(x, float(params["alpha"])) if own else cal.tau, "n": len(x),
                    "source": "tuzak" if own else "Faz 6 τ"}
    tau_row = ev.region.map({r: v["tau"] for r, v in tau_t.items()}).to_numpy(float)
    base = ev[["pair_id", "is_pos", "err_m", "block", "region"]].assign(score=ev.S, calls=1, radius_m=cal.radius(sig))
    fin = np.isfinite(cal.radius(sig))
    rows = [base.assign(row="6", accept=cal.accept(s6, sig)),
            base.assign(row="6-tuzak", accept=np.isfinite(s6) & (s6 > tau_row) & fin)]
    conf = {"pooled": {"6": S64.eval_fixed(cal, ev, "6", floor), "6-tuzak": S64.eval_fixed(cal, ev, "6", floor, tau_row)}}
    for r, g in ev.groupby("region"):
        conf[r] = {"6": S64.eval_fixed(cal, g, "6", floor), "6-tuzak": S64.eval_fixed(cal, g, "6", floor, tau_row[g.index])}
    return rows, {"conformal": conf, "tau_decoy": tau_t, "tau": cal.tau, "q": C.q_to_json(cal.q)}


def rows_filter(D: Data, vol: pd.DataFrame, motion: pd.DataFrame, params: dict) -> tuple[list[pd.DataFrame], dict]:
    """R7 ve R7-γ: 71'in ölçümü, 72'nin yükleyicisi ve filtresi; yalnız klasör ve önbellek yolu bu veriye çevrilir."""
    from guvenloc import m4_filter as F
    S71, P72 = _load("m4s71", "scripts/71_m4_measure.py"), _load("m4f72", "scripts/72_m4_filter.py")
    cfg = F.FilterCfg(**_json(M4 / "tune.json")["selected"])
    kappa = float(_json(M4 / "h4_dry.json")["7"]["pooled_in_sample"]["kappa"])
    gamma = float(_json(M4 / "gamma.json")["selected"])
    mdir = D.out / "m4"
    mdir.mkdir(parents=True, exist_ok=True)
    motion.to_csv(mdir / "seq_stats.csv", index=False)
    pos = vol[vol.is_pos].drop(columns=["terrain"]).reset_index(drop=True)
    old = S71.OUT, S71.pair_file, P72.OUT
    try:
        S71.OUT = P72.OUT = mdir
        S71.pair_file = lambda _cache, pid, rot: pair_file(D.cache, pid, rot)
        S71.measure(pos, D.pairs.set_index("pair_id"), params, verbose=False)
        regs = {r: P72.load_region(r, params) for r in sorted(pos.region.unique())}
    finally:
        S71.OUT, S71.pair_file, P72.OUT = old
    rows, res = [], {}
    for row, gm in (("7", 0.0), ("7-γ", gamma)):
        f = pd.concat([P72.run(R, cfg, "7", gm) for R in regs.values()], ignore_index=True)
        rows.append(pd.DataFrame({"row": row, "pair_id": f.region + "_" + f.num.map("{:04d}".format) + "_pos",
                                  "is_pos": True, "accept": True, "err_m": f.err7,
                                  "score": -f.spread.fillna(f.radius6), "calls": f.matched.astype(int),
                                  "region": f.region, "block": f.region + "_" + (f.num // 50).astype(str),
                                  "radius_m": kappa * f.spread}))
        res[row] = {"pooled": P72.summarize(f, kappa) | {"skip_rate": float(1 - f.matched.mean())}}
        res[row] |= {r: P72.summarize(g, kappa) for r, g in f.groupby("region")}
    return rows, {"filter": res, "kappa": kappa, "gamma": gamma}


def evaluate(D: Data, probs: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Bütün satırlar ve uçuş kırılımı → D.out/{long.csv, report.json}. Her parametre Faz 4–6 dosyalarından okunur."""
    A90 = _load("abl90", "scripts/90_ablation.py")
    params = _json(PARAMS)
    feats, motion, vol = features(D, top_rot(probs))
    L1, x1 = rows_matcher(D, feats, probs, params)
    L2, x2 = rows_conformal(vol, params)
    L3, x3 = rows_filter(D, vol, motion, params)
    L = pd.concat([*L1, *L2, *L3], ignore_index=True)
    old, A90.PAIRS_CMP = A90.PAIRS_CMP, [("2", "1"), ("4", "2"), ("6", "4"), ("7", "6")]
    try:
        cmp_ = A90.compare(L)
    finally:
        A90.PAIRS_CMP = old
    pos = D.pairs[D.pairs.label == "pos"].set_index("pair_id")
    dphi = np.abs((probs.phi_hat.loc[pos.index] - pos.gt_heading + 180) % 360 - 180)
    msf = D.out / "match_ms.csv"
    by_seq = {}
    for reg, g in L[L.is_pos].groupby("region"):
        by_seq[reg] = {r: {"n": len(h), "succ25": float((h.accept.astype(bool) & (h.err_m <= 25)).mean()),
                           "med_err": float(h.err_m.fillna(np.inf).median())} for r, h in g.groupby("row")}
    res = {"data": D.name, "names": D.names, "n_pos": len(pos), "n_neg": int((D.pairs.label == "neg").sum()),
           "n_traps": len(D.traps), "rows": {r: A90.row_metrics(g, n_boot) for r, g in L.groupby("row")},
           "compare": cmp_, "by_sequence": by_seq, "m1_heading_median_deg": float(dphi.median()),
           "m1_within45": float((dphi <= 45).mean()),
           "roma_ms_median": pd.read_csv(msf).groupby("kind").ms.median().to_dict() if msf.exists() else {}, **x1, **x2, **x3}
    L.to_csv(D.out / "long.csv", index=False)
    (D.out / "report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Rapor
# ---------------------------------------------------------------------------
NAMES = {"1": "RoMa v2 (0°)", "2": "4 yön + en çok inlier", "4": "+ M1-C (4e)", "6": "+ M2 + M3 (Faz 6 τ)",
         "6-tuzak": "R6, uçuş içi tuzak τ'su", "7": "+ M4 (filtre)", "7-γ": "R7, γ kapılı"}


def verdicts(res: dict, crit: dict) -> dict:
    """E1–E3: ölçüt → (değer, sağlandı mı); hepsi sağlanırsa ok."""
    f, g, t = res["filter"]["7"]["pooled"], res["conformal"]["pooled"]["6"], res["conformal"]["pooled"]["6-tuzak"]
    c1, c2, c3 = crit["E1_fusion"], crit["E2_conformal_global"], crit["E3_conformal_decoy"]
    v = {"E1": {"azalma": (f["reduction"], f["reduction"] >= c1["median_reduction_min"]),
                "Wilcoxon p": (f["wilcoxon_p"], f["wilcoxon_p"] < c1["wilcoxon_p_max"]),
                "kapsama": (f["coverage7"], f["coverage7"] >= c1["coverage_min"])},
         "E2": {"FAR-neg": (g["far_neg"], g["far_neg"] <= c2["far_neg_max"]),
                "kapsama": (g["coverage"], g["coverage"] >= c2["coverage_min"]),
                "zor çeyrek": (g["coverage_hard"], g["coverage_hard"] >= c2["coverage_hard_min"])},
         "E3": {"FAR-neg GA alt sınırı": (t["far_neg_cp"][0], t["far_neg_cp"][0] <= c3["far_neg_ci_low_max"]),
                "kapsama": (t["coverage"], t["coverage"] >= c3["coverage_min"])}}
    return {k: {"ok": all(bool(x[1]) for x in d.values()), "parts": {a: (float(b), bool(c)) for a, (b, c) in d.items()}}
            for k, d in v.items()}


def _num(x) -> str:
    return f"{x:.3f}" if x is not None and np.isfinite(x) else "–"


def write_report(D: Data, res: dict, title: str, crit: dict) -> str:
    T = [f"# {title}", "",
         (f"{res['n_pos']} pozitif, {res['n_neg']} negatif, {res['n_traps']} tuzak. Başarı@k = kabul ∧ hata ≤ k; medyan hata "
          "bütün pozitiflerde, kabulden bağımsız; GA: 50 karelik blok bootstrap."), "",
         "| satır | yöntem | başarı@25 [GA] | başarı@50 | medyan hata | AUROC | FAR-neg | çağrı/kare | kapsama |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r, nm in NAMES.items():
        d = res["rows"][r]
        T.append(f"| R{r} | {nm} | {d['succ25']:.3f} [{d['succ25_ci'][0]:.3f}, {d['succ25_ci'][1]:.3f}] | {d['succ50']:.3f} | "
                 f"{d['med_err']:.1f} m | {_num(d['auroc'])} | {_num(d['far_neg'])} | {d['calls']:.2f} | {_num(d.get('coverage'))} |")
    T += ["", "## Ön-kayıtlı ölçütler", ""]
    for k, v in verdicts(res, crit).items():
        T.append(f"- **{k}: {'sağlandı ✓' if v['ok'] else 'sağlanmadı ✗'}** — " + "; ".join(
            f"{a} {b:.3g} {'✓' if c else '✗'}" for a, (b, c) in v["parts"].items()))
    c6, ct = (res["conformal"]["pooled"][k] for k in ("6", "6-tuzak"))
    T += ["", "FAR-neg [Clopper–Pearson %95]: " + "; ".join(
        f"{n} {c['far_neg']:.3f} [{c['far_neg_cp'][0]:.3f}, {c['far_neg_cp'][1]:.3f}]" for n, c in (("Faz 6 τ", c6), ("tuzak τ", ct)))]
    f = res["filter"]["7"]["pooled"]
    T += ["", (f"R6 → R7 medyan {f['med6']:.1f} → {f['med7']:.1f} m, azalma {f['reduction']:.3f} "
               f"[{f['reduction_ci'][0]:.3f}, {f['reduction_ci'][1]:.3f}]. M1-C (ölçütsüz): medyan yön hatası "
               f"{res['m1_heading_median_deg']:.1f}°, ≤ 45° payı {res['m1_within45']:.3f}."), "",
          "| uçuş | n | medyan R2 | medyan R6 | medyan R7 | FAR-neg R6 | FAR-neg tuzak | kapsama R6 | tuzak τ (n) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for reg, d in res["by_sequence"].items():
        c, t = res["conformal"][reg], res["tau_decoy"][reg]
        T.append(f"| {reg} {res['names'].get(reg, '')} | {d['6']['n']} | {d['2']['med_err']:.1f} | {d['6']['med_err']:.1f} | "
                 f"{d['7']['med_err']:.1f} | {_num(c['6']['far_neg'])} | {_num(c['6-tuzak']['far_neg'])} | "
                 f"{_num(c['6']['coverage'])} | {t['tau']:.2f} ({t['n']}, {t['source']}) |")
    T += ["", "| karşılaştırma | n | yalnız ilki | yalnız ikincisi | McNemar p (Holm) | Wilcoxon p (Holm) |", "|---|---|---|---|---|---|"]
    T += [f"| R{c['a']} – R{c['b']} | {c['n']} | {c['a_only']} | {c['b_only']} | {c['p_mcnemar_holm']:.1e} | "
          f"{c['p_wilcoxon_holm']:.1e} |" for c in res["compare"]]
    s = "\n".join(T) + "\n"
    (D.out / "report.md").write_text(s, encoding="utf-8")
    return s


# ---------------------------------------------------------------------------
# Komutlar
# ---------------------------------------------------------------------------
def cmd_prep() -> int:
    if G.VERSIONS[KEY][0].exists():
        sys.exit("manifest yazılmış: çiftler artık değiştirilemez")
    cfg = yaml.safe_load(Path("configs/pairs.yaml").read_text(encoding="utf-8"))
    p, t = A.make_pairs(A.load_regions(AVL_ROOT, SCALE), cfg)
    p.to_csv(PAIRS, index=False)
    t.to_csv(TRAPS, index=False)
    pos, neg, far = p[p.label == "pos"].groupby("region"), p[p.label == "neg"], float(cfg["hard_neg_min_dist_m"])
    print(pd.DataFrame({"kare": pos.size(), "karo_m": pos.tile_size_m.first().round(0),
                        "poz. haritada ort.": pos.tile_in_map.mean().round(3), "en az": pos.tile_in_map.min().round(3),
                        "negatif": neg.groupby("region").size(),
                        "neg ≥ 2,8 km": (neg.neg_dist_m >= far).groupby(neg.region).mean().round(3),
                        "tuzak": t.groupby("region").size(),
                        "tuzak ≥ 2,8 km": (t.neg_dist_m >= far).groupby(t.region).mean().round(3)}).to_string())
    print("toplam", int((p.label == "pos").sum()), "pozitif,", len(neg), "negatif,", len(t), "tuzak")
    return 0


def cmd_rehearse(model: str, crit: dict) -> int:
    """Aynı kod UAV-VisLoc calib'de; Faz 6 provasıyla karşılaştırma: check_rehearsal."""
    D = data_calib(POST / "aerialvl_rehearsal")
    D.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    probs = m1_probs(D, model)
    print(f"M1-C {time.time() - t0:.0f} s", flush=True)
    res = evaluate(D, probs)
    print(write_report(D, res, "PROVA — UAV-VisLoc calib (05, 11); AerialVL betiğinin kod doğrulaması, sonuç değil", crit))
    print(f"({time.time() - t0:.0f} s)")
    return check_rehearsal(D.out)


def check_rehearsal(out: Path, tol: float = 1e-5) -> int:
    """Prova çıktısı ↔ results/faz6/rehearsal. GPU hacmi aynı girdide ≈ 1e-6 oynar (parçacık filtresi bunu büyütür), bu yüzden:
      R1, R2, R4     satır ölçütleri birebir
      R6             çift çift aynı konum ve |ΔS| ≤ tol; kabul yalnız |S − τ| ≤ tol ise değişebilir
      R7, R7-γ       filtre kodu Faz 5'in ölçüm dosyalarıyla birebir; yeni ölçümle fark raporlanır"""
    from guvenloc import m4_filter as F
    P72 = _load("m4f72", "scripts/72_m4_filter.py")
    reh, params, res = Path("results/faz6/rehearsal"), _json(PARAMS), _json(out / "report.json")
    ref, h4 = _json(reh / "ablation_calib.json")["rows"], _json(reh / "h4_test.json")["results"]
    chk = [(f"R{r} {k}", res["rows"][r].get(k, np.nan), ref[r].get(k, np.nan)) for r in ("1", "2", "4")
           for k in ("succ25", "succ50", "med_err", "far_neg", "auroc", "calls")]
    new, old = (pd.read_csv(f, dtype={"row": str, "region": str}) for f in (out / "long.csv", reh / "ablation_long_calib.csv"))
    a = new[new.row == "6"].set_index("pair_id")
    b = old[old.row == "6"].set_index("pair_id").loc[a.index]
    d_s, d_e = float((a.score - b.score).abs().max()), float((a.err_m - b.err_m).abs().max())
    flip = a.index[a.accept.astype(bool) != b.accept.astype(bool)]
    ok6 = len(a) == int((old.row == "6").sum()) and d_s <= tol and d_e <= 1e-3 and (a.score[flip] - params["tau"]).abs().le(tol).all()
    cfg = F.FilterCfg(**_json(M4 / "tune.json")["selected"])
    keep, P72.OUT = P72.OUT, M4
    regs = [P72.load_region(r, params) for r in ("05", "11")]
    P72.OUT = keep
    for row, gm in (("7", 0.0), ("7-γ", float(_json(M4 / "gamma.json")["selected"]))):
        x = P72.summarize(pd.concat([P72.run(R, cfg, "7", gm) for R in regs], ignore_index=True), res["kappa"])
        chk += [(f"R{row} {k} (Faz 5 ölçümü)", x[k], h4[row]["pooled"][k]) for k in ("med7", "coverage7", "wilcoxon_p")]
    bad = [c for c in chk if not np.isclose(c[1], c[2], rtol=1e-9, atol=1e-12, equal_nan=True)]
    L = ["# AerialVL betiği — calib provası denetimi", "",
         f"- R1, R2, R4 ölçütleri ve Faz 5 ölçümüyle R7, R7-γ: {len(chk) - len(bad)}/{len(chk)} sayı birebir {'✓' if not bad else '✗'}",
         (f"- R6: {len(a)} çift, en büyük |ΔS| {d_s:.1e}, konum farkı {d_e:.1e} m; kabulü değişen {len(flip)} "
         f"({', '.join(flip)}; hepsi τ'ya ≤ {tol:g}) {'✓' if ok6 else '✗'}"),
         *[f"- R{r} yeni ölçümle: medyan {res['filter'][r]['pooled']['med7']:.2f} m (Faz 6 provası {h4[r]['pooled']['med7']:.2f}), kapsama "
           f"{res['filter'][r]['pooled']['coverage7']:.3f} ({h4[r]['pooled']['coverage7']:.3f}) — GPU yuvarlaması" for r in ("7", "7-γ")],
         *[f"- FARK {n}: {x} ≠ {y}" for n, x, y in bad]]
    (out / "check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return int(bool(bad) or not ok6)


def cmd_smoke(model: str, n: int) -> int:
    """Canlı eşleştirme kolu: birkaç calib karesi ayrı bir önbelleğe; cache/v1 ve cache/trap_v1 ile karşılaştırılır."""
    D = data_calib(POST / "aerialvl_smoke")
    keep = []
    for _, g in D.pairs[D.pairs.label == "pos"].sort_values("pair_id").groupby("region"):
        keep += g.drone_path.tolist()[len(g) // 2:][:max(2, n // 2)]
    D.pairs, D.traps = D.pairs[D.pairs.drone_path.isin(keep)], D.traps[D.traps.drone_path.isin(keep)]
    ref, rtrap = D.cache, D.trap_cache
    D.cache = D.trap_cache = D.out / "cache"
    D.out.mkdir(parents=True, exist_ok=True)
    match_all(D, top_rot(m1_probs(D, model)))
    rows = []
    for f in sorted(D.cache.rglob("*.npz")):
        o = (ref / "seq" if f.parent.name == "seq" else rtrap if "_trap" in f.name else ref) / f.name
        x, y = B.features(MatchSet.load_npz(f)), B.features(MatchSet.load_npz(o))
        rows.append((f.name, x["n_inliers"], y["n_inliers"], np.hypot(x["cx"] - y["cx"], x["cy"] - y["cy"])))
    d = pd.DataFrame(rows, columns=["dosya", "canli", "onbellek", "merkez_px"])
    hi = d[d.onbellek >= 500]
    print(d.to_string())
    print(f"{len(d)} dosya; önbellekte inlier ≥ 500 olan {len(hi)} dosyada göreli inlier farkı medyan "
          f"{((hi.canli - hi.onbellek).abs() / hi.onbellek).median():.3f}, merkez farkı en çok {hi.merkez_px.max():.2f} px")
    return 0


def committed(p: Path) -> bool:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(p)], capture_output=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain", str(p)], capture_output=True, text=True, check=True).stdout
    return tracked.returncode == 0 and not dirty.strip()


def manifest_files() -> list[str]:
    """Faz 6 manifestindeki model/parametre/ayar dosyaları (değişmemiş olmalı) + güncel kod + AerialVL girdileri."""
    v1 = _json("configs/final_manifest.json")["files"]
    art = [p for p in v1 if not p.endswith(".py") and "_test" not in p and "meas_" not in p]
    changed = [p for p in art if G.sha256(Path(p)) != v1[p]]
    if changed:
        sys.exit(f"Faz 6 yapıtları değişmiş: {changed}")
    nums = ("40_baselines", "52_m1_train", "55_m1c_train", "56_m1c_roma", "61_m2_score", "64_m3_conformal", "67_m3_pipeline",
            "70_m4_sequences", "71_m4_measure", "72_m4_filter", "90_ablation", "99_aerialvl_fetch", "99_aerialvl_scale",
            "99_aerialvl_run")
    code = [str(p) for p in Path("guvenloc").glob("*.py")] + [f"scripts/{n}.py" for n in nums]
    inp = [PREREG, SCALE, PAIRS, TRAPS, FRAME_SHA, AVL_ROOT / "selection.csv", A.map_path(AVL_ROOT)]
    return sorted({*art, *code, *map(str, inp)})


def frame_hashes() -> str:
    files = sorted(pd.read_csv(AVL_ROOT / "selection.csv").file)
    with ThreadPoolExecutor(8) as ex:
        return "".join(f"{h}  {f}\n" for h, f in zip(ex.map(lambda f: G.sha256(AVL_ROOT / f), files), files, strict=True))


def require_registered(prereg: dict) -> None:
    if prereg.get("status") != "registered":
        sys.exit(f"ön-kayıt tamamlanmamış (status: {prereg.get('status')}); AerialVL'de eşleştirici çalıştırılamaz")


def cmd_freeze(prereg: dict) -> int:
    require_registered(prereg)
    if G.VERSIONS[KEY][0].exists():
        sys.exit("manifest zaten var")
    FRAME_SHA.write_text(frame_hashes(), encoding="utf-8")
    man = G.freeze(manifest_files(), KEY)
    print(f"{len(man['files'])} dosya donduruldu → {G.VERSIONS[KEY][0]}; commit edin, sonra --final")
    return 0


def cmd_final(prereg: dict, model: str) -> int:
    require_registered(prereg)
    if not (committed(PREREG) and committed(G.VERSIONS[KEY][0])):
        sys.exit("ön-kayıt ya da manifest commit edilmemiş")
    G.check("aerialvl", KEY)
    if frame_hashes() != FRAME_SHA.read_text(encoding="utf-8"):
        sys.exit("AerialVL kareleri dondurulan listeyle aynı değil")
    D = data_aerialvl()
    D.out.mkdir(parents=True, exist_ok=True)
    pf = D.out / "m1_probs.csv"
    if not pf.exists():
        m1_probs(D, model).to_csv(pf)
    probs = pd.read_csv(pf).set_index("pair_id")
    match_all(D, top_rot(probs))
    res = evaluate(D, probs)
    print(write_report(D, res, "AerialVL dış testi — Faz 6 sistemi değişmeden, ön-kayıtlı, tek koşu", prereg["criteria"]))
    G.done("aerialvl", KEY)
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for c in ("prep", "rehearse", "check", "freeze", "final"):
        g.add_argument(f"--{c}", action="store_true")
    g.add_argument("--smoke", type=int, metavar="KARE")
    a = ap.parse_args()
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    model = _json(PARAMS)["m1_model"]
    if a.prep:
        return cmd_prep()
    if a.rehearse:
        return cmd_rehearse(model, prereg["criteria"])
    if a.check:
        return check_rehearsal(POST / "aerialvl_rehearsal")
    if a.smoke:
        return cmd_smoke(model, a.smoke)
    return cmd_freeze(prereg) if a.freeze else cmd_final(prereg, model)


if __name__ == "__main__":
    sys.exit(main())
