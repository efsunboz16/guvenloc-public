"""AerialVL tek koşusundan SONRA hesaplanan, makalede "post hoc" diye geçen sayılar. Koşuyu ve kilidi değiştirmez.

  python scripts/99_aerialvl_posthoc.py      # → docs/sonuclar/post/aerialvl_posthoc.md

Girdi: results/post/aerialvl/long.csv (kilitli koşu) ve yayımlanan arşivin dosya adları (uçuş yolu uzunlukları).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guvenloc import stats as S


def main() -> int:
    spec = importlib.util.spec_from_file_location("avl_fetch", ROOT / "scripts/99_aerialvl_fetch.py")
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    fr = ft.frames(ft.zipfile.ZipFile(ft.SplitFile("images/VAL/")).infolist())
    km = {}
    for s, g in fr.groupby("seq"):
        lon, lat = g.lon.to_numpy(), g.lat.to_numpy()
        km[s] = np.hypot(np.diff(lon) * 111320 * np.cos(np.radians(lat[:-1])), np.diff(lat) * 110950).sum() / 1000
    L = pd.read_csv("results/post/aerialvl/long.csv", dtype={"row": str})
    n = L[(L.row == "6-tuzak") & ~L.is_pos]
    own = n[~n.region.isin(["A01", "A02"])].accept.astype(bool)
    p = L[L.is_pos]
    T = ["# AerialVL — post hoc sayılar (ön-kayıtlı ölçüt değil)", "",
         f"- Yayımlanan uçuş kareleri: {len(fr)}; toplam yol {sum(km.values()):.1f} km, uçuş başına {min(km.values()):.1f}–{max(km.values()):.1f} km"]
    for k in (int(n.accept.sum()), int(n.accept.sum()) + 1):
        lo, hi = S.clopper_pearson(k, len(n))
        T.append(f"- E3 sınırı: {k}/{len(n)} yanlış kabul → GA [{lo:.4f}, {hi:.4f}], alt sınır ≤ 0,05 {'✓' if lo <= 0.05 else '✗'}")
    lo, hi = S.clopper_pearson(int(own.sum()), len(own))
    T.append(f"- Kendi tuzak τ'su olan 9 uçuş: FAR-neg {own.mean():.3f} [{lo:.3f}, {hi:.3f}] ({own.sum()}/{len(own)})")
    for k in (25, 50):
        w = p.assign(ok=p.accept.astype(bool) & (p.err_m <= k)).pivot(index="pair_id", columns="row", values="ok").astype(bool)
        m = S.mcnemar(w["7"], w["2"])
        T.append(f"- R7 – R2 başarı@{k} m: {w['7'].mean():.3f} / {w['2'].mean():.3f}; yalnız R7 {m['a_only']}, yalnız R2 {m['b_only']}, McNemar p = {m['p']:.2g}")
    s = "\n".join(T) + "\n"
    Path("docs/sonuclar/post/aerialvl_posthoc.md").write_text(s, encoding="utf-8")
    print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
