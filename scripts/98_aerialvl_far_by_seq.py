"""AerialVL FAR-neg: satır ve uçuş bazında, Clopper–Pearson %95 GA ile (post hoc kırılım; kilitli koşunun long.csv'sinden, yalnız okur).

"inl-kal": S ile aynı eşleşmeler (M1-C 4a dönmesi) ve aynı kalibrasyon kuralı, ama skor = RANSAC inlier sayısı; τ = 98_conformal_transfer'in
calib (05 + 11) inlier eşiği. UAV-VisLoc'taki 0,034–0,087 bölge aralığıyla karşılaştırılabilir tek satır budur. Inlier sayıları kilitli
koşunun eşleşme önbelleğinden aynı RANSAC ile yeniden hesaplanır (CPU); R1'in sayıları denetim için yeniden üretilir.

  python scripts/98_aerialvl_far_by_seq.py    # → results/post/aerialvl_far_by_seq.{csv,md}
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guvenloc import baselines as B
from guvenloc.matcher import MatchSet
from guvenloc.stats import clopper_pearson

OUT = Path("results/post/aerialvl_far_by_seq")
ROWS = {"1": "R1", "2": "R2", "4": "R4", "6": "R6", "6-tuzak": "R6d", "inl-kal": "inl-kal"}
ROTS = (0, 90, 180, 270)


def inliers(job) -> int:
    return int(B.features(MatchSet.load_npz(f"cache/aerialvl_v1/{job[0]}_r{job[1]}.npz"), ransac_px=5.0)["n_inliers"])


def main() -> int:
    L = pd.read_csv("results/post/aerialvl/long.csv", dtype={"row": str})
    n = L[~L.is_pos & L.row.isin(ROWS)].assign(accept=lambda d: d.accept.astype(bool))
    tau = float(json.loads(Path("docs/sonuclar/post/conformal_transfer.json").read_text(encoding="utf-8"))["tau_inliers"])
    q = pd.read_csv("results/post/aerialvl/m1_probs.csv").set_index("pair_id")
    r1 = n[n.row == "1"].reset_index(drop=True)
    rot = [ROTS[int(i)] for i in q.loc[r1.pair_id, ["p0", "p90", "p180", "p270"]].to_numpy().argmax(1)]
    with ProcessPoolExecutor(8) as ex:
        chk = list(ex.map(inliers, [(p, 0) for p in r1.pair_id[:40]]))
        inl = list(ex.map(inliers, zip(r1.pair_id, rot, strict=True), chunksize=16))
    assert chk == r1.score[:40].astype(int).tolist(), "R1 inlier sayıları yeniden üretilemedi"
    n = pd.concat([n, r1.assign(row="inl-kal", score=inl, accept=[x > tau for x in inl])], ignore_index=True)
    rows = []
    for k, nm in ROWS.items():
        g = n[n.row == k]
        for r, h in [*g.groupby("region"), ("toplam", g)]:
            a, m = int(h.accept.sum()), len(h)
            lo, hi = clopper_pearson(a, m)
            rows.append({"row": nm, "sequence": r, "n_neg": m, "n_accepted": a, "far_neg": a / m, "cp_low": lo, "cp_high": hi})
    d = pd.DataFrame(rows)
    d.to_csv(OUT.with_suffix(".csv"), index=False)
    p = d.pivot(index="sequence", columns="row", values="far_neg")[list(ROWS.values())]
    seq = p.drop(index="toplam")
    T = ["# AerialVL — FAR-neg, uçuş bazında (post hoc kırılım)", "",
         (f"Eşikler: R1, R2, R4 sabit inlier eşiği (UAV-VisLoc eğitim bölgeleri); R6 Faz 6 τ (S skoru); R6d uçuşun kendi tuzak τ'su; "
          f"inl-kal: R6 ile aynı eşleşmeler ve kalibrasyon kuralı, skor = inlier sayısı (τ = {tau:.0f})."), "",
         "| uçuş | n | " + " | ".join(p.columns) + " |", "|---|---|" + "---|" * len(p.columns)]
    cnt = d[d.row == "R1"].set_index("sequence").n_neg
    T += [f"| {r} | {cnt[r]} | " + " | ".join(f"{v:.3f}" for v in x) + " |" for r, x in p.iterrows()]
    T += ["", "| satır | toplam FAR-neg [Clopper–Pearson %95] | kabul/n | uçuşlarda en küçük–en büyük | α = 0,05'i aşan uçuş |", "|---|---|---|---|---|"]
    for r in d[d.sequence == "toplam"].itertuples():
        T.append(f"| {r.row} | {r.far_neg:.3f} [{r.cp_low:.3f}, {r.cp_high:.3f}] | {r.n_accepted}/{r.n_neg} | {seq[r.row].min():.3f}–{seq[r.row].max():.3f} | "
                 f"{int((seq[r.row] > 0.05).sum())}/{len(seq)} |")
    T += ["", f"R2'nin FAR-neg'i R6'dan düşük olan uçuş: {int((seq.R2 < seq.R6).sum())}/{len(seq)}."]
    T.append(f"inl-kal'ın FAR-neg'i R6'dan düşük olan uçuş: {int((seq['inl-kal'] < seq.R6).sum())}/{len(seq)}.")
    for k in (57, 58):
        lo, hi = clopper_pearson(k, 880)
        T.append(f"E3 sınırı: {k}/880 → Clopper–Pearson [{lo:.4f}, {hi:.4f}].")
    OUT.with_suffix(".md").write_text("\n".join(T) + "\n", encoding="utf-8")
    print("\n".join(T))
    return 0


if __name__ == "__main__":
    sys.exit(main())
