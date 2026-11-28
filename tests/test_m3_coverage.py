"""MIMARI 4A – sentetik doğrulama: değiştirilebilir veride FAR-neg ≤ α ve kabul koşullu kapsama ≈ 1 − β.

Heteroskedastik 2B Gauss hata (σ log-normal), σ̂ = σ · gürültü; 200 tekrar × (10.000 kalibrasyon + 10.000 test).
"""
from __future__ import annotations

import numpy as np

from guvenloc import m3_conformal as C

ALPHA, BETA, REPS, N = 0.05, 0.10, 200, 10_000


def draw(rng, n):
    is_pos = rng.random(n) < 0.5
    score = np.where(is_pos, rng.normal(2.0, 1.0, n), rng.normal(0.0, 1.0, n))
    sigma = np.exp(rng.normal(2.5, 0.7, n))                    # ≈ 12 m medyan, geniş yayılım
    sig_hat = sigma * np.exp(rng.normal(0.0, 0.2, n))
    err = sigma * np.hypot(rng.normal(size=n), rng.normal(size=n))
    return score, is_pos, err, sig_hat


def run(mondrian=None, normalize=True, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(REPS):
        s, p, e, sh = draw(rng, N)
        sh_c = sh if normalize else np.ones_like(sh)
        cal = C.fit(s[~p], s[p], e[p], sh_c[p], ALPHA, BETA, mondrian_bins=mondrian)
        s2, p2, e2, sh2 = draw(rng, N)
        out.append(C.evaluate(cal, s2, p2, e2, sh2 if normalize else np.ones_like(sh2), hard_by=sh2))
    return {k: np.mean([o[k] for o in out]) for k in ("far_neg", "coverage", "coverage_hard")}


def test_order_stat_finite_sample():
    assert C.order_stat(np.arange(1, 10), 0.9) == 9           # ⌈10·0,9⌉ = 9
    assert C.order_stat(np.arange(1, 9), 0.9) == np.inf       # ⌈9·0,9⌉ = 9 > 8


def test_far_and_coverage_marginal():
    m = run()
    assert m["far_neg"] <= ALPHA + 0.001
    assert abs(m["far_neg"] - ALPHA) < 0.002
    assert abs(m["coverage"] - (1 - BETA)) < 0.003


def test_mondrian_hard_quartile():
    m = run(mondrian=4, seed=1)
    assert abs(m["coverage"] - (1 - BETA)) < 0.003
    assert m["coverage_hard"] >= 1 - BETA - 0.01


def test_standard_conformal_undercovers_hard_quartile():
    m = run(normalize=False, seed=2)                            # sabit yarıçap: genelde tutar, zor çeyrekte düşer
    assert abs(m["coverage"] - (1 - BETA)) < 0.003
    assert m["coverage_hard"] < 0.80


def test_sigma_edges_min_group():
    rng = np.random.default_rng(0)
    assert len(C.sigma_edges(rng.random(120), 4, 50)) == 1     # 4 dilim × 30 < 50 → 2 dilim
    assert len(C.sigma_edges(rng.random(40), 4, 50)) == 0


def test_mondrian_no_accepted_positives():
    cal = C.fit(np.arange(100), [1.0, 2.0], [2.0, 4.0], [1.0, 1.0],
                ALPHA, BETA, mondrian_bins=4)
    assert cal.edges.size == 0
    np.testing.assert_array_equal(cal.n_pos_acc, [0])
    np.testing.assert_array_equal(cal.q, [np.inf])


def test_infinite_q_group_rejects_and_json_has_no_infinity():
    import json
    cal = C.Calibration(tau=0.0, q=np.array([2.0, np.inf]), edges=np.array([5.0]))
    np.testing.assert_array_equal(cal.accept([1.0, 1.0, -1.0], [1.0, 9.0, 1.0]), [True, False, False])
    p = cal.to_params()
    text = json.dumps(p, allow_nan=False)                        # Infinity/NaN yazılırsa ValueError
    assert p["q"] == [2.0, None]
    back = C.Calibration.from_params(json.loads(text))
    np.testing.assert_array_equal(back.q, cal.q)
    np.testing.assert_array_equal(back.edges, cal.edges)
