"""Canlı M3 ve çevrimdışı skor: öznitelik, karar ve koordinat dönüşümü."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")  # CI'da GPU paketleri kurulmaz (pipeline → m2_volume)
from guvenloc import m2_volume as V
from guvenloc import pipeline as P
from guvenloc.geo import EARTH_R

ROOT = Path(__file__).resolve().parents[1]
FEATS = ["log1p_support", "support_frac", "rho", "spread_m", "entropy_bits", "log1p_sum_c", "frac_dropped",
         "log1p_inliers"]


def _s61():
    spec = importlib.util.spec_from_file_location("m2s61_t", ROOT / "scripts/61_m2_score.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m2s61_t"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(n=50, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"support": rng.gamma(2, 50, n), "sum_c": rng.gamma(3, 500, n), "support_frac": rng.random(n),
                       "rho": rng.random(n) * 3, "spread_m": rng.gamma(2, 5, n), "entropy_bits": rng.random(n) * 8,
                       "frac_dropped": rng.random(n) * 0.2, "n_inliers": rng.integers(0, 2000, n),
                       "x": rng.random(n) * 1000, "y": rng.random(n) * 1000, "theta": rng.random(n) * 360,
                       "mass": rng.gamma(2, 50, n)})
    if n > 3:
        df.loc[3, "spread_m"] = np.nan
    return df


def test_feat_vector_matches_feat_matrix():
    df = _rows()
    df["correct"] = np.arange(len(df)) % 2 == 0
    offline = _s61()
    model = offline.fit_frame_score(df, FEATS, "correct", 1.0)
    loc = P.Localizer({"tau": 0.0, "q": [3.0], "entropy_fill": model["entropy_fill"],
                       "volume_cfg": {}, "score_model": model | {"features": FEATS}})
    eval_df = _rows(2)
    eval_df["entropy_bits"] = [np.nan, 45.0]
    scores = offline.score_frame(model, eval_df, FEATS)
    np.testing.assert_allclose(scores, [loc.score(f) for f in eval_df.to_dict("records")])
    eval_df.loc[1, "entropy_bits"] = 12.0
    assert offline.score_frame(model, eval_df, FEATS)[0] == pytest.approx(scores[0])


def test_decide_threshold_and_radius():
    df = _rows()
    params = {"tau": 0.0, "q": [3.0], "edges": [], "sigma_floor_m": 2.0, "entropy_fill": 8.0, "volume_cfg": {},
              "score_model": {"features": FEATS, "w": [0.5] + [0.1] * len(FEATS), "mu": [0.0] * len(FEATS),
                              "sd": [1.0] * len(FEATS)}}
    loc = P.Localizer(params)
    for f in df.to_dict("records"):
        d = loc.decide(f, 90, 1.0)
        assert d.accept == (d.score > 0.0)
        sig = 50.0 if not np.isfinite(f["spread_m"]) else max(f["spread_m"], 2.0)
        assert math.isclose(d.sigma_hat, sig) and math.isclose(d.radius_m, 3.0 * sig)


def test_tile_px_to_latlon():
    lat0, lon0, size, px = 30.0, 116.0, 1000.0, 1000
    assert np.allclose(P.tile_px_to_latlon(px / 2 - 0.5, px / 2 - 0.5, lat0, lon0, size, px), (lat0, lon0))
    lat, lon = P.tile_px_to_latlon(px - 0.5, px / 2 - 0.5, lat0, lon0, size, px)   # sağ kenar: 500 m doğu
    assert math.isclose(math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0)), 500.0, rel_tol=1e-9)
    lat, _ = P.tile_px_to_latlon(px / 2 - 0.5, -0.5, lat0, lon0, size, px)           # üst kenar: 500 m kuzey
    assert math.isclose(math.radians(lat - lat0) * EARTH_R, 500.0, rel_tol=1e-9)


def test_decide_rejects_empty_volume_above_threshold():
    loc = P.Localizer.load(ROOT / "docs/sonuclar/faz4/m3_params_h3_v1.json")
    rng = np.random.default_rng(100)
    u = rng.uniform(0, 200, (20, 2))
    covariance = np.repeat((np.eye(2) * 2500)[None], len(u), axis=0)
    volume = V.build_volume(u, u + 100, np.full(len(u), 0.5), covariance, covariance * 0,
                            1.0, (200, 200), 512, 1.0, loc.vcfg, device="cpu")
    f = V.metrics(volume) | {"n_inliers": len(u)}
    d = loc.decide(f, 0, 1.0)
    assert f["mass"] == 0 and np.isnan(d.xy).all()
    assert d.score > loc.cal.tau
    assert not d.accept


def test_decide_rejects_infinite_radius_group():
    """q̂ = ∞ olan σ̂ grubunda S > τ olsa da kabul yok; sonlu grupta kabul S > τ ile."""
    params = {"tau": 0.0, "q": [3.0, None], "edges": [10.0], "sigma_floor_m": 2.0, "entropy_fill": 8.0,
              "volume_cfg": {}, "score_model": {"features": FEATS, "w": [5.0] + [0.0] * len(FEATS),
                                                "mu": [0.0] * len(FEATS), "sd": [1.0] * len(FEATS)}}
    loc = P.Localizer(params)
    f = _rows(1).to_dict("records")[0]
    d_small = loc.decide(f | {"spread_m": 5.0}, 0, 1.0)
    d_large = loc.decide(f | {"spread_m": 20.0}, 0, 1.0)
    assert d_small.score > 0 and d_small.accept and math.isclose(d_small.radius_m, 15.0)
    assert d_large.score > 0 and not d_large.accept and math.isinf(d_large.radius_m)
