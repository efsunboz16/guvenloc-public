"""AerialVL adaptörü: çift kuralları ve geometri (sentetik uçuş; veri seti gerekmez)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")  # CI'da GPU paketleri kurulmaz (io_aerialvl → pipeline → m2_volume)
from guvenloc import io_aerialvl as A
from guvenloc.geo import GeoRef
from guvenloc.io_visloc import Region
from guvenloc.pairs import enu_offset_m
from guvenloc.pipeline import tile_px_to_latlon

REF = GeoRef(36.604504, 120.421143, 36.573630, 120.484314, 5888, 3584)


@pytest.fixture(scope="module")
def tables():
    cfg = yaml.safe_load(Path("configs/pairs.yaml").read_text(encoding="utf-8"))
    regs = {}
    for k, rid in enumerate(("A01", "A02")):
        n = 12
        fr = pd.DataFrame({"num": np.arange(1, n + 1), "filename": [f"{rid}/{i}.png" for i in range(n)],
                           "lat": 36.590 + 0.0005 * k, "lon": 120.430 + 0.004 * np.arange(n), "Phi1": 90.0,
                           "height": np.nan, "drone_m_per_px": 0.12 + 0.03 * k})
        regs[rid] = Region(rid, Path("."), fr, Path("yok.tif"), REF)
    return cfg, regs, *A.make_pairs(regs, cfg)


def test_rules(tables):
    cfg, _regs, p, t = tables
    pos, neg = p[p.label == "pos"], p[p.label == "neg"]
    assert len(pos) == 24 and len(neg) == 24 and (neg.neg_type == "far").all()
    assert (pos.tile_offset_m <= cfg["tile_offset_m"]).all()
    for r in neg.itertuples():
        d = math.hypot(*enu_offset_m(r.drone_lat, r.drone_lon, r.tile_lat, r.tile_lon))
        assert d == pytest.approx(r.neg_dist_m) and d >= cfg["hard_neg_fallback_dist_m"]
        assert r.tile_in_map >= cfg["neg_min_tile_in_map"]
    prior, other = pos.set_index(pos.pair_id.str[:8]), neg.set_index(neg.pair_id.str[:8])
    for r in t.itertuples():
        q, n = prior.loc[r.pair_id[:8]], other.loc[r.pair_id[:8]]
        assert math.hypot(*enu_offset_m(q.tile_lat, q.tile_lon, r.tile_lat, r.tile_lon)) >= cfg["hard_neg_fallback_dist_m"]
        assert math.hypot(*enu_offset_m(n.tile_lat, n.tile_lon, r.tile_lat, r.tile_lon)) >= r.tile_size_m


def test_gt_pixel_is_drone_position(tables):
    *_, p, _t = tables
    for r in p[p.label == "pos"].itertuples():
        lat, lon = tile_px_to_latlon(r.gt_x - 0.5, r.gt_y - 0.5, r.tile_lat, r.tile_lon, r.tile_size_m, r.tile_px)
        assert math.hypot(*enu_offset_m(r.drone_lat, r.drone_lon, lat, lon)) < 0.1


def test_tile_contains_footprint_and_is_reproducible(tables):
    cfg, regs, p, t = tables
    r = p.iloc[0]
    assert r.tile_size_m == pytest.approx(0.12 * math.hypot(2048, 1536) + 400)
    assert r.scale_s == pytest.approx(r.drone_m_per_px * r.tile_px / r.tile_size_m)
    p2, t2 = A.make_pairs(regs, cfg)
    pd.testing.assert_frame_equal(p, p2)
    pd.testing.assert_frame_equal(t, t2)
