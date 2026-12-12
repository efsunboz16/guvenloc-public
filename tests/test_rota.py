import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import rota


def step(pose, mv):
    """m4_filter.predict ile aynı kural (gürültüsüz)."""
    e, n, th = pose
    f, r, dt = mv
    t = math.radians(th)
    return (e + f * math.sin(t) + r * math.cos(t), n + f * math.cos(t) - r * math.sin(t), th + dt)


def motion_between(p, q):
    """p→q hareketi, p'nin çerçevesinde (step'in tersi)."""
    de, dn = q[0] - p[0], q[1] - p[1]
    t = math.radians(p[2])
    return (de * math.sin(t) + dn * math.cos(t), de * math.cos(t) - dn * math.sin(t), q[2] - p[2])


def make_path(k=30, seed=0):
    rng = np.random.default_rng(seed)
    poses = [(0.0, 0.0, 30.0)]
    for _ in range(k):
        poses.append(step(poses[-1], (rng.uniform(20, 80), rng.uniform(-15, 15), rng.uniform(-25, 25))))
    return poses


def test_reverse_walks_back():
    poses = make_path()
    mot = [None] + [motion_between(poses[i - 1], poses[i]) for i in range(1, len(poses))]
    p = poses[-1]
    for i in range(len(poses) - 1, 0, -1):
        p = step(p, rota.reverse_motion(mot[i]))
    assert np.allclose(p[:2], poses[0][:2], atol=1e-6)
    assert math.isclose(p[2], poses[0][2], abs_tol=1e-9)


def test_compose_equals_direct():
    poses = make_path()
    mot = [None] + [motion_between(poses[i - 1], poses[i]) for i in range(1, len(poses))]
    got = rota.compose_motions(mot[3:9])
    want = motion_between(poses[2], poses[8])
    assert np.allclose(got, want, atol=1e-6)


def test_routes_shapes():
    n = 50
    mot = [None] + [(10.0, 0.0, 1.0)] * (n - 1)
    rng = np.random.default_rng(0)
    for mode in [m for m in rota.MODES if m != "yeni rastgele rota"]:
        idx, m = rota.make_route(n, mot, mode, rng, length=20, smax=3)
        assert len(idx) == len(m) and m[0] is None
    idx, _ = rota.make_route(n, mot, "ters", rng)
    assert idx == list(range(n - 1, -1, -1))
    idx, _ = rota.make_route(n, mot, "rastgele parça", rng, length=20)
    assert len(idx) == 20 and idx == sorted(idx)


def test_walk_unique_and_in_range():
    rng = np.random.default_rng(1)
    gx, gy = np.meshgrid(np.arange(10) * 50.0, np.arange(10) * 50.0)
    gt = np.column_stack([gx.ravel(), gy.ravel()])
    short = np.full(len(gt), 300.0)
    idx = rota.walk(gt, short, rng, 40, 0.1, 0.5, 1.0)       # komşu uzaklığı 30–150 m
    assert len(idx) == len(set(idx)) and len(idx) >= 20
    for a, b in itertools.pairwise(idx):
        assert 30 - 1e-6 <= np.hypot(*(gt[b] - gt[a])) <= 150 + 1e-6


def test_walk_straight_prefers_forward():
    gx, gy = np.meshgrid(np.arange(20) * 50.0, np.arange(20) * 50.0)
    gt = np.column_stack([gx.ravel(), gy.ravel()])
    short = np.full(len(gt), 300.0)

    def mean_turn(straight):
        rng = np.random.default_rng(0)
        turns = []
        for _ in range(20):
            idx = rota.walk(gt, short, rng, 25, 0.1, 0.35, straight)
            v = np.diff(gt[idx], axis=0)
            c = (v[1:] * v[:-1]).sum(1) / (np.hypot(*v[1:].T) * np.hypot(*v[:-1].T))
            turns.append(c.mean())
        return np.mean(turns)

    assert mean_turn(6.0) > mean_turn(0.0) + 0.2
