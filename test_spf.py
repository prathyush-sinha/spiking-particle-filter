"""Small, fast checks of the spiking particle filter.

Run with:  python -m pytest -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from filters import SpikingPF, StandardPF, particle_costs, run_filter, systematic_counts  # noqa: E402
from maps import GridMap  # noqa: E402
from scenarios import Drone3D, Robot2D  # noqa: E402


def box_map_2d(size=10.0, res=0.1):
    """An empty square room with 1-cell walls on the border."""
    n = int(round(size / res))
    occ = np.zeros((n, n), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return GridMap(occ, res)


def robot_in_box(n, seed=0, **kw):
    sc = Robot2D(steps=10)
    sc.map = box_map_2d()
    rng = np.random.default_rng(seed)
    return sc, SpikingPF(sc, n, rng, **kw)


# ---------------------------------------------------------------------------
# Spiking resampling neuron = systematic resampling
# ---------------------------------------------------------------------------
def reference_systematic(w, u0):
    """Textbook systematic resampling (two-pointer loop)."""
    n = len(w)
    c = np.cumsum(w)
    out, i = [], 0
    for j in range(n):
        u = u0 + j / n
        while i < n - 1 and c[i] < u:
            i += 1
        out.append(i)
    return np.array(out)


@pytest.mark.parametrize("seed", range(5))
def test_if_neuron_resampler_matches_systematic_resampling(seed):
    rng = np.random.default_rng(seed)
    n = 200
    w = rng.gamma(0.3, size=n)
    w /= w.sum()
    u0 = rng.uniform(0, 1.0 / n)
    assert np.array_equal(systematic_counts(w, u0), reference_systematic(w, u0))


def test_resampler_copies_each_particle_floor_or_ceil_of_n_w():
    rng = np.random.default_rng(1)
    n = 500
    w = rng.dirichlet(np.ones(n) * 0.2)
    counts = np.bincount(systematic_counts(w, rng.uniform(0, 1.0 / n)), minlength=n)
    assert counts.sum() == n
    assert np.all(counts >= np.floor(n * w) - 1e-9)
    assert np.all(counts <= np.ceil(n * w) + 1e-9)


# ---------------------------------------------------------------------------
# Latency coding + multiplicative STDP = Bayes' rule
# ---------------------------------------------------------------------------
def test_latency_stdp_update_equals_bayes_rule():
    sc, f = robot_in_box(300, jitter=0.0, dt_q=1e-9, temper=False, c_clip=1e9)
    rng = np.random.default_rng(2)
    truth = np.array([[5.0, 5.0, 0.3]])
    z, mask = sc.sensor.measure(sc.expected(truth)[0], rng)
    w0 = rng.dirichlet(np.ones(f.n)).astype(np.float32)
    f.w = w0.copy()

    f.measure(z, mask)

    # Bayes: posterior = prior x Gaussian likelihood, normalised.
    e = z[mask][None, :] - sc.expected(f.x.astype(np.float64))[:, mask]
    loglik = -(e ** 2 / (2 * sc.sensor.sigma_filter ** 2)).sum(1)
    post = w0 * np.exp(loglik - loglik.max())
    post /= post.sum()
    np.testing.assert_allclose(f.w, post, rtol=1e-3, atol=1e-6)


def test_particle_inside_wall_is_inhibited():
    sc, f = robot_in_box(50, jitter=0.0)
    f.x[0, :2] = [0.05, 5.0]                          # inside the left wall
    z, mask = sc.sensor.measure(sc.expected(np.array([[5.0, 5.0, 0.0]]))[0],
                                np.random.default_rng(3))
    cost, _ = particle_costs(sc, f.x, z, mask, f.c_clip)
    assert np.isinf(cost[0])
    f.measure(z, mask)
    assert f.w[0] == 0.0
    assert np.isclose(f.w.sum(), 1.0, atol=1e-5)


def test_paper_additive_variant_runs_without_warnings():
    sc, f = robot_in_box(100, update="paper_additive", resample="none", surprise=None)
    f.x[:95, :2] = [0.05, 5.0]                        # most particles inside a wall: no post spike
    z, mask = sc.sensor.measure(sc.expected(np.array([[5.0, 5.0, 0.0]]))[0],
                                np.random.default_rng(4))
    w_before = f.w.copy()
    with np.errstate(all="raise"):
        f.measure(z, mask)
    np.testing.assert_array_equal(f.w, w_before)


# ---------------------------------------------------------------------------
# Map and sensor
# ---------------------------------------------------------------------------
def test_raycast_in_box_room():
    m = box_map_2d()
    o = np.array([[5.0, 5.0]] * 4)
    d = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
    r = m.raycast(o, d, max_range=20.0)
    # walls are the outer 0.1 m cells, so the free distance is 4.9 m each way
    np.testing.assert_allclose(r, 4.9, atol=0.1)


# ---------------------------------------------------------------------------
# End-to-end smoke tests on random walled maps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scen_cls, max_err", [(Robot2D, 0.3), (Drone3D, 0.5)])
def test_spf_tracks_target_in_random_map(scen_cls, max_err):
    sc = scen_cls(steps=150)
    truth = sc.simulate(np.random.default_rng(7))
    res = run_filter(lambda s, n, g: SpikingPF(s, n, g), sc, truth, n=300, seed=7,
                     tracking=True)
    assert np.median(res["err"][50:]) < max_err


def test_standard_pf_baseline_runs():
    sc = Robot2D(steps=60)
    truth = sc.simulate(np.random.default_rng(8))
    res = run_filter(lambda s, n, g: StandardPF(s, n, g, likelihood="robust"), sc, truth,
                     n=200, seed=8, tracking=True)
    assert np.all(np.isfinite(res["err"]))
