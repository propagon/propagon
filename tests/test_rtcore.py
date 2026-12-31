"""2.4 ray-tracing engine: BVH traversal and the batched tracer give the same
results as the brute-force tests and the one-sequence tracer of 2.3."""
import numpy as np
import pytest

import propagon as pg
from propagon.raytrace import RayTracer, _Blocker, _fresnel_tail
from propagon.rtcore import BVH

trapezoid = getattr(np, "trapezoid", None) or np.trapz          # its name before NumPy 2


def _segments(R, n, seed):
    rng = np.random.default_rng(seed)
    a = np.c_[rng.uniform(-R, R, (n, 2)), rng.uniform(0, 50, n)]
    b = a + np.c_[rng.uniform(-200, 200, (n, 2)), rng.uniform(-20, 20, n)]
    return a, b


@pytest.fixture(scope="module")
def grid():
    return pg.city_grid(6, 6, seed=3)


def test_any_hit_matches_brute_force(grid):
    a, b = _segments(240, 4000, 1)
    bvh = BVH(grid.triangles()[0])
    assert np.array_equal(bvh.any_hit(a, b), _Blocker(grid).blocked(a, b))
    assert 0.2 < bvh.any_hit(a, b).mean() < 0.9          # a real mix of blocked and free


def test_closest_hit_matches_scene_cast(grid):
    rng = np.random.default_rng(2)
    o = np.c_[rng.uniform(-240, 240, (3000, 2)), rng.uniform(0, 50, 3000)]
    d = rng.normal(size=(3000, 3))
    t0, i0 = grid.cast(o, d)
    t1, i1 = BVH(grid.triangles()[0]).closest_hit(o, d)
    assert np.array_equal(i0, i1)
    fin = np.isfinite(t0)
    assert np.array_equal(fin, np.isfinite(t1)) and fin.any()
    assert np.allclose(t0[fin], t1[fin], rtol=0, atol=1e-9)


def test_leaf_sizes_and_max_distance(grid):
    rng = np.random.default_rng(4)
    o = np.c_[rng.uniform(-240, 240, (2000, 2)), np.full(2000, 2.0)]
    d = np.c_[rng.normal(size=(2000, 2)), np.zeros(2000)]
    ref = BVH(grid.triangles()[0], leaf_size=1).closest_hit(o, d)
    for L in (2, 8, 32):
        t, i = BVH(grid.triangles()[0], leaf_size=L).closest_hit(o, d)
        assert np.array_equal(i, ref[1])
    t, i = BVH(grid.triangles()[0]).closest_hit(o, d, t_max=20.0)
    assert np.all((i == -1) | (t < 20.0)) and np.all(i[ref[0] < 20.0] == ref[1][ref[0] < 20.0])


def test_empty_scene():
    bvh = BVH(np.zeros((0, 3, 3)))
    assert not bvh.any_hit([[0, 0, 0]], [[1, 1, 1]]).any()
    t, i = bvh.closest_hit([[0, 0, 0]], [[1, 0, 0]])
    assert np.isinf(t[0]) and i[0] == -1


def test_torch_backend_matches_numpy(grid, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr("propagon.rtcore.USE_KERNELS", False)         # numba would answer for PyTorch on the CPU
    a, b = _segments(240, 3000, 5)
    rng = np.random.default_rng(6)
    d = rng.normal(size=(3000, 3))
    bvh = BVH(grid.triangles()[0])
    h0, (t0, i0) = bvh.any_hit(a, b), bvh.closest_hit(a, d)
    with pg.use_backend("torch", device="cpu"):
        h1, (t1, i1) = bvh.any_hit(a, b), bvh.closest_hit(a, d)
    assert np.array_equal(h0, h1) and np.array_equal(i0, i1)
    fin = np.isfinite(t0)
    assert np.allclose(t0[fin], t1[fin], atol=1e-9)


def _receivers(scene, R, n, seed):
    rng = np.random.default_rng(seed)
    rx = np.c_[rng.uniform(-R, R, (n, 2)), np.full(n, 1.5)]
    return rx[scene.inside(rx) < 0]


@pytest.mark.parametrize("kw,tx,fc", [
    (dict(max_depth=2, diffraction=True), [5.0, 5.0, 30.0], 28e9),
    (dict(max_depth=3, diffraction=True, scattering=True, penetration=True, roughness=0.002), [0.0, 42.0, 8.0], 3.5e9),
    (dict(max_depth=2, wall_model="slab", diffraction=False), [40.0, 0.0, 12.0], 6e9),
])
def test_tracer_engines_agree(kw, tx, fc):
    scene = pg.city_grid(4, 4, seed=1)
    rx = _receivers(scene, 150, 120, 7)
    p0 = RayTracer(scene, engine="brute", **kw).trace(tx, rx, fc)
    p1 = RayTracer(scene, **kw).trace(tx, rx, fc)
    assert np.array_equal(p0.n_paths, p1.n_paths) and p1.n_paths.sum() > 50
    assert np.array_equal(p0.kind, p1.kind)
    assert np.max(np.abs(p0.a - p1.a)) <= 1e-12 * np.max(np.abs(p0.a))
    assert np.max(np.abs(p0.delay - p1.delay)) < 1e-15


def test_batched_sequences_match_one_by_one():
    scene = pg.city_grid(4, 4, seed=1)
    rt = RayTracer(scene, max_depth=2)
    rx = _receivers(scene, 150, 80, 8)
    tx = np.array([0.0, 0.0, 20.0])
    seqs = sorted(s for s in rt._reflection_sequences(tx) if len(s) == 2)
    many = rt._trace_sequences(tx, rx, np.array(seqs), 28e9)
    one = [rt._trace_sequences(tx, rx, np.array([s]), 28e9) for s in seqs]
    one = [r for r in one if r is not None]
    assert len(many["rx"]) == sum(len(r["rx"]) for r in one) > 0
    assert np.allclose(np.sort(many["delay"]), np.sort(np.concatenate([r["delay"] for r in one])), atol=0)


def test_trace_many_equals_trace():
    scene = pg.city_grid(4, 4, seed=1)
    rt = RayTracer(scene, max_depth=2, diffraction=True)
    rx = _receivers(scene, 150, 60, 9)
    txs = np.array([[0.0, 0.0, 25.0], [80.0, 0.0, 15.0], [0.0, -80.0, 10.0]])
    many = rt.trace_many(txs, rx, 28e9)
    for t, p in zip(txs, many):
        q = rt.trace(t, rx, 28e9)
        assert np.array_equal(p.n_paths, q.n_paths)
        assert np.max(np.abs(p.a - q.a)) == 0
    per = rt.trace_many(txs[:2], [rx[:10], rx[10:30]], 28e9)
    assert per[0].n_rx == 10 and per[1].n_rx == len(rx[10:30])
    with pytest.raises(ValueError):
        rt.trace_many(txs, [rx, rx], 28e9)


def test_fresnel_tail_vectorised():
    a = np.linspace(0, 8, 200)
    # reference: fine composite midpoint rule on [0, a] (int_0^inf = sqrt(pi)/2 e^{-j pi/4})
    t = np.linspace(0, 1, 40001)
    ref = []
    for ai in a:
        x = ai * t
        f = np.exp(-1j * x ** 2)
        ref.append(0.5 * np.sqrt(np.pi) * np.exp(-0.25j * np.pi) - trapezoid(f, x))
    assert np.max(np.abs(_fresnel_tail(a) - np.array(ref))) < 1e-6


def test_few_rays_run_on_one_thread(grid):
    numba = pytest.importorskip("numba")
    from propagon.kernels import threads_for
    n = numba.get_num_threads()
    with pytest.raises(RuntimeError), threads_for(10):
        assert numba.get_num_threads() == 1
        raise RuntimeError
    assert numba.get_num_threads() == n                     # given back, also after a fault
    with threads_for(threads_for.FEW):
        assert numba.get_num_threads() == n
