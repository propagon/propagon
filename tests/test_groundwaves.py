"""Antennas on layered ground and waves over hills (8.0) against exact and complete solutions."""
from pathlib import Path

import numpy as np
import pytest

import propagon.fullwave as fw
import propagon.fullwave.overland as over
from propagon.fullwave.ground import _free_field
from propagon.fullwave.mie import sphere_dipole

C = 299792458.0
SOIL = 3 - 0.03j


def db(q):
    return 20 * np.log10(np.maximum(np.abs(q), 1e-30))


# ---- layered ground ------------------------------------------------------------------------

def test_bessel_functions_of_complex_numbers():
    x = np.array([0.3, 5.0, 10.9, 11.1, 40.0]) + np.array([0, 0.5j, 1j, 1j, 2j])
    t = (np.arange(400) + 0.5) * np.pi / 400                                     # Bessel's integrals
    exact = [np.mean(np.cos(n * t - x[:, None] * np.sin(t)), axis=1) for n in range(3)]
    for a, b in zip(fw.bessel_j012(x), exact):
        assert np.allclose(a, b, rtol=1e-9, atol=1e-9 * np.abs(b).max())


@pytest.mark.parametrize("fc, ht, hr", [(3e7, 1.7, 2.5), (1e9, 40.0, 1.5), (1e9, 300.0, 1.5)])
def test_a_mirror_gives_the_image_of_the_antenna(monkeypatch, fc, ht, hr):
    from propagon.fullwave import ground
    monkeypatch.setattr(ground, "_reflection", lambda kap, k, stack: (-np.ones_like(kap), np.ones_like(kap), ground._root(k * k - kap ** 2)))
    x = np.geomspace(0.5, 1000, 25)
    points = np.c_[x, 0.3 * x, np.full(25, hr)]
    source, p, k = np.array([0, 0, ht]), np.array([0.3, -0.5, 0.8]), 2 * np.pi * fc / C
    E, H = fw.LayeredGround([(3.0, None)]).field(fc, source, p, points)
    parts = [_free_field(k, points - s, q) for s, q in ((source, p), (-source, p * [-1, -1, 1]))]
    for i, got in enumerate((E, H)):
        error = np.linalg.norm(got - parts[0][i] - parts[1][i], axis=1)
        assert np.all(error < 1e-6 * (np.linalg.norm(parts[0][i], axis=1) + np.linalg.norm(parts[1][i], axis=1)))


def test_exchange_of_the_ends_over_three_layers():
    g = fw.LayeredGround([(2.2 - 0.01j, 0.3), (4 - 0.1j, 0.8), (7 - 0.4j, None)])
    a, b, pa, pb = np.array([0, 0, 0.4]), np.array([5.3, 2.2, 1.1]), np.array([0.4, 0.2, 0.9]), np.array([0.1, -0.8, 0.5])
    there, back = g.field(C, a, pa, b[None])[0][0] @ pb, g.field(C, b, pb, a[None])[0][0] @ pa
    assert abs(there - back) < 1e-9 * abs(there)


def test_high_antennas_see_one_reflected_ray():
    g = fw.LayeredGround([(SOIL, None)])
    r = np.array([20.0, 60.0, 150.0])
    points, source = np.c_[r, 0 * r, 0 * r + 25.0], np.array([0, 0, 30.0])
    E = g.field(C, source, (0, 1, 0), points)[0][:, 1]
    k, R1, R2 = 2 * np.pi, np.hypot(r, 5), np.hypot(r, 55)
    te = g.reflection(C, np.degrees(np.arctan2(55, r)))[0]
    free = _free_field(k, points - source, np.array([0, 1.0, 0]))[0][:, 1]
    assert np.allclose(E / free, 1 + te * R1 / R2 * np.exp(-1j * k * (R2 - R1)), atol=3e-3)


@pytest.mark.parametrize("fc, eps", [(1e8, 70 - 899j), (1e9, 70 - 90j), (1e9, 1 - 1.8e8j)])
def test_sea_water_and_metal(fc, eps):
    g, k = fw.LayeredGround([(eps, None)]), 2 * np.pi * fc / C
    r = np.geomspace(100, 3000, 14)
    points, source = np.c_[r, 0 * r, 0 * r + 1.5], np.array([0, 0, 40.0])
    E = g.field(fc, source, (0, 1, 0), points)[0][:, 1]                         # level waves have no surface wave over such ground
    R1, R2 = np.hypot(r, 38.5), np.hypot(r, 41.5)
    te = g.reflection(fc, np.degrees(np.arctan2(41.5, r)))[0]
    free = _free_field(k, points - source, np.array([0, 1.0, 0]))[0][:, 1]
    assert np.abs(E / free - 1 - te * R1 / R2 * np.exp(-1j * k * (R2 - R1))).max() < 2e-3


def test_layers_of_one_material_are_no_layers():
    a, b = fw.LayeredGround([(SOIL, 0.3), (SOIL, 1.0), (SOIL, None)]), fw.LayeredGround([(SOIL, None)])
    assert np.allclose(a.reflection(1e9, [5, 40, 90]), b.reflection(1e9, [5, 40, 90]))
    graded = fw.LayeredGround.from_profile(lambda z: SOIL, 2.0, layers=10)
    assert np.allclose(graded.impedance(1e9, 3.0), b.impedance(1e9, 3.0))
    v, h = b.impedance(1e9, 20.0)                                                # the impedance gives the reflection back
    s = np.sin(np.radians(20))
    assert np.allclose(b.reflection(1e9, 20.0), ((s - h) / (s + h), (s - v) / (s + v)))


def test_gradual_soil_equals_a_thousand_thin_layers():
    def eps(z):
        return 3.2 - 1.2 * np.exp(-np.asarray(z) / 0.07) - 0.01j
    edges = 0.4 * (np.arange(1501) / 1500) ** 1.3
    thin = fw.LayeredGround([(complex(e), float(t)) for e, t in zip(eps((edges[1:] + edges[:-1]) / 2), np.diff(edges))]
                            + [(complex(eps(0.4)), 1.0), (7 - 0.1j, None)])
    few = fw.LayeredGround.from_profile(eps, 0.4, 16, below=[(1.4, 7 - 0.1j)])
    assert len(few.layers) == 18 and abs(few.thickness.sum() - 1.4) < 1e-9
    el = np.array([0.5, 5.0, 30.0, 60.0, 90.0])
    for f in (30e6, 1e9, 6e9, 60e9):                                             # longer and much shorter than the layers
        assert np.max(np.abs(np.array(few.reflection(f, el)) - np.array(thin.reflection(f, el)))) < 5e-3
    with pytest.raises(ValueError):
        fw.LayeredGround.from_profile(eps, 0.4, 16, below=[(0.3, 7.0)])
    with pytest.raises(ValueError):
        fw.LayeredGround([(3.0, 1.0), (4.0, None)], ramp=[0.1, 0.1])


# ---- waves over terrain ---------------------------------------------------------------------

def test_flat_ground_against_the_exact_field():
    f, g = 1e9, fw.LayeredGround([(SOIL, None)])
    r = np.geomspace(15, 900, 25)
    E = g.field(f, (0, 0, 5.0), (0, 1, 0), np.c_[r, 0 * r, 0 * r + 1.5])[0][:, 1]
    free = _free_field(2 * np.pi * f / C, np.c_[r, 0 * r, 0 * r - 3.5], np.array([0, 1.0, 0]))[0][:, 1]
    w = fw.TerrainWave([0, 1000.0], [0, 0], f, 5.0, ground=g)
    got = w.field(r, 1.5, "horizontal")
    assert np.sqrt(np.mean((db(got) - db(E / free)) ** 2)) < 0.05
    assert np.abs(got - E / free).max() < 0.01


@pytest.mark.parametrize("pol, axis", [("vertical", (0, 0, 1.0)), ("horizontal", (0, 1.0, 0))])
@pytest.mark.parametrize("ht, hr, near, far, depth, close", [(0.5, 0.3, 8, 66, -57, 0.25), (8.0, 1.0, 45, 120, -57, 1.0), (2.0, 1.0, 80, 110, -74, 0.8)])
def test_round_ground_against_the_exact_series(pol, axis, ht, hr, near, far, depth, close):
    f, a = 1e9, 200.0
    d = np.linspace(near, far, 15)
    t = d / a
    source, points = np.array([0, 0, a + ht]), np.c_[(a + hr) * np.sin(t), 0 * t, (a + hr) * np.cos(t)]
    E = sphere_dipole(a, f, source, points, axis, SOIL)
    exact = db(np.linalg.norm(E, axis=1) * np.linalg.norm(points - source, axis=1)) + 10 * np.log10(np.sin(t) / t)
    w = fw.TerrainWave([0, far + 14.0], [0, 0], f, ht, ground=SOIL, radius=a)
    error = -w.loss_db(d, hr, pol) - exact
    assert exact.min() < depth                                                  # deep behind the horizon
    assert np.abs(error).max() < close


def both_ways(x, z, fc, height, imp, a, b, smooth):
    """The same slice of ground with waves in all directions: a plain full matrix."""
    lam = C / fc
    k = 2 * np.pi / lam
    at = over.smooth_profile(x, z) if smooth else fw.TerrainWave._corners(x, z)
    fine = np.linspace(a, b, 100001)
    length = np.r_[0, np.cumsum(np.hypot(np.diff(fine), np.diff(at(fine)[0])))]
    e = np.interp(np.linspace(0, length[-1], int(length[-1] / lam * 14) + 1), length, fine)
    if not smooth:
        for corner in x[1:-1]:
            e[np.argmin(np.abs(e - corner))] = corner
    ze, mx = at(e)[0], (e[1:] + e[:-1]) / 2
    mz, slope, _ = at(mx)
    d, n = np.hypot(np.diff(e), np.diff(ze)), np.hypot(1, slope)
    nx, nz = -slope / n, 1 / n

    def wave(r):
        return over._hankel(k * r)[0] * np.exp(-1j * k * r)

    def kernels(px, pz):
        S, D = np.zeros((2, len(px), len(mx)), complex)
        for g, w in zip(*np.polynomial.legendre.leggauss(4)):
            dx, dz = px[:, None] - mx - nz * g * d / 2, pz[:, None] - mz + nx * g * d / 2
            r = np.hypot(dx, dz) + 1e-12
            h0, h1 = over._hankel(k * r)
            q = w / 2 * 0.25 * k * d * np.exp(-1j * k * r)
            S, D = S + q * h0, D + 1j * q * h1 * (nx * dx + nz * dz) / r
        return S, D
    S, D = kernels(mx, mz)
    i, h = np.arange(len(mx)), k * d / 2
    S[i, i], D[i, i] = 0.5 * h * (1 - 2j / np.pi * (np.log(h / 2) + np.euler_gamma - 1)), 0
    z0 = float(at(0.0)[0]) + height
    inc = wave(np.hypot(mx, mz - z0)) * np.sin(0.5 * np.pi * np.clip(np.minimum(mx - a, b - mx) / (6 * lam), 0, 1)) ** 2
    on = [np.linalg.solve(imp[p] * S + D + 0.5 * np.eye(len(mx)), inc) for p in range(2)]

    def field(px, up):
        pz = at(px)[0] + up
        s, t = kernels(px, pz)
        return [1 - (imp[p] * s + t) @ on[p] / wave(np.hypot(px, pz - z0)) for p in range(2)]
    return field


class OneImpedance(fw.TerrainWave):
    """The same boundary and the same two dimensions as in ``both_ways``."""

    def _impedance(self):
        return np.repeat(np.array([[np.sqrt(SOIL - 1) / SOIL], [np.sqrt(SOIL - 1)]]), self.panels, 1)

    def visible(self, x, z):
        return np.zeros(np.shape(x), bool)


def test_hills_against_a_solution_in_all_directions():
    fc, imp = 6e8, (np.sqrt(SOIL - 1) / SOIL, np.sqrt(SOIL - 1))
    rng, x = np.random.default_rng(1), np.arange(-8.0, 48.1, 1.0)
    z = sum(L / 24 * np.sin(2 * np.pi * x / L + rng.uniform(0, 6.28)) * rng.uniform(0.5, 1) for L in (7.0, 11.0, 17.0, 29.0, 43.0))
    assert np.degrees(np.arctan(np.abs(np.diff(z)))).max() > 30
    r = np.linspace(5, 34, 40)
    exact = both_ways(x, z, fc, 2.0, imp, -6.0, 44.0, True)(r, 1.5)
    w = OneImpedance(x, z, fc, 2.0)
    for p, pol in enumerate(("vertical", "horizontal")):
        assert np.sqrt(np.mean((db(w.field(r, 1.5, pol)) - db(exact[p])) ** 2)) < 0.15


def test_deep_shadows_do_not_depend_on_the_panels():
    rng = np.random.default_rng(3)
    x, r = np.arange(-20, 801, 4.0), np.arange(60, 760, 10.0)
    z = sum(a * np.sin(2 * np.pi * x / L + rng.uniform(0, 6)) for L, a in ((400, 12), (170, 5), (60, 1.2)))
    a, b = (np.stack([w.loss_db(r, 1.5, p) for p in ("vertical", "horizontal")]) for w in (fw.TerrainWave(x, z, 9e8, 10.0, ground=SOIL, detail=q) for q in (0.15, 0.06)))
    assert b.max() > 60 and np.abs(a - b)[b < 45].max() < 0.2 and np.abs(a - b)[b < 65].max() < 1.5


class DrySoil(OneImpedance):
    def _impedance(self):
        soil = 3.0 - 0.01j
        return np.repeat(np.array([[np.sqrt(soil - 1) / soil], [np.sqrt(soil - 1)]]), self.panels, 1)


@pytest.mark.parametrize("group, worst", [("450 MHz", (0.04, 0.6, 1.5)), ("2.5 GHz", (0.04, 0.5, None)),
                                          ("round, 5000 m above the level of the Moon", (0.05, 1.0, 2.0)), ("round, 1000 m above a level of 20 km radius", (0.08, 0.15, None))])
def test_deep_shadows_against_the_exact_field(group, worst):
    """Steep slices of the Moon, solved with waves in all directions and spectral accuracy (tools/exact_ground.py), on flat and round worlds."""
    data, e, loss = np.load(Path(__file__).parent / "data/exact_hills.npz"), [], []
    for name in sorted({k.rsplit("/", 1)[0] for k in data.files if k.startswith(group + "/")}):
        x, z, r, want = (data[f"{name}/{v}"] for v in ("x", "z", "r", "loss_db"))
        fc, height, receiver, radius = data[f"{name}/setup"][:4]
        k = (x > -height - 8) & (x < r[-1] + 16)
        w = DrySoil(x[k], z[k], fc, height, radius=radius or None)
        e.append(np.stack([w.loss_db(r[::2], receiver, p) for p in ("vertical", "horizontal")]) - want[:, ::2])
        loss.append(want[:, ::2])
    e, loss = np.concatenate(e, 1), np.concatenate(loss, 1)
    assert np.abs(e[loss < 40]).max() < 0.15
    for low, limit in zip((40, 60, 80), worst):
        k = (loss >= low) & (loss < low + 20)
        assert limit is None or k.sum() > 9 and np.sqrt(np.mean(e[k] ** 2)) < limit


@pytest.mark.parametrize("radius", [None, 1737.4e3])
def test_deep_shadows_are_the_same_from_either_end(radius):
    data = np.load(Path(__file__).parent / "data/exact_hills.npz")
    x, z, e, loss = data["450 MHz/apollo17_210_322/x"], data["450 MHz/apollo17_210_322/z"] + 5000.0, [], []
    for a in (4, 12, 20):
        for b in (44, 56, 60, 64):
            one, two = x[a - 4:b + 5], x[a - 4:b + 5][::-1]
            zz, d = z[a - 4:b + 5], [x[b] - x[a]]
            there, back = fw.TerrainWave(one - x[a], zz, 4.5e8, 4.0, ground=SOIL, radius=radius), fw.TerrainWave(x[b] - two, zz[::-1], 4.5e8, 2.0, ground=SOIL, radius=radius)
            for p in ("vertical", "horizontal"):
                loss.append(there.loss_db(d, 2.0, p)[0])
                e.append(back.loss_db(d, 4.0, p)[0] - loss[-1])
    e, loss = np.abs(e), np.array(loss)
    assert (loss > 60).sum() > 5 and e[loss < 60].max() < 0.5 and np.median(e[(loss >= 60) & (loss < 80)]) < 0.5


def test_a_sharp_crest_against_a_solution_in_all_directions():
    fc, imp = 6e8, (np.sqrt(SOIL - 1) / SOIL, np.sqrt(SOIL - 1))
    x, z = np.array([-8.0, 10.0, 18.0, 22.0, 60.0]), np.array([0, 0, 3.0, 0, 0])
    r = np.r_[np.linspace(4, 16, 6), np.linspace(24, 38, 10)]
    exact = both_ways(x, z, fc, 2.0, imp, -6.0, 48.0, False)(r, 1.5)
    w = OneImpedance(x, z, fc, 2.0, smooth=False)
    for p, pol in enumerate(("vertical", "horizontal")):
        level, error = db(exact[p]), db(w.field(r, 1.5, pol)) - db(exact[p])
        assert level.min() < -15 and np.sqrt(np.mean(error ** 2)) < 0.4


def test_numpy_and_compiled_solutions_are_the_same(monkeypatch):
    if not over.HAVE_NUMBA:
        pytest.skip("numba is not installed")
    x = np.arange(0, 121.0, 4.0)
    z = 3 * np.sin(x / 9.0)
    a = fw.TerrainWave(x, z, 9e8, 4.0, ground=[(0, SOIL), (60.0, "wet-ground")], radius=5000.0)
    first = a.field([20.0, 60.0, 110.0], [1.0, 2.0, 0.3])
    monkeypatch.setattr(over, "HAVE_NUMBA", False)
    b = fw.TerrainWave(x, z, 9e8, 4.0, ground=[(0, SOIL), (60.0, "wet-ground")], radius=5000.0)
    assert a.panels == b.panels and np.allclose(first, b.field([20.0, 60.0, 110.0], [1.0, 2.0, 0.3]), atol=1e-6)


@pytest.mark.parametrize("compiled", [True, False])
def test_far_ground_sends_through_a_few_sources(monkeypatch, compiled):
    """The fast way gives the fields of the sum over all panels, also where the pieces of ground begin at other places."""
    if compiled and not over.HAVE_NUMBA:
        pytest.skip("numba is not installed")
    monkeypatch.setattr(over, "HAVE_NUMBA", compiled)
    name = "_fewer_numba" if compiled else "_fewer_numpy"
    rng, x, few, fewer, march = np.random.default_rng(5), np.arange(0, 1501, 5.0), [], getattr(over, name), over._march
    z = sum(a * np.sin(2 * np.pi * x / L + rng.uniform(0, 6)) for L, a in ((700, 25), (260, 9), (90, 2)))
    r, X, H = np.arange(20, 1400, 5.0), np.linspace(20, 1400, 36), np.linspace(-20, 60, 14)

    def fields():
        w = fw.TerrainWave(x, z, 2.4e9, 8.0, ground=SOIL)
        return np.concatenate([w.field(r, 1.5, "horizontal"), np.nan_to_num(w.picture(X, H)).ravel()])
    monkeypatch.setattr(over, name, lambda *q: few.append(fewer(*q)) or few[-1])
    fast = fields()
    count = [len(q[0]) for q in few if len(q[0])]
    assert len(count) > 15 and np.mean(count) < 20
    monkeypatch.setattr(over, name, lambda *q: (np.zeros(0, int), None))
    monkeypatch.setattr(over, "_march", lambda *q: march(*q, block=80))
    assert np.abs(fast - fields()).max() < 1e-5


def test_horizon_and_visibility():
    rng = np.random.default_rng(3)
    X, Z = np.sort(rng.uniform(0, 100, 300)), np.cumsum(rng.normal(0, 0.3, 300))
    slow = [np.max(np.arctan2(Z[:i] - Z[i], X[i] - X[:i])) for i in range(1, 300)]
    assert np.allclose(over._horizon(X, Z)[1:], slow)
    w = fw.TerrainWave([0, 40, 50, 60, 200.0], [0, 0, 8.0, 0, 0], 3e8, 5.0)
    seen = w.visible([30, 70, 180, 180], [1.0, 1.0, 1.0, 30.0])
    assert list(seen) == [True, False, False, True]
    assert w.loss_db(180.0, 1.0)[0] > w.loss_db(180.0, 30.0)[0] + 6


def test_picture_and_wrong_input():
    w = fw.TerrainWave([0, 30, 40, 50, 100.0], [0, 0, 6.0, 0, 0], 3e8, 5.0)
    assert w.visible([0, 0], [1.0, 9.0]).all() and np.isfinite(w.picture([0.0], [8.0])).all()                 # places at the mast itself
    p = w.picture(np.linspace(5, 95, 10), np.linspace(-6, 12, 8), "horizontal")
    assert p.shape == (8, 10) and np.isnan(p[0]).all() and np.isfinite(p[-1]).all()
    gain = w.path_gain_db(90.0, 2.0) + w.loss_db(90.0, 2.0)
    assert np.allclose(gain, 20 * np.log10(C / 3e8 / (4 * np.pi * np.hypot(90, w.surface(90.0) + 2.0 - w.surface(0.0) - 5.0))))
    with pytest.raises(ValueError):
        fw.TerrainWave([0, 10, 5], [0, 0, 0], 1e9, 2.0)
    with pytest.raises(ValueError):
        w.field(150.0, 1.0)
