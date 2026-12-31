"""Whole towns: several bounces, waves over several roofs, trees from a map of heights."""
import numpy as np
import pytest

import propagon as pg
from propagon import kernels, treemap
from propagon.rooftops import behind_edges
from propagon.scene import Scene

FC = 2e9


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _three_houses(material="itu-metal"):
    sc = Scene()
    for box, h in ((_box(0, 0, 30, 12), 15), (_box(0, 30, 24, 42), 12), (_box(40, 5, 52, 40), 18)):
        sc.add_building(box, height=h, material=material)
    return sc


TX = np.array([-15.0, 20.0, 8.0])
RX = np.array([[34.0, 21.0, 1.5], [46.0, -6.0, 1.5], [12.0, 50.0, 1.5], [34.0, 45.0, 1.5], [36.0, -10.0, 1.5]])
DIFFUSE = dict(los=False, reflection=True, ground=False, diffraction=False, scattering=True, scattering_coefficient=0.4,
               wall_model="half-space")


def _by_kind(p):
    """Power at every receiver by the contacts of the paths, such as ``"RS"``."""
    out, g = {}, np.nan_to_num(p.path_gain("V"))
    for n, m in np.argwhere(p.valid):
        name = "".join({1: "R", 3: "S"}.get(int(x), "") for x in p.interactions[n, m])
        out.setdefault(name, np.zeros(p.n_rx))[n] += g[n, m]
    return out


# --------------------------------------------------------------------------- #
# Several bounces
# --------------------------------------------------------------------------- #
def test_two_scatterings_equal_the_sum_over_all_pairs_of_tiles():
    """Metal walls: the drawn power of S-S, R-S and S-R against sums over every tile (and mirror)."""
    sc = _three_houses()
    rt = pg.RayTracer(sc, tile_size=2.0, **DIFFUSE)
    c, area, n, _ = rt._tiles()
    n = n * np.where(sc.inside(c + 0.05 * n) >= 0, -1, 1)[:, None]            # outwards
    up = c[:, 2] > 1e-6
    c, area, n, F = c[up], area[up], n[up], rt.faces
    f = F.tri_face[rt._tile_tri][up]

    def light(src, mirror=None):
        """What the tiles get from a source of 1 W in all directions, straight or over a mirror."""
        out, im = np.zeros(len(c)), src
        if mirror is not None:
            h = src @ F.normal[mirror] - F.offset[mirror]
            im = src - 2 * h * F.normal[mirror]
        v = im - c
        r = np.linalg.norm(v, axis=1)
        cos = (v * n).sum(1) / r
        i = np.flatnonzero(cos > 1e-6)
        if mirror is None:
            i = i[~rt._blocked(np.repeat(src[None], len(i), 0), c[i] + 0.01 * n[i])]
        else:
            i = i[(c[i] @ F.normal[mirror] - F.offset[mirror]) * h > 1e-6]
            q, on = rt._plane_point(np.repeat(im[None], len(i), 0), c[i], np.full(len(i), mirror))
            i, q = i[on], q[on]
            free = ~rt._blocked(np.repeat(src[None], len(i), 0), q) & ~rt._blocked(q, c[i] + 0.01 * n[i])
            i = i[free]
        out[i] = cos[i] / (4 * np.pi * r[i] ** 2)
        return out

    S2 = 0.16
    faces = np.unique(f)
    first = light(TX)
    mirrored = (1 - S2) * sum(light(TX, q) for q in faces)
    second = np.zeros(len(c))
    for a in np.flatnonzero(first > 0):
        v = c - c[a]
        r2 = np.maximum((v * v).sum(1), 1e-9)
        c1, c2 = v @ n[a] / np.sqrt(r2), -(v * n).sum(1) / np.sqrt(r2)
        i = np.flatnonzero((c1 > 1e-6) & (c2 > 1e-6))
        i = i[~rt._blocked(np.repeat((c[a] + 0.01 * n[a])[None], len(i), 0), c[i] + 0.01 * n[i])]
        second[i] += first[a] * S2 * area[a] * c1[i] * c2[i] / (np.pi * r2[i])
    lam = pg.geometry.wavelength(FC)
    seen = np.array([light(x) for x in RX]) * 4 * S2 * area * lam ** 2 / (4 * np.pi)
    over = np.array([(1 - S2) * sum(light(x, q) for q in faces) for x in RX]) * 4 * S2 * area * lam ** 2 / (4 * np.pi)
    want = {"SS": seen @ second, "RS": seen @ mirrored, "SR": over @ first}
    runs = [_by_kind(pg.RayTracer(sc, seed=s, tile_size=2.0, scattering_depth=2, scattering_rays=(200_000, 4000), scattering_paths=300,
                                  tiles_per_user=400, **DIFFUSE).trace(TX, RX, FC)) for s in range(6)]
    for kind, w in want.items():
        x = np.array([r.get(kind, np.zeros(len(RX))) for r in runs])
        strong = w > 0.05 * w.max()
        error = np.abs(10 * np.log10(x.mean(0)[strong] / w[strong]))
        assert strong.sum() >= 2 and error.max() < 1.0, (kind, error)


@pytest.fixture(scope="module")
def street():
    sc = _three_houses("itu-concrete")
    kw = dict(scattering=True, wall_model="slab", tiles_per_user=100, scattering_depth=3, scattering_rays=(50_000, 500))
    return sc, kw


def test_the_draw_does_not_depend_on_the_other_receivers_nor_on_the_carrier(street):
    sc, kw = street
    rt = pg.RayTracer(sc, **kw)
    every, alone = rt.trace(TX, RX, FC), pg.RayTracer(sc, **kw).trace(TX, RX[3:4], FC)
    several = lambda p, r: np.flatnonzero(p.valid[r] & (p.kind[r] == 4) & (p.order[r] > 1))      # noqa: E731
    a, b = several(every, 3), several(alone, 0)
    assert len(a) > 10 and np.array_equal(every.points[3, a], alone.points[0, b], equal_nan=True)
    assert np.allclose(np.abs(every.a[3, a]), np.abs(alone.a[0, b]), rtol=1e-9)              # their phases are random
    high = rt.trace(TX, RX, 28e9)
    at = lambda p, r, i: set(map(tuple, np.round(np.nan_to_num(p.points[r, i]).reshape(len(i), -1), 9)))      # noqa: E731
    assert at(high, 3, several(high, 3)) == at(every, 3, a)
    assert at(pg.RayTracer(sc, seed=5, **kw).trace(TX, RX, FC), 3, a[:5]) != at(every, 3, a[:5])


def test_every_leg_of_the_drawn_paths_is_free_and_mirrors_reflect(street):
    sc, kw = street
    rt = pg.RayTracer(sc, **kw)
    p = rt.trace(TX, RX, FC)
    n, m = np.nonzero(p.valid & (p.kind == 4) & (p.order > 1))
    assert set(p.order[n, m]) == {2, 3} and {1, 3} <= set(p.interactions[n, m].ravel())
    exact = []
    for a, b in zip(n, m):
        k = p.order[a, b]
        way = np.vstack([TX, p.points[a, b, :k], RX[a]])
        d = np.diff(way, axis=0)
        r = np.linalg.norm(d, axis=1)
        assert p.delay[a, b] == pytest.approx(r.sum() / 299792458.0, rel=1e-9)
        d /= r[:, None]
        assert np.allclose(p.dod[a, b], d[0], atol=1e-6) and np.allclose(p.doa[a, b], -d[-1], atol=1e-6)
        for j in np.flatnonzero(p.interactions[a, b, :k] == 1):
            bend = d[j + 1] - d[j]                                             # at a mirror only the part along its normal turns round
            exact.append(np.abs(bend / np.linalg.norm(bend)).max() > 1 - 1e-9)
    # the image method gives the point on the mirror; only where that misses the wall the ray that came close by is kept
    assert len(exact) > 50 and np.mean(exact) > 0.8, np.mean(exact)
    way = np.concatenate([np.broadcast_to(TX, (len(n), 1, 3)), p.points[n, m]], 1)
    for j in range(p.points.shape[2]):
        w = np.flatnonzero(p.order[n, m] > j)
        back = way[w, j] - way[w, j + 1]
        r = np.linalg.norm(back, axis=1)
        assert (sc.inside(way[w, j + 1] + (np.minimum(0.01, r / 2) / r)[:, None] * back) < 0).all()      # the legs arrive from outside


def test_one_contact_changes_nothing_and_bad_values_are_refused(street):
    sc, kw = street
    a, b = (pg.RayTracer(sc, scattering=True, tiles_per_user=100, **q).trace(TX, RX, FC) for q in ({}, dict(scattering_depth=1)))
    assert np.array_equal(a.a, b.a) and np.array_equal(a.valid, b.valid)
    for bad in (dict(scattering_depth=0), dict(scattering_depth=7), dict(scattering_rays=(1000,)), dict(scattering_paths=0)):
        with pytest.raises(ValueError):
            pg.RayTracer(sc, **bad)


def test_energy_is_kept_in_a_closed_yard():
    """In a yard of metal walls that scatter everything, the field from any number of contacts is finite and falls with each."""
    sc = _three_houses()
    p = pg.RayTracer(sc, tile_size=2.0, scattering_depth=5, scattering_rays=(100_000, 1000), tiles_per_user=300, **{**DIFFUSE, "scattering_coefficient": 1.0}).trace(TX, RX, FC)
    g = np.nan_to_num(p.path_gain("V"))
    power = [np.where(p.valid & (p.order == k), g, 0).sum() for k in range(1, 6)]
    assert all(np.array(power) > 0) and power[4] < power[1]
    assert set(p.interactions[p.valid & (p.kind == 4)].ravel()) == {0, 3}      # nothing is left for mirrors


def test_both_engines_find_the_same_paths(street):
    sc, kw = street
    a, b = (pg.RayTracer(sc, engine=e, **dict(kw, scattering_rays=(5000, 200))).trace(TX, RX[:2], FC) for e in ("bvh", "brute"))
    assert np.allclose(np.sort(np.nan_to_num(a.path_gain()).sum(1)), np.sort(np.nan_to_num(b.path_gain()).sum(1)), rtol=1e-6)


def test_a_contact_on_a_moving_bus_shifts_the_frequency():
    from propagon.objects import box
    sc, v = _three_houses("itu-concrete"), np.array([0.0, 12.0, 0.0])
    sc.add_object(box(12, 2.5, 4, name="bus", position=(34, 14, 0), orientation=(90, 0, 0), velocity=v))
    p = pg.RayTracer(sc, scattering=True, wall_model="slab", scattering_depth=3, scattering_rays=(50_000, 2000), tiles_per_user=50).trace(TX, RX, FC)
    n, m = np.nonzero(p.valid & (p.kind == 4) & (p.order > 1))
    seen = 0
    for a, b in zip(n, m):
        way = np.vstack([TX, p.points[a, b, :p.order[a, b]], RX[a]])
        on = np.r_[False, np.all(np.abs(way[1:-1] - [34, 14, 2]) < [1.2501, 6.0001, 2.0001], 1), False]
        # contacts on the bus move with it, the others stay: right to first order for mirrors too, as their way is the shortest
        length = lambda t: np.linalg.norm(np.diff(way + on[:, None] * v * t, axis=0), axis=1).sum()      # noqa: E731
        assert p.doppler[a, b] == pytest.approx(-(length(1e-4) - length(-1e-4)) / 2e-4 / pg.geometry.wavelength(FC), abs=0.05)
        seen += on.any()
    assert seen > 20 and np.abs(p.doppler[n, m]).max() > 20


# --------------------------------------------------------------------------- #
# Waves over roofs
# --------------------------------------------------------------------------- #
def test_level_edges_leave_one_part_in_n_plus_one():
    """Many edges of one height with equal gaps, seen level: exactly 1 / (N + 1) of the field (Lee 1978)."""
    k = 2 * np.pi / 0.1
    for n in (1, 2, 5, 12, 30):
        f = behind_edges(np.full((1, n + 1), 40.0), np.zeros((1, n)), k)[0]
        assert abs(f) * (n + 1) == pytest.approx(1.0, abs=2e-3)


def marched(pieces, turns, k):
    """The same black screens by another method: the wave above them on a grid of heights, carried from one to the next by Fourier transforms."""
    def soft(v, start, stop):
        return np.cos(np.pi / 2 * np.sin(np.pi / 2 * np.clip((np.abs(v) - start) / (stop - start), 0, 1)) ** 2) ** 2
    th = 2 * np.sin(np.asarray(turns) / 2)
    r, x = np.asarray(pieces), np.cumsum(pieces)
    y = np.r_[0, np.cumsum((np.sum(th * (x[-1] - x[:-1])) / x[-1] - np.r_[0, np.cumsum(th)]) * r)]
    n, dy = 2 ** 14, np.pi / (6 * k)
    h = y[1:-1].mean() + (np.arange(n) - n / 2) * dy
    ky, frame = 2 * np.pi * np.fft.fftfreq(n, dy), soft(np.arange(n) - n / 2, 0.35 * n, 0.5 * n)
    u = np.exp(-1j * k * h ** 2 / (2 * r[0])) * np.sqrt(x[-1] / r[0]) * soft(h / r[0], 2, 3.5) * frame
    for m in range(len(th)):
        u = u * np.clip((h - y[m + 1]) / dy + 0.5, 0, 1)
        if m < len(th) - 1:
            u = np.fft.ifft(np.fft.fft(u) * np.exp(1j * ky ** 2 * r[m + 1] / (2 * k)) * soft(ky, 2 * k, 3.5 * k)) * frame
    return np.sum(u * np.exp(-1j * k * h ** 2 / (2 * r[-1])) * soft(h / r[-1], 2, 3.5)) * dy * np.sqrt(k / (2 * np.pi * r[-1]))


@pytest.mark.parametrize("pieces, heights", [
    ([60, 0.6, 25], [0.0, 0.3]),                                               # a step up half a metre before the edge that counts
    ([60, 0.6, 25], [0.0, -0.4]),
    ([200, 12, 2, 9, 0.7, 20], [0, -0.5, 0.2, 0.1, -0.2]),
    ([90, 1, 1, 1, 1, 1, 1, 15], [0, -0.5, 0.1, -0.6, 0, -0.4, 0.1]),          # a rugged roof
    ([80, 15, 15, 40], [0, -30, 0.5]),                                         # an edge so low that it does not matter
])
def test_edges_that_are_close_together(pieces, heights):
    """Roof edges half a metre apart and edges a little below the others."""
    k = 2 * np.pi / 0.3
    z = np.r_[3.0, heights, -9.0]
    slope = np.arctan2(np.diff(z), pieces)
    f = abs(behind_edges([pieces], [slope[:-1] - slope[1:]], k)[0])
    assert 20 * np.log10(f / abs(marched(pieces, slope[:-1] - slope[1:], k))) == pytest.approx(0, abs=0.1)


def test_one_edge_is_the_fresnel_integral():
    from scipy.special import fresnel
    k, r1, r2 = 2 * np.pi / 0.1, 400.0, 20.0
    for turn in (-0.05, -0.01, 0.0, 0.02, 0.3):
        nu = 2 * np.sin(turn / 2) * np.sqrt(2 * r1 * r2 / (0.1 * (r1 + r2)))
        s, c = fresnel(nu)
        want = abs((1 + 1j) / 2 * ((0.5 - c) - 1j * (0.5 - s)))
        assert abs(behind_edges([[r1, r2]], [[turn]], k)[0]) == pytest.approx(want, rel=2e-3)


def _rows(heights=(15.0, 15.0, 15.0)):
    sc = Scene()
    for x, h in zip((50, 90, 130), heights):
        sc.add_building(_box(x, -60, x + 12, 60), height=h)
    return sc


def _roofs(sc, tx, rx, fc, **kw):
    """The paths without and with waves over the roofs, nothing but edges."""
    return [pg.RayTracer(sc, reflection=False, roof_waves=o, **kw).trace(tx, np.atleast_2d(rx), fc) for o in (False, True)]


def _loss(p, pol="V"):
    """Loss in dB behind the roofs over that in empty space along the way of the strongest path, for the first receiver."""
    g = np.where(p.valid[0], np.nan_to_num(p.path_gain(pol)[0]), 0)
    m = int(g.argmax())
    return -10 * np.log10(g.sum() * (4 * np.pi * p.delay[0, m] * p.fc) ** 2)


def test_a_street_behind_three_rows_gets_a_path_over_the_roofs():
    sc, tx, rx = _rows(), np.array([0.0, 0.0, 13.0]), np.array([[160.0, 0, 1.5], [160.0, 10.0, 1.5], [30.0, 0, 1.5]])
    before, after = _roofs(sc, tx, rx, 3.5e9)
    assert not before.valid[:2].any() and after.valid[:2].sum() == 2
    m = int(np.flatnonzero(after.valid[0])[0])
    assert after.kind[0, m] == 2 and after.order[0, m] == 2 and list(after.interactions[0, m][:2]) == [2, 2]
    # the string from the mast over the near edge of the first row to the far edge of the last one
    assert np.allclose(after.points[0, m, :2], [[50, 0, 15], [142, 0, 15]], atol=1e-6)
    assert after.delay[0, m] * 299792458.0 == pytest.approx(np.hypot(50, 2) + 92 + np.hypot(18.0, 13.5), abs=1e-3)
    assert np.allclose(after.dod[0, m], np.array([50, 0, 2]) / np.hypot(50, 2)) and np.allclose(after.doa[0, m], np.array([-18, 0, 13.5]) / 22.5)
    assert np.array_equal(after.a[2][after.valid[2]], before.a[2][before.valid[2]])                 # in view of the mast nothing changes


def test_one_flat_roof_agrees_with_the_full_solution():
    """Mean loss 4 to 16 m behind a block of concrete, 12 m wide and 15 m high, 900 MHz, mast 150 m away. The reference is a boundary
    integral solution of Maxwell's equations in two dimensions (method of moments, the ground a mirror)."""
    sc = Scene()
    sc.add_building(_box(150, -200, 162, 200), height=15, material="itu-concrete")
    x = 162 + np.linspace(4, 16, 13)
    rx = np.array([(a, 0, b) for a in x for b in (1.0, 2.0, 3.0)])
    full = {12.0: (56.9, 49.9), 15.02: (56.0, 46.6), 15.3: (54.8, 47.7), 16.0: (54.4, 47.1), 17.0: (53.5, 46.8)}     # height of the mast: H, V

    def loss(p, pol):
        q = (4 * np.pi * p.delay * p.fc) ** 2
        return -10 * np.log10(np.where(p.valid, np.nan_to_num(p.path_gain(pol)) * q, 0).sum(1).mean())
    for z, want in full.items():
        old, new = _roofs(sc, np.array([0.0, 0.0, z]), rx, 9e8, los=False)
        for pol, w in zip("HV", want):
            assert abs(loss(new, pol) - w) < 4.0, (z, pol, loss(new, pol))
            if old.valid.any():                                                # the edge alone, without the roof before it
                assert abs(loss(old, pol) - w) > 5.5


def test_nothing_jumps_when_the_mast_rises_past_the_roofs():
    """Below the roofs the way touches several edges, above them one: two kinds of path that have to meet."""
    sc, rx = _rows(), np.array([160.0, 0, 1.5])
    up = np.array([-3, -1, -0.3, -0.1, -0.01, 0, 0.01, 0.1, 0.3, 1, 3])
    loss = np.array([_loss(_roofs(sc, np.array([0.0, 0.0, 15 + z]), rx, 1.8e9)[1]) for z in up])
    assert (np.diff(loss) < 0).all() and np.abs(np.diff(loss)[3:7]).max() < 0.8


def test_lower_roofs_weaken_the_wave_over_a_higher_one():
    tx, rx = np.array([0.0, 0.0, 16.0]), np.array([160.0, 0, 1.5])
    low, level = (_roofs(_rows(h), tx, rx, 3.5e9) for h in ((0.5, 0.5, 15.0), (15.0, 15.0, 15.0)))
    assert _loss(low[0]) == pytest.approx(_loss(level[0]), abs=1e-6)              # one edge alone knows nothing of the rows before
    assert _loss(level[1]) > _loss(low[1]) + 2 > _loss(low[0]) + 2


# --------------------------------------------------------------------------- #
# Trees from a map of heights
# --------------------------------------------------------------------------- #
def _belt():
    sc, x = Scene(), np.arange(-100, 101, 2.0)
    h = np.zeros((101, 101))
    h[:, 50:55] = 12.0                                                         # 10 m deep, 12 m high
    return sc, sc.set_tree_map(h, x, x)


def test_a_belt_of_trees_costs_what_weissberger_measured():
    sc, trees = _belt()
    for fc, want in ((1e9, 4.5), (3.5e9, 0.45 * 3.5 ** 0.284 * 10), (28e9, 0.45 * 28 ** 0.284 * 10)):
        assert float(treemap.leaf_loss_db(10.0, fc)) == pytest.approx(want, rel=1e-6)
        assert trees.loss_db([[-60, 0, 6.0]], [[60, 0, 6.0]], fc)[0] == pytest.approx(want, abs=0.25)
    assert treemap.leaf_loss_db(14.0, 5e9) == pytest.approx(1.33 * 5 ** 0.284 * 14 ** 0.588, rel=0.01)      # both formulas meet
    # just below the top the wave over the crowns is the stronger one, and above them nothing is lost
    assert trees.loss_db([[-60, 0, 11.9]], [[60, 0, 11.9]], 28e9)[0] == pytest.approx(6.0, abs=1.0)
    assert trees.loss_db([[-60, 0, 12.1]], [[60, 0, 12.1]], 28e9)[0] == 0
    assert trees.loss_db([[-60, 0, 1.5]], [[60, 0, 1.5]], 28e9)[0] == 0                                       # between the trunks
    lam = pg.RayTracer(sc).trace([-60, 0, 6.0], [[60, 0, 6.0]], 3.5e9)
    sc.set_tree_map(None)
    free = pg.RayTracer(sc).trace([-60, 0, 6.0], [[60, 0, 6.0]], 3.5e9)
    lost = 10 * np.log10(free.path_gain()[0][free.kind[0] == 0] / lam.path_gain()[0][lam.kind[0] == 0])
    assert lost[0] == pytest.approx(float(trees.loss_db([[-60, 0, 6.0]], [[60, 0, 6.0]], 3.5e9)[0]), abs=1e-9)


def test_compiled_and_array_code_agree_and_buildings_have_no_trees(monkeypatch):
    G, x, sc = np.random.default_rng(0), np.arange(-100, 101, 2.0), Scene()
    sc.add_building(_box(-20, -20, 20, 20), height=10)
    trees = sc.set_tree_map(np.where(G.random((101, 101)) < 0.2, G.uniform(3, 15, (101, 101)), 0), x, x)
    near = np.abs(x) < 22.9
    assert 0.1 < trees.cover < 0.25 and not np.isfinite(trees.top[near][:, near]).any()
    a, b = (np.c_[G.uniform(-120, 120, (800, 2)), G.uniform(0, 25, 800)] for _ in range(2))
    b[:5], b[5:10, :2] = a[:5], a[5:10, :2]                                    # no length, and straight up
    want = trees.crossed(a, b)
    monkeypatch.setattr(kernels, "HAVE_NUMBA", False)
    got = trees.crossed(a, b)
    assert np.allclose(got[0], want[0], atol=1e-9) and np.allclose(np.maximum(got[1], -1e9), np.maximum(want[1], -1e9), atol=1e-6)
    with pytest.raises(ValueError):
        sc.set_tree_map(np.zeros((3, 4)), x, x)
    with pytest.raises(ValueError):
        sc.set_tree_map(np.zeros((3, 3)), [0, 1, 3], [0, 1, 2])


def test_the_open_map_is_read_at_the_places_of_the_scene(monkeypatch):
    from propagon import terrain
    sc = Scene(origin=(51.53, -0.13))
    sc.add_building(_box(-40, -30, -20, 30), height=10)
    sc.add_building(_box(20, -30, 40, 30), height=10)
    asked = {}

    def heights(lat, lon, cache_dir=None):
        asked.update(lat=lat, lon=lon, cache=cache_dir)
        return np.where(np.abs(lon + 0.13) < 1e-4, 9.0, 0.0)                    # a row of trees in the middle of the street
    monkeypatch.setattr(terrain, "fetch_tree_heights", heights)
    trees = sc.fetch_tree_map(cache_dir="here")
    assert asked["cache"] == "here" and abs(asked["lat"].mean() - 51.53) < 1e-4
    on = np.isfinite(trees.top)
    assert on.any() and set(np.flatnonzero(on.any(0)) * trees.step + trees.x0) <= set(np.arange(-8.0, 9.0, 2.0))
    with pytest.raises(ValueError):
        Scene().fetch_tree_map()


# --------------------------------------------------------------------------- #
# All of it in files, maps and the other tracers
# --------------------------------------------------------------------------- #
def test_a_scenario_file_keeps_the_trees_and_the_settings(tmp_path):
    from propagon import atlas
    sc = _three_houses("itu-concrete")
    x = np.arange(-60, 61, 2.0)
    sc.set_tree_map(np.where(np.hypot(*np.meshgrid(x - 35, x - 25)) < 6, 9.0, 0.0), x, x, medium="oak")
    kw = dict(scattering=True, tiles_per_user=50, scattering_depth=2, scattering_rays=(20_000, 200), roof_waves=True, scattering_paths=20)
    made = atlas.trace_scenario("yard", sc, {"bs": TX[None]}, {"grid": RX}, [FC], max_paths=12, **kw)
    assert made.meta["pruning"]["keep_scattered_power"]
    made.save(tmp_path / "yard.pgs")
    back = atlas.load(tmp_path / "yard.pgs")
    trees = back.scene().tree_map
    assert trees.medium.name == sc.tree_map.medium.name and np.array_equal(trees.top, sc.tree_map.top) and trees.step == 2.0
    rt = back.make_tracer()
    assert rt.roof_waves and rt.scattering_depth == 2 and rt.scattering_rays == (20_000, 200) and rt.scattering_paths == 20
    old = back.paths("bs", "grid", FC)
    new = back.retrace(FC).paths("bs", "grid", FC)
    assert np.allclose(np.abs(np.where(old.valid[..., None, None], old.a, 0)), np.abs(np.where(new.valid[..., None, None], new.a, 0)), rtol=1e-4)
    # nothing new is named in a file that does not use it
    plain = atlas.tracer_settings(pg.RayTracer(_three_houses(), scattering=True))
    assert not {"roof_waves", "scattering_depth", "scattering_rays", "scattering_paths"} & set(plain)


def test_what_cannot_follow_says_so():
    sc = _three_houses("itu-concrete")
    from propagon import radiomap as rm
    surface = rm.ground(np.arange(32, 39, 3.0), np.arange(15, 24, 3.0), scene=sc)
    with pytest.warns(UserWarning, match="several roofs"):
        rm.radio_map(TX[None], surface, FC, tracer=pg.RayTracer(sc, roof_waves=True), method="sbr", samples=1000)
    pytest.importorskip("torch")
    from propagon.difftrace import DiffTracer
    with pytest.raises(ValueError, match="roof_waves"):
        DiffTracer(pg.RayTracer(sc, roof_waves=True), FC)
    x = np.arange(-60, 61, 2.0)
    sc.set_tree_map(np.full((61, 61), 9.0), x, x)
    with pytest.warns(UserWarning, match="trees"):
        DiffTracer(pg.RayTracer(sc), FC)


def test_city_scenes_can_have_trees(monkeypatch):
    from propagon import terrain
    from propagon.atlas import city
    ring = [[-0.1312, 51.5298], [-0.1308, 51.5298], [-0.1308, 51.5302], [-0.1312, 51.5302], [-0.1312, 51.5298]]
    doc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"height": 12.0}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    monkeypatch.setattr(terrain, "fetch_tree_heights", lambda lat, lon, cache_dir=None: np.full(np.shape(lat), 8.0))
    kw = dict(geojson=doc, terrain=False)
    bare, _ = city.city_scene(51.53, -0.13, 120.0, **kw)
    green, sources = city.city_scene(51.53, -0.13, 120.0, trees=True, **kw)
    assert bare.tree_map is None and green.tree_map.cover > 0.3 and terrain.TREE_HEIGHTS_ATTRIBUTION in sources
    assert city.TOWN_TRACER["scattering_depth"] == 3 and city.TOWN_TRACER["roof_waves"]
