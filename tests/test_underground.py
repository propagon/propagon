"""Tunnels, soil and rock (propagon.underground) against exact solutions and separate calculations."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import propagon as pg
from propagon import underground as ug
from propagon.tunnel import Tunnel
from propagon.underground import earth as ue
from propagon.underground import line as ul
from propagon.underground import scatter as us

C = 299792458.0
EPS = 5 - 0.2j


# ---- cross-sections --------------------------------------------------------------------
def test_modes_of_a_rectangle_and_a_circle_are_exact():
    m, n = np.meshgrid(np.arange(1, 40), np.arange(1, 40))
    exact = np.sort(np.pi * np.hypot(m / 6, n / 4).ravel())[:60]
    # a flat arch is solved with elements, unlike a rectangle in a line
    assert np.max(np.abs(ug.rectangle(6, 4).modes(60).kt / exact - 1)) < 1e-3
    c = ug.circle(6).modes(300)
    zeros = np.array([2.404825557695773, 3.831705970207512, 3.831705970207512, 5.135622301840683, 5.135622301840683, 5.520078110286311])
    assert np.max(np.abs(c.kt[:6] * 3 / zeros - 1)) < 1e-10            # though the tunnel ends in a point at each side
    slope2 = c.edge.weight @ c.edge.slope ** 2                         # Rellich: integral of slope^2 is 2 kt^2 / radius
    assert np.max(np.abs(slope2 / (2 * c.kt ** 2 / 3) - 1)[:6]) < 1e-3


def test_shapes_know_their_size():
    assert ug.arch(8.6, 6.1, 1.8).area == pytest.approx(8.6 * 1.8 + math.pi * 4.3 ** 2 / 2, rel=1e-4)
    metro = ug.circle(6.2, floor=1.0)
    assert metro.height == pytest.approx(5.2) and metro.contains(0.0, 5.0) and not metro.contains(3.0, 0.1)
    busy = metro.with_boxes(ug.Box(0, 2.8, 3.6))
    assert busy.area == pytest.approx(metro.area - 2.8 * 3.6, rel=1e-3) and not busy.contains(0.0, 2.0)
    r = metro.equal_rectangle()
    assert r.area == pytest.approx(metro.area) and r.width / r.height == pytest.approx(metro.width / metro.height)
    with pytest.raises(ValueError):
        metro.with_boxes(ug.Box(0, 2.8, 9.0))
    with pytest.raises(ValueError):
        ug.arch(5, 3, 4)


# ---- straight tunnels --------------------------------------------------------------------
@pytest.mark.parametrize("shape", [ug.arch(8, 4), ug.arch(7, 4.6, 2), ug.circle(6, floor=3), ug.circle(6, floor=1)], ids=["half-round", "arch", "half-pipe", "metro"])
def test_slope_on_the_wall_whatever_the_corner(shape):
    """Rellich's rule for an origin above the floor sees every part of the wall, thus also the corners of a half-round tunnel."""
    m = shape.modes(60)
    e = m.edge
    lever = e.y * e.normal[:, 0] + (e.z - 1.0) * e.normal[:, 1]
    assert np.max(np.abs((e.weight * lever) @ e.slope ** 2 / (2 * m.kt ** 2) - 1)) < 5e-3
    assert np.max(e.slope ** 2 * e.weight[:, None]) < 30


def test_round_tunnel_loses_as_marcatili_and_schmeltzer_say():
    a, fc, eps = 2.5, 2.4e9, 5.0
    lam, n = C / fc, math.sqrt(eps)
    exact = [(u / (2 * math.pi)) ** 2 * lam ** 2 / a ** 3 * w * 8.685889638 for u, w in
             ((3.831705970207512, 1 / math.sqrt(n * n - 1)), (2.404825557695773, (n * n + 1) / 2 / math.sqrt(n * n - 1)))]     # TE01 and EH11
    assert np.allclose(ug.attenuation(ug.circle(2 * a), fc, eps, count=2), exact, rtol=0.01)


def test_rectangular_tunnel_agrees_with_the_ray_model():
    x = np.array([30.0, 100.0, 400.0])
    line = ug.Line([ug.rectangle(6, 4)], walls=EPS)
    rays = Tunnel(6, 4, walls=EPS)
    for pol in "vh":
        f = line.solve(2.4e9, tx=(1.0, 2.5), pol=pol)
        pts = np.c_[np.repeat(x, 9) + np.tile(np.linspace(-3, 3, 9), 3), np.full(27, -0.7), np.full(27, 1.5)]
        ours = np.abs(f.gain(pts[:, 0], pts[:, 1], pts[:, 2], pol)) ** 2
        ref = 10 ** (-rays.loss((0, 1.0, 2.5), pts, 2.4e9, pol) / 10)
        diff = 10 * np.log10(ours.reshape(3, 9).mean(1) / ref.reshape(3, 9).mean(1))
        assert np.max(np.abs(diff)) < 0.3


def test_images_near_the_antenna_join_the_modes():
    y = np.linspace(-1.8, 1.8, 7)
    for rough, limit in ((None, 0.04), (ug.Rough(0.2, 1.0, floor=0.03), 0.12)):
        f = ug.Line([ug.rectangle(5, 3.5)], walls=EPS, rough=rough).solve(2.4e9, tx=(0.7, 2.4))
        at = np.full(7, f._close)
        a, b = f._images(at, y, 0 * y + 1.5)[:, 1], f._read(f.parts[0], at, y, 0 * y + 1.5)[:, 1]
        assert np.linalg.norm(a - b) < limit * np.linalg.norm(b)


def test_rays_find_all_images_of_a_rectangle():
    # on a billiard table with four right angles the ways are those to the mirror images
    from propagon.underground.rays import Billiard
    w, h, (y0, z0) = 5.0, 3.5, (0.7, 2.4)
    for y, z in ((0.7, 2.4), (-1.1, 1.5)):                             # the first point is that of the antenna: ways into the corners and back
        ways = Billiard(ug.rectangle(w, h), y0, z0, bounces=6).ways(y, z)
        m = np.arange(-9, 10)
        across = [np.concatenate([2 * m * s + a - b, 2 * m * s - a - b]) for s, a, b in ((w, y0 + w / 2, y + w / 2), (h, z0, z))]
        count = np.r_[abs(2 * m), abs(2 * m - 1)]
        length, bounces = np.hypot(across[0][:, None], across[1]), count[:, None] + count
        assert np.allclose(np.sort(ways["length"]), np.sort(length[bounces <= 6]), atol=1e-6)
        assert np.allclose(ways["wide"], ways["length"], atol=1e-6)    # flat walls do not focus


def test_rays_focus_as_curved_walls_do():
    # Round pipe of radius 2 m, two points 0.5 m left and right of its middle: over either wall it is 1.5 + 2.5 m, and by the
    # equation of a mirror a bundle of rays has the width a + b - 2 a b / R there
    from propagon.underground.rays import Billiard
    ways = Billiard(ug.circle(4.0), 0.5, 2.0, bounces=1).ways(-0.5, 2.0)
    side = np.abs(ways["length"] - 4.0) < 1e-6
    assert side.sum() == 2 and np.allclose(ways["wide"][side], 4.0 - 2 * 1.5 * 2.5 / 2.0, atol=1e-6)
    top = np.abs(ways["length"] - 2 * math.hypot(0.5, 2.0)) < 1e-6      # and over the top and the bottom
    assert top.sum() == 2 and len(ways["leg"]) == 5


def test_close_to_the_antenna_in_any_shape():
    # beside the antenna steep waves count that no mode carries: against the images in a rectangle
    y, z = np.meshgrid(np.linspace(-2.7, 2.7, 8), np.linspace(0.3, 3.7, 6))
    for pol in "vh":
        a = ug.Line([ug.arch(6, 4.0, 3.9999)], walls=EPS, modes=120).solve(2.4e9, tx=(1, 2.5), pol=pol)
        b = ug.Line([ug.rectangle(6, 4)], walls=EPS).solve(2.4e9, tx=(1, 2.5), pol=pol)
        for x, limit in ((2.0, 0.03), (15.0, 0.03), (a._close + 5, 0.25), (a._close + 60, 0.25)):
            p, q = a.gain(x, y, z, pol), b.gain(x, y, z, pol)
            assert np.linalg.norm(p - q) < limit * np.linalg.norm(q)
        assert a.near == 0
    # in a round tunnel rays and modes are two separate calculations
    f = ug.Line([ug.circle(5.0, floor=0.8)], walls=EPS, modes=120).solve(900e6, tx=(1, 2.5))
    inside = f.line.pieces[0].section.contains(y, z)
    y, z, x = y[inside], z[inside], np.full(inside.sum(), 60.0)
    power = [10 * np.log10(np.mean(np.abs(e) ** 2, 0)) for e in (f._rays(x, y, z), f._read(f.parts[0], x, y, z))]
    assert abs(power[0][1] - power[1][1]) < 1.0 and abs(power[0][0] - power[1][0]) < 2.5     # upright, and turned by the walls


def test_floor_of_a_wide_cave_is_a_two_ray_path():
    """Far from walls and roof only the direct wave and the one over the floor count, also right in the middle."""
    f = ug.Line([ug.ellipse(200, 150, 30)], walls=7 - 0.1j, rough=ug.Rough(0.5, 5.0, 0.0)).solve(450e6, tx=(0.0, 2.0))
    x = np.array([60.0, 120.0, 200.0])
    r = np.hypot(x[:, None], [1.0, 3.0])
    sine = 3.0 / r[:, 1]
    n = np.sqrt(7 - 0.1j - 1 + sine ** 2) / (7 - 0.1j)
    two = np.abs(np.exp(-1j * f.k * r[:, 0]) / r[:, 0] + (sine - n) / (sine + n) * np.exp(-1j * f.k * r[:, 1]) / r[:, 1]) / (2 * f.k)
    for y in (0.0, 0.5, 4.0):
        assert np.max(np.abs(-f.loss(x, y, 1.0) - 20 * np.log10(two))) < 0.4


def test_shapes_solved_with_elements_agree_with_rectangles():
    # an arch with nearly full walls is a rectangle, solved in another way
    x, y = np.meshgrid(np.linspace(150, 170, 21), np.linspace(-2, 2, 5))
    a = ug.Line([ug.arch(6, 4.0, 3.999)], walls=EPS, modes=160).solve(900e6, tx=(1, 2.5)).gain(x, y, 1.5)
    b = ug.Line([ug.rectangle(6, 4)], walls=EPS).solve(900e6, tx=(1, 2.5)).gain(x, y, 1.5)
    assert abs(10 * np.log10(np.mean(abs(a) ** 2) / np.mean(abs(b) ** 2))) < 0.7


# ---- rough walls ----------------------------------------------------------------------------
def test_rough_factor_is_the_mean_over_all_scattered_directions():
    rng = np.random.default_rng(0)
    kl, s = 30.0, np.array([0.05, 0.2, 0.5])
    q, a = np.sqrt(1 / rng.random(400000) ** 2 - 1) / kl, 2 * np.pi * rng.random(400000)      # spectrum of an exponential correlation
    mc = [np.sqrt(np.maximum(1 - (math.sqrt(1 - v * v) + q * np.cos(a)) ** 2 - (q * np.sin(a)) ** 2, 0)).mean() for v in s]
    assert np.allclose(ul._mean_height(kl, s), mc, rtol=0.01)
    assert np.allclose(us._mean_up(np.full(3, 1 / kl), s), mc, rtol=0.01)
    long, short = ug.Rough(0.05), ug.Rough(0.05, 0.3)
    assert short.factor(50.0, 0.02) > 3 * long.factor(50.0, 0.02)      # short bumps hurt waves that graze the wall


def test_very_uneven_walls_leave_the_direct_wave():
    # bumps many wavelengths high must not reflect again: only the direct wave is left close to the antenna
    x = np.array([3.0, 8.0, 15.0])
    f = ug.Line([ug.rectangle(2.4, 2.4)], walls=EPS, rough=ug.Rough(0.24, 1.0)).solve(6.5e9, tx=(0, 1.4))
    free = 20 * np.log10(4 * np.pi * x * 6.5e9 / C)
    assert np.max(np.abs(f.loss(x, 0, 1.4) - free)) < 0.1
    even = ug.Line([ug.rectangle(2.4, 2.4)], walls=EPS, rough=ug.Rough(0.24, 1.0, floor=0.0)).solve(6.5e9, tx=(0, 1.4))
    assert np.max(np.abs(even.loss(x, 0, 1.4) - free)) > 1.0           # an even floor still reflects


# ---- scattered waves ------------------------------------------------------------------------
def _after_a_bump(kh, kl, sine, n=200000, flat=0.1, sides=(), normal=(0, 1, 0), along=(1, 0, 0)):
    """Where bumps send rays that come along x to a wall whose normal is y: directions (along the wall, up from it, beside),
    weights, and the share that is scattered. Also for other walls."""
    s, N, A = np.full(n, sine), *(np.tile(np.array(v, float)[:, None], n) for v in (normal, along))
    D, lost = math.sqrt(1 - sine ** 2) * A - sine * N, 4 * s * ug.Rough(kh, kl).factor(1.0, s)
    table = np.repeat(us._balance(kh, kl)[:, None], n, 1)
    r = us._Rays(None, D, None, np.ones(n), None, None, None, us._mixed(np.arange(n, dtype=np.uint64)))
    d, w = us._turned(r.lot, D, N, s, lost, np.full(n, kh), kl, table, np.full(n, flat), 0.03, sides, 0.03, np.full(n, 0.6 if sides else 0.0))
    return np.stack([(d * A).sum(0), (d * N).sum(0), (d * np.cross(N.T, A.T).T).sum(0)]), w, -math.expm1(-lost[0])


def test_directions_after_a_bump_are_drawn_without_bias():
    for kh, kl, s in ((0.1, 30.0, 0.2), (0.5, 3.0, 0.05), (5.0, 50.0, 0.2), (12.0, 100.0, 0.6)):
        means, x, y, z = [], (1, 0, 0), (0, 1, 0), (0, 0, 1)
        for flat, sides, normal, along in ((0.0, (), y, x), (0.3, (), y, x),      # some directions are drawn more often and weighed less
                                           (0.1, (1,), y, x), (0.1, (-1,), y, x), (0.0, (1, -1), z, x), (0.1, (1,), z, y), (0.1, (1, -1), x, z)):
            d, w, _ = _after_a_bump(kh, kl, s, flat=flat, sides=sides, normal=normal, along=along)
            assert np.allclose((d ** 2).sum(0), 1) and d[1].min() >= 0
            means.append([w.mean(), (w * d[0]).mean(), (w * d[1]).mean(), (w * (np.abs(d[1]) > 0.9)).mean(), (w * d[2] ** 2).mean()])
        assert np.allclose(means, means[0], atol=0.03)
        assert abs(means[0][0] - 1) < 0.02                             # all that is scattered goes somewhere


def test_bumps_scatter_the_same_there_and_back():
    for kh, kl in ((0.3, 3.0), (3.0, 20.0), (12.0, 100.0)):
        got = []
        for s, to in ((0.25, 0.7), (0.7, 0.25)):
            d, w, share = _after_a_bump(kh, kl, s)
            got.append(share * (w * (np.abs(d[1] - to) < 0.04)).mean() / to)      # power per area of wavenumbers along the wall
        assert got[0] == pytest.approx(got[1], rel=0.05)
    # many orders of scattering at once, from a table
    for g, x in ((1e-4, 0.5), (0.3, 2.0), (4.0, 1.0), (60.0, 200.0)):
        n = np.arange(1, 200)
        v = np.exp(n * math.log(g) - g - np.cumsum(np.log(n))) * n / (n * n + x * x) ** 1.5 / (2 * np.pi)
        assert np.allclose(us._spectrum(np.array([g]), np.array([x])), [[v[0]], [v[1:].sum()]], rtol=0.01)


def test_other_computers_get_the_same_scattered_waves():
    # the random numbers of a ray: first values of splitmix64.c for the seed 1234567
    r = us._Rays(None, None, None, np.ones(2), None, None, None, np.array([5, 1234567], np.uint64))
    first = np.array([r.lot(np.array([1]))[0] for _ in range(4)])
    want = [6457827717110365317, 3203168211198807973, 9817491932198370423, 4593380528125082431]
    assert np.array_equal(first, [(v >> 11) * 2.0 ** -53 for v in want]) and r.state[0] == 5
    # a last digit that is rounded in another way must not grow along the ways of the rays
    for shape in (ug.arch, ug.rectangle):
        a, b = (ug.Line([shape(w, 4.7)], rough=ug.Rough(0.1, 1.0), modes=80).solve(900e6, tx=(0.5, 1.5)).scatter.power.sum((1, 3))
                for w in (7.1, np.nextafter(7.1, 8)))
        off = np.abs(10 * np.log10(np.maximum(a, 1e-40) / np.maximum(b, 1e-40)))
        assert np.median(off) < 1e-8 and np.max(off) < 0.5


def test_rays_without_bumps_carry_the_level_of_the_guided_waves():
    r, c, even = ug.rectangle(5, 3), ug.circle(5.6, floor=0.9), ug.Rough(1e-4, 1.0)
    for line, tx, places in ((ug.Line([ug.Piece(200, r)], EPS, rough=even), (1.2, 0.8), (12, 60, 150)),
                             (ug.Line([ug.Piece(200, c)], EPS, rough=even), (1.0, 1.5), (12, 60, 150)),
                             (ug.Line([ug.Piece(40, r), ug.Piece(160, r, radius=200.0)], EPS, rough=even), (0, 1.5), (60, 100, 150))):
        f = line.solve(900e6, tx=tx)
        y, z = (v.ravel() for v in np.meshgrid(np.linspace(-2.6, 2.6, 14), np.linspace(0.1, 4.6, 12)))
        ok = line.pieces[0].section.contains(y, z)
        y, z = y[ok], z[ok]
        for x in places:
            at = x * np.linspace(0.96, 1.04, 7)[:, None]
            wave = (np.abs(f.at(at, y, z)) ** 2).sum(-1).mean()
            rays = sum(f.scatter.gain(at, y, z, p, which=0).mean() for p in ((0, 1, 0), (0, 0, 1)))
            assert abs(10 * np.log10(rays / wave)) < 2.0


def _coupled(W, H, k, h, length, tx):
    """Power that low bumps move between the waves of a rectangular tunnel, to first order: wavenumbers, matrix per metre, start."""
    m, n = (v.ravel() for v in np.meshgrid(np.arange(1, 40), np.arange(1, 40), indexing="ij"))
    ok = (m * np.pi / W) ** 2 + (n * np.pi / H) ** 2 < 0.98 * k * k
    m, n = m[ok], n[ok]
    ky, kz = m * np.pi / W, n * np.pi / H
    b = np.sqrt(k * k - ky ** 2 - kz ** 2)
    q = np.linspace(-1.6 * k, 1.6 * k, 801)

    def part(a, c, size):                                              # integral of sin(a pi z / size) sin(c pi z / size) exp(j q z)
        out = 0
        for sign, d in ((0.25, a - c), (0.25, c - a), (-0.25, a + c), (-0.25, -a - c)):
            p = d * np.pi / size + q
            p = np.where(np.abs(p) < 1e-9, 1e-9, p)
            out = out + sign * (np.exp(1j * p * size) - 1) / (1j * p)
        return np.abs(out) ** 2

    def walls(up, size, along, wide):                                  # two walls ``size`` apart; bumps with an exponential correlation
        out = np.zeros((len(m), len(m)))
        for a in range(1, along.max() + 1):
            for c in range(a, along.max() + 1):
                i, j = np.nonzero(((along[:, None] == a) & (along == c)) | ((along[:, None] == c) & (along == a)))
                S = 2 * np.pi * (h * length) ** 2 / (1 + length ** 2 * ((b[i] - b[j])[:, None] ** 2 + q ** 2)) ** 1.5
                out[i, j] = (S * part(a, c, wide)).sum(1) * (q[1] - q[0]) / (2 * np.pi)
        return out * 8 / (size * wide) ** 2 * np.outer(up ** 2 / b, up ** 2 / b)
    P = walls(ky, W, n, H) + walls(kz, H, m, W)
    start = (2 / math.sqrt(W * H) * np.sin(ky * (tx[0] + W / 2)) * np.sin(kz * tx[1])) ** 2 * np.pi / k / b
    return ky / k, kz / k, b / k, P, start


def test_scattered_waves_against_the_theory_of_coupled_waves():
    W, H, fc, tx, eps = 2.7, 2.0, 900e6, (0.4, 1.2), 5 - 0.3j
    k, rough = 2 * np.pi * fc / C, ug.Rough(0.02, 1.0)
    sy, sz, sx, P, start = _coupled(W, H, k, 0.02, 1.0, tx)
    # what bumps take from the lowest waves is what they give to all others; a few percent go backwards
    low = np.argsort(sy ** 2 + sz ** 2)[:10]
    taken = sum(4 * s * rough.factor(k, s) * s / size for s, size in ((sy, W), (sz, H))) / sx
    assert np.all(np.abs(P.sum(0)[low] / taken[low] - 0.965) < 0.03)
    wall = sum(-2 * np.log(np.abs((1 - w) / (1 + w))) * s / size for s, size, w in (
        (sy, W, sy / np.sqrt(eps - 1 + sy ** 2)), (sz, H, eps * sz / np.sqrt(eps - 1 + sz ** 2)))) / sx
    lam, V = np.linalg.eig(P - np.diag(P.sum(0) + wall))
    first = np.linalg.solve(V, start)
    f = ug.Line([ug.Piece(400, ug.rectangle(W, H))], walls=eps, rough=rough).solve(fc, tx=tx)
    s = f.scatter
    for x in (12.0, 50.0, 100.0):
        i = np.searchsorted(s.edges, x) - 1
        x = (s.edges[i] + s.edges[i + 1]) / 2
        all_ = (V @ (np.exp(lam * x) * first)).real
        theory = ((all_ - np.exp(-(P.sum(0) + wall) * x) * start) / sx).sum() * np.pi / k ** 2 / (W * H)
        assert abs(10 * np.log10(s.power[1, :, i].sum() / theory)) < 1.5


def test_uneven_walls_light_up_side_streets_and_send_late_echoes():
    mine, rough = ug.rectangle(5.75, 2.8), ug.Rough(0.1, 1.0)
    pieces = [ug.Piece(60, mine), ug.Crossing(5.25), ug.Piece(60, mine)]
    f = ug.Line(pieces, walls=10 - 0.5j, rough=rough).solve(2.45e9, tx=(0, 1.2))
    side = f.branch(0, "left")
    assert side.mean_loss(8.0, 0, 1.2, scatter=False) - side.mean_loss(8.0, 0, 1.2) > 10
    assert side.scattered(8.0, 0, 1.2) > 3 * side.scattered(30.0, 0, 1.2) > 0
    assert 0 < side.reach(125.0, 0, 1.2) < side.reach(135.0, 0, 1.2)
    wide = dict(bandwidth=500e6, longest=3e-7)
    assert f.delay_spread(20.0, 0, 1.2, **wide) > 1.5 * f.delay_spread(20.0, 0, 1.2, scatter=False, **wide)
    late = f.delays(20.0, 0, 1.2, **wide)[1].sum() - f.delays(20.0, 0, 1.2, scatter=False, **wide)[1].sum()
    assert late == pytest.approx(0.375 * f.scattered(20.0, 0, 1.2), rel=0.25)      # the same power, sorted by delay
    even = ug.Line(pieces, walls=10 - 0.5j, rough=ug.Rough(0.1)).solve(2.45e9, tx=(0, 1.2))
    assert even.scattered([5.0, 20.0]).tolist() == [0.0, 0.0]          # nothing is known about the length of the bumps


def test_scouts_look_for_side_tunnels_and_change_nothing_else(monkeypatch):
    room, rough, found = ug.rectangle(4, 3), ug.Rough(0.05, 0.5), []
    line = ug.Line([ug.Piece(30, room), ug.Crossing(3.0), ug.Piece(30, room)], walls=EPS, rough=rough)
    for n in (3, 12):
        monkeypatch.setattr(us, "_SCOUTS", n)
        f = line.solve(2e9, tx=(0, 1.5))
        found.append((f.scatter.power, f.scatter.leaving[0, "left"]))
    (a, few), (b, many) = found
    assert np.allclose(a, b, rtol=1e-9, atol=0)                        # the main tunnel does not notice them
    assert len(many) > 3 * len(few) and abs(10 * np.log10(many.w.sum() / few.w.sum())) < 1
    # a side tunnel that has a crossing of its own right behind the opening
    small = ug.rectangle(3, 3)
    side = f.branch(0, "left", ug.Line([ug.Piece(1.0, small), ug.Crossing(3.0), ug.Piece(20, small)], EPS, rough=rough))
    assert side.branch(0, "right").scattered(5.0, 0, 1.5) > 0


def test_no_ray_gets_stuck_at_the_wall_of_a_curve(monkeypatch):
    # close to the wall high up on the outer side: a ray that creeps along must reach the end, with steps that stay long
    p, d = np.array([[18.267627944], [-0.698213965], [3.688924323]]), np.array([[0.999036949681], [-0.041563396521], [-0.014059600901]])
    ray = us._Rays(p, d, np.array([[0.0], [1.0], [0.0]], complex), np.ones(1), np.zeros(1), *np.zeros((2, 1), bool), np.ones(1, np.uint64))
    monkeypatch.setattr(us.Scatter, "_launch", lambda self, n: {0: ray})
    f = ug.Line([ug.Piece(150, ug.ellipse(4.5, 3.8), radius=200.0)], walls=EPS, modes=80).solve(2.4e9, tx=(0, 2.0))
    s = us.Scatter(f)
    assert s.events < 100 and s.lost == 0 and s.power[0, :, -1].sum() > 0


def test_scattered_waves_pass_trains_curves_and_ends():
    s = ug.circle(5.6, floor=0.9)
    line = ug.Line([ug.Piece(40, s), ug.Piece(60, s, boxes=[ug.Box(0, 2.8, 3.6)]), ug.Piece(100, s, radius=250.0)], walls=EPS, rough=ug.Rough(0.05, 1.0), modes=80)
    f = line.solve(450e6, tx=(1.5, 3.8))
    p = f.scattered(np.array([5.0, 30.0, 60.0, 95.0, 150.0, 199.0]), 1.8, 2.0)
    assert np.all(p > 0) and p[0] > p[2] > p[4]
    assert f.scattered(60.0, 0.0, 1.0) == 0.0                          # inside the train
    again = line.solve(450e6, tx=(1.5, 3.8)).scattered(60.0, 1.8, 2.0)
    assert again == p[2]                                               # always the same lots
    assert f.scatter.lost < 1e-3 * f.scatter.rays                      # hardly any ray slips through a wall
    room = ug.rectangle(4, 3)
    end = ug.Line([ug.Piece(30, room), ug.Crossing(3.0, True, True, ahead=False)], walls=EPS, rough=ug.Rough(0.05, 0.5), rays=96000)
    end = end.solve(2e9, tx=(0, 1.5))
    a, b = (end.branch(0, side).scattered(np.arange(2.0, 9.0), 0.3, 1.4).mean() for side in ("left", "right"))
    assert a > 0 and abs(10 * np.log10(a / b)) < 1.5                   # both sides are alike


# ---- curves, trains, junctions ------------------------------------------------------------------
def test_loss_in_a_curve_against_finite_differences():
    d, fc, R, n = 6.0, 900e6, 300.0, 900
    k, h = 2 * np.pi * fc / C, d / n
    t = np.linspace(0, d, n + 1)
    g = (t - d / 2) / R
    for across, straight in ((False, 1.1), (True, 5.6)):
        W = (EPS if across else 1) / np.sqrt(EPS - 1)
        A = np.diag(2 / h ** 2 + k * k * (2 * g - g * g) + 0j) - np.diag(np.ones(n), 1) / h ** 2 - np.diag(np.ones(n), -1) / h ** 2
        A[0, 1] = A[-1, -2] = -2 / h ** 2
        A[0, 0] += 2j * k / W / h
        A[-1, -1] += 2j * k / W / h
        loss = lambda lam: -8.685889638 * 1000 * np.sqrt(k * k - lam + 0j).imag  # noqa: E731
        rail = ul._Rail(k, d, ((EPS, across, False),) * 2, 50, None, R)
        ref = np.linalg.eigvals(A)
        assert loss(rail.lam[0]) == pytest.approx(loss(ref[np.argmin(np.abs(ref - rail.lam[0]))]), rel=0.02)
        assert loss(rail.lam[0]) > 8 * straight
        assert loss(ul._Rail(k, d, ((EPS, across, False),) * 2, 50).lam[0]) == pytest.approx(straight, rel=0.05)


def test_reach_ends_where_the_loss_grows_too_large():
    r = ug.rectangle(5, 4)
    f = ug.Line([ug.Piece(400, r), ug.Piece(200, r, radius=100.0)], walls=EPS).solve(900e6, tx=(0, 2.5))
    far = f.reach(80.0)
    x = np.arange(1.0, far, 0.25)
    assert np.mean(f.loss(x) <= 80) > 0.95 and np.mean(f.loss(np.linspace(far, far + 20, 81)[1:]) <= 80) < 0.95
    assert far < f.reach(90.0) and f.reach(300.0) == 600.0


def test_a_bend_costs_power_and_bends_both_ways_cost_the_same():
    r = ug.rectangle(5, 4)
    loss = {}
    for R in (math.inf, 150.0, -150.0):
        f = ug.Line([ug.Piece(80, r), ug.Piece(100, r, radius=R), ug.Piece(100, r)], walls=EPS).solve(900e6, tx=(0, 2.5))
        loss[R] = float(f.mean_loss(230.0, 0.0, 1.5))
    assert loss[150.0] == pytest.approx(loss[-150.0], abs=1e-6)
    assert loss[150.0] > loss[math.inf] + 5


def _no_losses(monkeypatch):
    monkeypatch.setattr(ul, "_factors", lambda m, fc: (1e-9 + 0j, 1e-9 + 0j))
    monkeypatch.setattr(ul._Wide, "operator", lambda self, k, piece, line, fc, pol: (ul._Rail(k, self.a, None, self.size[0]), ul._Rail(k, self.b, None, self.size[1])))


def test_a_train_lets_the_power_beside_it_pass(monkeypatch):
    # without losses, what enters beside the train must be the power over the open part, and all of it must come out again
    _no_losses(monkeypatch)
    r, box = ug.rectangle(5.6, 4.6), ug.Box(0, 2.8, 3.6)
    line = ug.Line([ug.Piece(60, r), ug.Piece(20, r, boxes=[box]), ug.Piece(60, r)], walls=5.0)
    y, z = np.meshgrid(np.linspace(-2.8, 2.8, 57)[1:-1], np.linspace(0, 4.6, 47)[1:-1], indexing="ij")
    open_ = r.with_boxes(box).contains(y, z)
    for pol, col in (("v", 1), ("h", 0)):
        f = line.solve(450e6, tx=(1.5, 2.0), pol=pol)
        for p in f.parts:                                              # keep waves far from their cut-off, which carry power as they fill space
            if isinstance(p.state, dict):
                p.state[pol] = np.where(ul._beta(f.k, *p.ops[pol]).real > 0.9 * f.k, p.state[pol], 0)
        first = f.parts[0]
        g = ul.Field(line, f.fc, 0.0, f.k)
        g._run(0, 0.0, {pol: first.state[pol]}, 0.01)
        power = [np.mean(np.abs(g.at(np.full(y.shape, x), y, z)[..., col]) ** 2 * (open_ if x > 59.995 else 1)) for x in (59.99, 60.01, 79.99, 100.0)]
        front = np.mean(np.abs(g.at(np.full(y.shape, 59.99), y, z)[..., col]) ** 2 * open_)
        assert power[1] == pytest.approx(front, rel=0.05)
        assert power[1] < 0.95 * power[0]
        assert power[2] == pytest.approx(power[1], rel=0.15)


def test_train_against_finite_differences():
    # modes beside a train of metal, from a separate calculation with finite differences (grid 2.5 cm), kt in rad/m
    s = ug.rectangle(5.6, 4.6).with_boxes(ug.Box(0, 2.8, 3.6))
    y = z = 0.1
    ny, nz = 55, 45
    yy, zz = np.meshgrid(-2.8 + y * np.arange(1, ny + 1), z * np.arange(1, nz + 1), indexing="ij")
    inside = (np.abs(yy) < 1.4 + 1e-9) & (zz < 3.6 + 1e-9)
    act = ~inside
    number = np.full(yy.shape, -1)
    number[act] = np.arange(act.sum())
    A = np.zeros((act.sum(),) * 2)                                     # both fields zero on the box: walls of rock
    A[np.arange(len(A)), np.arange(len(A))] = 4 / y ** 2
    for a, b in ((number[1:], number[:-1]), (number[:, 1:], number[:, :-1])):
        ok = (a >= 0) & (b >= 0)
        A[a[ok], b[ok]] = A[b[ok], a[ok]] = -1 / y ** 2
    ref = np.sqrt(np.linalg.eigvalsh(A)[:6])
    dull = ug.rectangle(5.6, 4.6).with_boxes(ug.Box(0, 2.8, 3.6, material=6.0))
    assert np.allclose(dull.modes(40).kt[:6], ref, rtol=0.03)
    assert s.modes(40, "v").kt[0] < dull.modes(40).kt[0]               # an upright field may end on metal: more room


def test_junction_keeps_all_power_and_treats_both_sides_alike():
    a = c = 5.0
    k = 2 * np.pi * 900e6 / C * (1 - 1e-7j)
    n = int(k.real * a / np.pi) + 8
    X = ug.crossing_matrices(k, a, c, n, n)
    kz = np.sqrt(k ** 2 - (np.pi * np.arange(1, n + 1) / a) ** 2 + 0j).real
    out = sum((np.abs(X[p]) ** 2 * kz[:, None]).sum(0) for p in ("ahead", "back", "left", "right"))
    assert np.allclose((out / np.maximum(kz, 1e-9))[:n // 2], 1, atol=1e-3)
    assert np.allclose(np.abs(X["left"]), np.abs(X["right"]))
    into = 10 * np.log10((np.abs(X["left"][:, 0]) ** 2 * kz).sum() / kz[0])
    assert into == pytest.approx(-27, abs=1.5)                         # the lowest wave hardly turns the corner


def test_field_in_a_side_tunnel():
    r = ug.rectangle(5, 3)
    f = ug.Line([ug.Piece(50, r), ug.Crossing(4.0), ug.Piece(100, r)], walls=EPS).solve(900e6, tx=(0, 1.5))
    left, right = f.branch(0, "left"), f.branch(0, "right")
    x = np.linspace(20, 30, 41)
    assert np.allclose(left.loss(x, 0.3, 1.5), right.loss(x, -0.3, 1.5), atol=1e-6)
    side, ahead = 10 * np.log10(np.mean(np.abs(left.gain(x, 0, 1.5)) ** 2)), 10 * np.log10(np.mean(np.abs(f.gain(54 + x, 0, 1.5)) ** 2))
    assert ahead - side > 10
    with pytest.raises(ValueError):
        ug.Line([ug.Piece(50, ug.circle(5)), ug.Crossing(3.0)])


# ---- wideband --------------------------------------------------------------------------------
def test_response_over_a_band_against_separate_solutions():
    line = ug.Line([ug.Piece(80, ug.rectangle(6, 4)), ug.Piece(80, ug.rectangle(6, 4), radius=300)], walls=EPS)
    f = line.solve(900e6, tx=(1, 2.0))
    off, y = np.array([-10e6, 10e6]), np.linspace(-2, 2, 9)
    for x, limit in ((50.0, 0.003), (150.0, 0.08)):                    # in a curve the waves also change their shape a little
        H = f.response(off, x, y, 1.5)
        ref = np.stack([line.solve(900e6 + d, tx=(1, 2.0)).gain(x, y, 1.5) for d in off], -1)
        assert np.linalg.norm(H - ref) < limit * np.linalg.norm(ref)


def test_echoes_grow_shorter_along_the_tunnel():
    f = ug.Line([ug.rectangle(6, 4)], walls=EPS).solve(2.4e9, tx=(1, 2.0))
    t, p = f.delays(50.0, 0.0, 1.5, bandwidth=500e6, longest=100e-9)
    assert abs(t[np.argmax(p)]) < 4e-9
    s = [float(np.mean(f.delay_spread(np.linspace(x, x + 5, 6), 0.0, 1.5, bandwidth=500e6, longest=100e-9))) for x in (10.0, 150.0)]
    assert s[1] < s[0] < 30e-9


# ---- soil and rock ------------------------------------------------------------------------------
def test_uniform_ground_is_free_space_of_another_material():
    eps = 6 - 1.5j
    g = ug.Earth([(eps, 0.7), (eps, None)], air=eps)
    src, pts = np.array([0, 0, -1.0]), np.array([[3, 1, 0.5], [10, -4, -0.3], [0.0, 0, 2]])
    p = np.array([1, 0.5, -0.7])
    for fc in (1e6, 433e6):
        E, H = g.field(fc, src, pts, electric=p)
        k = 2 * np.pi * fc / C * np.sqrt(eps)
        e, h = ue._free(complex(k), eps, 2 * np.pi * fc, pts - src, p + 0j, False)
        assert np.allclose(E, e, rtol=1e-6) and np.allclose(H, h, rtol=1e-6)


def test_layers_agree_with_the_planet_solver_and_are_reciprocal():
    layers = [(4 - 0.2j, 0.5), (12 - 3j, None)]
    ours, ref = ug.Earth(layers), pg.fullwave.LayeredGround(layers)
    pts = np.array([[3, 1, 0.5], [10, -4, 1.3]])
    E, _ = ours.field(433e6, (0, 0, 0.4), pts, electric=(1, 0.5, -0.7))
    e, _ = ref.field(433e6, (0, 0, 0.4), (1, 0.5, -0.7), pts)
    assert np.linalg.norm(E - e) < 1e-4 * np.linalg.norm(e)
    a, b, u, v = np.array([0, 0, -0.9]), np.array([4, 2, 1.7]), np.array([1, 2, -0.5]), np.array([-0.3, 1, 0.8])
    there, _ = ours.field(868e6, a, [b], electric=u)
    back, _ = ours.field(868e6, b, [a], electric=v)
    assert there[0] @ v == pytest.approx(back[0] @ u, rel=1e-6)


def test_loop_under_ground_as_wait_wrote_it():
    # upright magnetic field over a small loop 200 m deep in 0.01 S/m at 1 kHz: his integral, solved here on its own
    g = ug.Earth([(ug.ohmic(6.0, 0.01), None)])
    _, H = g.field(1e3, (0, 0, -200), [[0, 0, 0]], magnetic=(0, 0, 1))
    k2 = (2 * np.pi * 1e3 / C) ** 2 * ug.ohmic(6.0, 0.01)(1e3)
    x = np.linspace(0, 0.3, 60001)
    u = np.sqrt(x * x - k2 + 0j)
    f = x ** 3 / (x + u) * np.exp(-u * 200) / (2 * np.pi)
    ref = np.sum((f[1:] + f[:-1]) / 2) * (x[1] - x[0])
    assert abs(H[0, 2]) == pytest.approx(abs(2 * ref), rel=1e-3) or abs(H[0, 2]) == pytest.approx(abs(ref), rel=1e-3)


def test_soil_follows_measurements():
    fc = np.array([1e8, 433e6, 868e6, 2.4e9])
    for kind in [*ug.SOILS, (98, 2)]:
        for v in (0.05, 0.1, 0.2, 0.35):
            e = ug.soil(v, kind)(fc)
            assert np.all(e.imag < 0)
            if kind != "silty clay":                                   # Topp, Davis and Annan (1980), fitted to measured soils
                assert e[2].real == pytest.approx(3.03 + 9.3 * v + 146 * v ** 2 - 76.7 * v ** 3, rel=0.16)
    # the equations of CMEM 5.1 (ECMWF) worked out one by one in real numbers
    for clay, v, f, e in ((13.42, 0.2, 1.4e9, 10.5147 - 1.1065j), (47.38, 0.05, 433e6, 3.0231 - 0.3621j), (47.38, 0.35, 433e6, 16.4379 - 5.4788j), (2.0, 0.1, 868e6, 6.1590 - 0.4997j)):
        assert ug.soil(v, (50, clay))(f) == pytest.approx(e, rel=2e-4)
    dry, wet = ug.soil(0.07), ug.soil(0.35)
    assert ug.loss_per_metre(wet, 868e6) > 2 * ug.loss_per_metre(dry, 868e6) and wet(20e9).real < wet(1e9).real
    assert ug.loss_per_metre(ug.soil(0.3, "silty clay"), 433e6) > 1.4 * ug.loss_per_metre(ug.soil(0.3, "loam"), 433e6)
    salt = ug.soil(0.2, (98, 2), conductivity=0.1)
    assert -salt(1e6).imag == pytest.approx(0.1 / (2 * np.pi * 1e6 * ug.EPS0), rel=0.05)
    assert ug.loss_per_metre(salt, 433e6) > 2 * ug.loss_per_metre(ug.soil(0.2, (98, 2)), 433e6)
    for wrong, text in ((dict(moisture=0.9), "room"), (dict(moisture=0.0), "more than 0"), (dict(kind="chalk"), "chalk"), (dict(kind=(80, 30)), "percent"),
                        (dict(temperature=5.0), "20 to 22"), (dict(temperature=-5.0, model="itu"), "thawed"), (dict(model="p527"), "model is")):
        with pytest.raises(ValueError, match=text):
            ug.soil(**wrong)


def test_soil_after_the_recommendation():
    # ITU-R P.527-6 at 28 GHz, 23 Celsius, half water: the example of MathWorks' earthSurfacePermittivity
    for kind, e, s in (("sandy loam", 15.281, 18.2), ("loam", 14.563, 16.998), ("silty loam", 13.965, 16.011), ("silty clay", 12.861, 14.647)):
        got = ug.soil(0.5, kind, 23.0, model="itu")(28e9)
        assert got.real == pytest.approx(e, abs=6e-4) and -got.imag * 2 * np.pi * 28e9 * ug.EPS0 == pytest.approx(s, abs=6e-4)
    # figures 14 and 15 at 100 MHz
    assert ug.soil(0.5, "silty loam", 23.0, model="itu")(1e8) == pytest.approx(29.4 - 7.8j, rel=0.01)
    assert ug.soil(0.5, "silty clay", 23.0, model="itu")(1e8) == pytest.approx(23.1 - 2.1j, rel=0.01)
    for kind in ug.SOILS:                                              # both rest on measurements around 5 GHz
        a, b = (ug.loss_per_metre(ug.soil(0.25, kind, model=m), 5e9) for m in ("mironov", "itu"))
        assert a == pytest.approx(b, rel=0.25)
    for soil in (dict(moisture=0.05, kind="silty clay"), dict(kind=(98, 2)), dict(density=0.9)):
        with pytest.raises(ValueError, match="impossible"):            # water that amplifies, or with a negative permittivity
            ug.soil(**soil, model="itu")(433e6)
    a, b = (ug.soil(0.2, (98, 2), conductivity=s, model="itu")(433e6) for s in (0.05, 0.0))
    assert a - b == pytest.approx(-0.05j / (2 * np.pi * 433e6 * ug.EPS0)) and b.imag < 0


def test_skin_depth_and_noise_under_ground():
    m, fc = ug.ohmic(7, 0.01), 1e3
    depth = math.sqrt(2 / (2 * np.pi * fc * 4e-7 * np.pi * 0.01))
    assert ug.loss_per_metre(m, fc) == pytest.approx(8.685889638 / depth, rel=0.001)
    assert ug.noise_below(ug.Earth([(m, None)]), fc, -200) == pytest.approx(math.exp(-200 / depth), rel=0.001)
    assert ug.noise_below(ug.Earth([(m, 50.0), (m, None)]), fc, -200) == pytest.approx(math.exp(-200 / depth), rel=0.001)


def test_natural_noise():
    # P.372: storms at 1 kHz reach many times the calmest hour; machines count above 25 kHz
    calm, storm = ug.magnetic_noise(1e3, 0.0), ug.magnetic_noise(1e3, 1.0)
    assert 1e-15 < calm * 4e-7 * np.pi < 5e-15 and 30 < storm / calm < 60
    assert ug.noise_figure(1e6, 0.0, "city") > ug.noise_figure(1e6, 0.0, "quiet") + 15
    assert ug.noise_figure(5e3, 0.5, "city") == ug.noise_figure(5e3, 0.5, None)
    with pytest.raises(ValueError):
        ug.noise_figure(1e9)


def test_buried_radio_loses_twelve_db_when_the_distance_doubles():
    g = ug.Earth([(ug.soil(0.15), None)])
    loss = g.loss(868e6, (0, 0, -0.4), [[d, 0, 2.0] for d in (200.0, 400.0)])
    assert loss[1] - loss[0] == pytest.approx(12, abs=0.7)
    near, far = (ug.reach(g, 868e6, 0.4, a) for a in (130.0, 142.0))
    assert far / near == pytest.approx(2, rel=0.07)
    assert ug.reach(g, 868e6, 0.4, 130.0, height=5.0) > near > ug.reach(g, 868e6, 0.8, 130.0)
    assert ug.reach(g, 868e6, 0.4, 20.0) == 0.0


def test_call_through_the_rock():
    rock = ug.Earth([(ug.ohmic(7, 1e-3), None)])
    coil = ug.Loop((0, 0, 0.5), 20.0, 4, wire=4e-3)
    deep = [ug.call(rock, coil, (0, 0, -z), power=100) for z in (300.0, 700.0)]
    assert deep[0].quality.max() > deep[1].quality.max() + 10
    assert deep[1].best < deep[0].best * 1.01                          # deeper means lower frequencies
    assert deep[1].rate() < deep[1].rate(tuned=False)
    assert ug.call(rock, coil, (0, 0, -300.0), power=1000).rate() > deep[0].rate()
    q = ug.call(rock, coil, (0, 0, -300.0), power=1000).quality - deep[0].quality
    assert np.allclose(q, 10)


def test_coils_in_a_row():
    air = ug.Earth([(1.0, None)])
    c = [ug.Loop((x, 0, -5.0), 0.1, 10, axis=(1, 0, 0)) for x in (0, 1.0, 2.0, 3.0)]
    direct, relayed = ug.chain_loss(air, 10e6, [c[0], c[3]]), ug.chain_loss(air, 10e6, c)
    assert air.coil_loss(10e6, c[0], c[3]) == pytest.approx(direct)
    assert relayed < direct - 5                                        # coils left alone in between carry the wave on
    wet = ug.Earth([(ug.soil(0.2), None)])
    assert ug.chain_loss(wet, 10e6, [c[0], c[1]]) > ug.chain_loss(air, 10e6, [c[0], c[1]])
    assert wet.ohms(10e6, c[0]) > c[0].ohms(10e6)


def test_radiating_cable():
    c = ug.Cable(attenuation=4.0, coupling=70.0)
    assert c.loss(500) == pytest.approx(90) and c.loss(500, away=4.0) == pytest.approx(93.01, abs=0.01)
    r = c.reach(120.0)
    fade = 10 * math.log10(math.log(2) / -math.log(0.95))
    assert c.loss(r) + fade == pytest.approx(120)
    assert ug.Cable(4.0, 70.0, radiating=False).loss(500, away=4.0) == pytest.approx(90)


# ---- the Moon, Mars and other places ------------------------------------------------------------------
def test_rock_of_the_moon_and_mars_is_that_of_the_planets():
    from propagon import planets
    for world in ("moon", "mars"):
        rock = ug.place(f"{world}-lava-tube").rock
        for fc in (1e8, 4.5e8, 2.4e9, 5.9e9, 2.6e10):
            assert np.allclose(rock(fc) if callable(rock) else rock, planets.rock(world).permittivity(fc), rtol=1e-3)


def test_roof_of_a_lava_tube():
    moon, mars = ug.place("moon-lava-tube"), ug.place("mars-lava-tube")
    # ITU-R P.2170 gives a loss tangent of 0.0052 at 450 MHz for rock of 3 g/cm3; radar at Jezero 2.6 dB/m at 675 MHz
    assert ug.loss_per_metre(moon.rock, 450e6) == pytest.approx(0.57, abs=0.01)
    assert ug.loss_per_metre(moon.rock, 2.4e9) == pytest.approx(3.4, abs=0.1)
    assert ug.loss_per_metre(mars.rock, 675e6) == pytest.approx(2.3, abs=0.4)
    assert ug.roof_loss(450e6, moon.rock, 40) == pytest.approx(24.7, abs=0.3)
    assert ug.roof_loss(450e6, moon.rock, 80) - ug.roof_loss(450e6, moon.rock, 40) == pytest.approx(40 * ug.loss_per_metre(moon.rock, 450e6), abs=0.1)


def test_all_places_can_be_solved():
    rows = json.loads((Path(pg.__file__).parent / "data" / "underground_places.json").read_text(encoding="utf-8"))["places"]
    assert set(ug.places()) == {r["id"] for r in rows} and len(rows) == len(ug.places())
    assert set(ug.places("moon")) == {"moon-lava-tube", "moon-settlement"}
    assert len(ug.places(group="trains")) >= 2
    for name, p in ug.places().items():
        assert p.what and p.sizes and (p.source or "our own" in p.sizes.lower())
        if p.tunnel:
            assert p.shape.contains(*p.tx) and p.shape.contains(*p.rx), name
            assert p.line().length > 0
        else:
            a, b = list(p.points.values())
            assert np.isfinite(p.earth().loss(p.fc, a, [b])[0]), name
    with pytest.raises(ValueError):
        ug.place("atlantis")
    with pytest.raises(ValueError):
        ug.place("farm-field").line()


@pytest.mark.parametrize("name", ["moon-settlement", "mars-settlement", "moon-lava-tube", "mars-lava-tube", "coal-mine", "lhc"])
def test_places_give_sound_losses(name):
    p = ug.place(name)
    f = p.line().solve(p.fc, tx=p.tx)
    free = 20 * math.log10(4 * math.pi * 30 * p.fc / C)
    assert free - 12 < f.mean_loss(30.0, *p.rx) < free + 8


def test_train_of_a_place():
    p = ug.place("elizabeth-line")
    line = p.line(train=(200, 0.0))
    assert [bool(q.boxes) for q in line.pieces] == [False, True, False]
    assert line.length == pytest.approx(p.line().length) and line.pieces[1].length == pytest.approx(204.73)
    with pytest.raises(ValueError):
        ug.place("lhc").line(train=(10, 0.0))


def test_a_sharp_curve_asks_for_more_modes():
    line = ug.Line([ug.Piece(100, ug.arch(7, 5), radius=-80.0)], walls=EPS, modes=60)
    with pytest.warns(UserWarning, match="needs about 80 modes at 0.9 GHz"):
        line.solve(9e8, tx=(0, 1.5))


def test_mistakes_are_told():
    with pytest.raises(ValueError):
        ug.Line([ug.Piece(10, ug.rectangle(5, 3))], walls="metal").solve(900e6)
    with pytest.raises(ValueError):
        ug.Line([ug.Piece(10, ug.rectangle(5, 3))]).solve(900e6, tx=(9, 1))
    with pytest.raises(ValueError):
        ug.Piece(10, ug.rectangle(5, 3), radius=4)
    with pytest.raises(ValueError):
        ug.Line([ug.Crossing(3.0)])
    f = ug.Line([ug.Piece(10, ug.rectangle(5, 3))]).solve(900e6)
    with pytest.raises(ValueError):
        f.loss(20.0)
