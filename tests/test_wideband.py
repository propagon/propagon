"""Ray tracing over a whole band (7.6)."""
import numpy as np
import pytest

import propagon as pg
from propagon import wideband as wb
from propagon import volumes as V

C = pg.SPEED_OF_LIGHT


def _city(materials=("concrete", "brick", "itu-glass", "concrete")):
    sc = pg.Scene()
    for (x, y), m in zip(((-30, 0), (30, 0), (0, 40), (0, -40)), materials):
        sc.add_building([(x - 12, y - 11), (x + 12, y - 11), (x + 12, y + 11), (x - 12, y + 11)], 15 + 0.1 * x, material=m)
    return sc


def _fields(p, f):
    """Field at every receiver between vertically polarized isotropic antennas, and the size of its paths."""
    h = p.a[..., 0, 0] * p.valid * np.exp(-2j * np.pi * np.mod(f * p.delay, 1.0))
    return h.sum(1), np.sqrt((np.abs(h) ** 2).sum(1))


@pytest.mark.parametrize("options, tol", [
    (dict(), 1e-4), (dict(roughness=2e-3, max_depth=3), 1e-4), (dict(scattering=True, mixed=True, max_tiles=60), 1e-4),
    (dict(wall_model="slab", refraction=True), 0.01)])
def test_a_band_gives_what_single_frequencies_give(options, tol):
    rt = pg.RayTracer(_city(), n_rays=3000, **options)
    tx, rx = [0.0, 5.0, 8.0], np.array([[5.0, -14.0, 1.5], [-3.0, 17.0, 1.5], [47.0, 3.0, 1.5]])
    band = (6e9, 9e9)
    p = rt.trace_band(tx, rx, band)
    assert isinstance(p, pg.raytrace.Paths) and p.fc == 7.5e9 and p.band == band and p.error < 0.01
    f = np.array([6e9, 6.31e9, 7.5e9, 8.87e9])
    H = p.response(f)[..., 0, 0]
    for i, x in enumerate(f):
        q = rt.trace(tx, rx, x)
        h, size = _fields(q, x)
        assert np.all(np.abs(H[:, i] - h) <= tol * size + 1e-12)
        assert np.allclose(p.at(x).a[p.valid], q.a[q.valid], atol=tol * size.max())
    assert np.allclose(p.gain_db(), rt.trace(tx, rx, p.fc).gain_db(), atol=0.1)
    assert np.allclose(p.power([p.fc])[:, 0], p.path_gain().sum(1), atol=0)


def test_the_search_for_paths_runs_once(monkeypatch):
    rt = pg.RayTracer(_city(), n_rays=2000, mixed=True)
    asked = dict(blocked=0, cast=0)
    for name in asked:
        old = getattr(rt, "_ask_" + name)
        monkeypatch.setattr(rt, "_ask_" + name, lambda *a, old=old, name=name: (asked.__setitem__(name, asked[name] + 1), old(*a))[1])
    rt.trace([0, 5, 8.0], [[5.0, -14.0, 1.5]], 7e9)
    once = dict(asked)
    rt.trace_band([0, 5, 8.0], [[5.0, -14.0, 1.5]], (6e9, 9e9), nodes=9)
    assert asked["cast"] <= 2 * once["cast"] and asked["blocked"] <= 2 * once["blocked"]
    assert rt._memo is None and rt._band is None


def _sheet(material, wide=30.0):
    s = pg.Scene()
    s.ground_plane = False
    s.add_mesh(np.array([[-wide, 5, -wide], [wide, 5, -wide], [wide, 5, wide], [-wide, 5, wide]]), np.array([[0, 1, 2], [0, 2, 3]]), material=material)
    return s


def test_echoes_inside_a_wall():
    # a wall without loss: the front, then echoes from the back, in closed form
    n2, t = 4.0, 0.15
    s = _sheet(pg.Material("lossless", n2, 0.0, 0.0, 0.0, (0.1, 1000.0), thickness=t))
    rt = pg.RayTracer(s, wall_model="slab", refraction=True, max_transmissions=1, max_depth=1, diffraction=False)
    tx, rx = [0.0, 0.0, 0.0], [[3.0, 0.0, 0.0], [1.0, 9.0, 0.0]]
    p = rt.trace_band(tx, rx, (4e9, 12e9))
    th = np.arctan2(1.5, 5.0)
    inside = np.sqrt(n2 - np.sin(th) ** 2)
    r = (np.cos(th) - inside) / (np.cos(th) + inside)
    way = np.hypot(3.0, 10.0)
    step = 2 * t * inside / C
    t_, h = p.impulse_response(window="blackman", rx_index=[0], oversample=16)
    h = np.abs(h[0, :, 0, 0])
    free = lambda d: C / (4 * np.pi * 8e9 * d)                               # noqa: E731
    for k, a in enumerate([r, -r * (1 - r ** 2), -r ** 3 * (1 - r ** 2)]):
        around = np.abs(t_ - way / C - k * step) < 0.3e-9
        assert np.isclose(h[around].max(), free(way) * abs(a), rtol=0.03)
        assert abs(t_[around][np.argmax(h[around])] - way / C - k * step) < 0.02e-9
    # through the wall the wave arrives later, by the longer way in a denser material, and more with its echoes
    j = np.nonzero(p.valid[1] & (p.kind[1] == 3))[0][0]
    cos_o = 9.0 / np.hypot(1.0, 9.0)
    n_in = np.sqrt(n2 - 1 + cos_o ** 2)
    first = t * (n_in - cos_o) / C
    r1 = (cos_o - n_in) / (cos_o + n_in)
    echo = 2 * t * n_in / C * r1 ** 4 / (1 - r1 ** 4)                        # mean of the echoes, weighted with their power
    assert np.isclose(p.late[1, j], first + echo, rtol=0.03)
    assert np.isclose(p.arrival[1, j], p.delay[1, j] + p.late[1, j])


def _exact_corner(f, rs, a_s, rr, a_r, soft, wedge=1.5 * np.pi):
    """Waves of a point source behind a perfectly conducting edge, exact (Biot and Tolstoy 1957), free field exp(-jkR)/R.
    Written as an integral over the delay, which a trapezoid rule solves with straight pieces between its points."""
    nu, s = np.pi / wedge, -1 if soft else 1
    turns = [(1, np.pi + a_s - a_r), (1, np.pi - a_s + a_r), (s, np.pi + a_s + a_r), (s, np.pi - a_s - a_r)]
    eta = np.linspace(0, 12, 40001)
    tau = np.sqrt(rs ** 2 + rr ** 2 + 2 * rs * rr * np.cosh(eta)) / C
    g = sum(w * np.sin(nu * p) / (np.cosh(nu * eta) - np.cos(nu * p)) for w, p in turns) / tau
    out = []
    for x in f:
        d = 2 * np.pi * x * np.diff(tau)
        small = np.abs(d) < 1e-5
        q = np.where(small, 1.0, d)
        i0 = np.where(small, 1 - 0.5j * d, (1 - np.exp(-1j * q)) / (1j * q))
        i1 = np.where(small, 0.5 - 1j * d / 3, (np.exp(-1j * q) * (1 + 1j * q) - 1) / q ** 2)
        out.append(np.sum(np.diff(eta) * np.exp(-2j * np.pi * x * tau[:-1]) * (g[:-1] * i0 + np.diff(g) * i1)))
    return -nu / (2 * np.pi * C) * np.array(out)


@pytest.mark.parametrize("a_s, a_r, rs, rr", [(40, 250, 3.0, 2.0), (60, 262, 5.0, 1.0), (230, 25, 2.0, 2.0)])
def test_waves_around_a_metal_corner_are_exact(a_s, a_r, rs, rr):
    s = pg.Scene()
    s.ground_plane = False
    s.add_building([(0, 0), (20, 0), (20, 20), (0, 20)], 60, material="metal")
    at = lambda r, a: np.array([r * np.cos(np.radians(a)), -r * np.sin(np.radians(a)), 30.0])     # noqa: E731
    p = pg.RayTracer(s, max_depth=1, reflection=False).trace_band(at(rs, a_s), at(rr, a_r)[None], (3.1e9, 10.6e9))
    j = np.nonzero(p.valid[0] & np.isclose(p.delay[0] * C, rs + rr))[0]
    f = np.linspace(3.1e9, 10.6e9, 7)
    a = p.a_at(f)[:, 0, j].sum(1) * (4 * np.pi * f / C * np.exp(-2j * np.pi * f * (rs + rr) / C))[:, None, None]
    # soft: field along the edge (V); hard: across it (H, whose unit vector turns around at the receiver)
    assert np.allclose(a[:, 0, 0], _exact_corner(f, rs, np.radians(a_s), rr, np.radians(a_r), True), rtol=0.01)
    assert np.allclose(-a[:, 1, 1], _exact_corner(f, rs, np.radians(a_s), rr, np.radians(a_r), False), rtol=0.01)


def test_a_corner_looks_the_same_from_both_sides():
    # mirrored buildings and the way back lose the same, whichever wall the scene calls the first
    gains = []
    for turn in range(4):
        for mirror in (1, -1):
            t = np.pi / 2 * turn
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, mirror])
            s = pg.Scene()
            s.ground_plane = False
            s.add_building([tuple(R @ q) for q in np.array([(0, 0), (10, 0), (10, -10), (0, -10)], float)], 40, material="concrete")
            ends = [np.r_[R @ (d * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])), 20.0] for d, a in ((0.6, 30.0), (0.4, 245.0))]
            rt = pg.RayTracer(s, max_depth=1, reflection=False)
            for a, b in (ends, ends[::-1]):
                p = rt.trace(a, b[None], 5e9)
                j = np.nonzero(p.valid[0] & np.isclose(p.delay[0] * C, 1.0))[0]
                gains.append(np.abs(p.a[0, j].sum(0))[[0, 1], [0, 1]])
    assert np.allclose(gains, gains[0], rtol=1e-5)
    # the same corner solved with an integral equation, against free space (tools/check_band.py)
    assert np.allclose(20 * np.log10(np.array(gains[0]) / (C / (4 * np.pi * 5e9 * 1.0))), [-20.9, -16.2], atol=0.7)


def test_beams_of_large_arrays_turn_with_frequency():
    s = pg.Scene()
    s.ground_plane = False
    s.add_building([(50, 50), (51, 50), (51, 51), (50, 51)], 1)
    n, a0 = 32, np.radians(40)
    fc = 140e9
    steer = np.exp(-1j * np.pi * np.sin(a0) * (np.arange(n) - (n - 1) / 2)) / np.sqrt(n)
    array = pg.AntennaArray(rows=1, cols=n, polarization="V", element="omni", fc=fc)
    p = pg.RayTracer(s, max_depth=0, diffraction=False).trace_band([0, 0, 5.0], [[20 * np.cos(a0), 20 * np.sin(a0), 5.0]], (130e9, 150e9))
    f = np.linspace(130e9, 150e9, 41)
    H = p.response(f, array)[0, :, 0]
    gain = np.abs(H @ steer) / (C / (4 * np.pi * f * 20.0))
    x = np.pi * np.sin(a0) * (f / fc - 1)
    exact = np.abs(np.sin(n * x / 2) / np.sin(np.where(x == 0, 1, x / 2))) / np.sqrt(n)
    exact[x == 0] = np.sqrt(n)
    assert np.allclose(gain, exact, rtol=1e-6)
    # one amplitude per path cannot do this, copies of the path can
    flat, full = p.to_channel(array)[0], p.to_channel(array, taps=None)[0]
    assert flat.path_info["taps"] == 1 and flat.path_info["fit_error"] > 1 and full.path_info["fit_error"] < 0.03
    G = full.frequency_response(1.0, carriers=f - p.fc, excess_delay=False)[0, :, 0]
    assert np.max(np.abs(G - H)) < 0.03 * np.abs(H).max()


def test_channels_keep_the_response_of_a_band():
    rt = pg.RayTracer(_city(), n_rays=2000, wall_model="slab")
    p = rt.trace_band([0, 5, 8.0], [[5.0, -14.0, 1.5], [-3.0, 17.0, 1.5]], (57e9, 66e9), rx_velocity=(1.0, 0, 0))
    f = np.linspace(57e9, 66e9, 301)
    H = p.response(f)
    err = {}
    for taps in (1, 5, None):
        ch = p.to_channel(taps=taps)
        G = np.stack([c.frequency_response(1.0, carriers=f - p.fc, excess_delay=False)[0] for c in ch])
        err[taps] = np.sqrt(np.mean(np.abs(G - H) ** 2) / np.mean(np.abs(H) ** 2))
    assert err[None] < 0.02 < err[1] and err[5] < err[1]
    # movement: every copy of a path turns with it
    a, b = p.to_channel(times=[0.0, 1e-3], taps=3)[0], p.at(p.fc).to_channel(times=[0.0, 1e-3])[0]
    turn = a.coeff[1, 0, 0].reshape(-1, 3) / a.coeff[0, 0, 0].reshape(-1, 3)
    assert np.allclose(turn, (b.coeff[1, 0, 0] / b.coeff[0, 0, 0])[:, None], atol=1e-6)
    with pytest.raises(ValueError, match="only"):
        p.to_channel(bandwidth=20e9)
    with pytest.raises(ValueError, match="traced from"):
        p.response([70e9])


def test_antennas_with_a_pattern_at_every_frequency():
    el, az = np.linspace(-np.pi / 2, np.pi / 2, 91), np.linspace(-np.pi, np.pi, 181)
    E, A = np.meshgrid(el, az, indexing="ij")

    def horn(f):
        F = np.exp(-(E ** 2 + A ** 2) * (f / 5e9) ** 2) * (f / 5e9) * np.exp(1j * f / 3e9)
        return pg.PatternArray(F, 0 * F, el, az, fc=f)
    antenna = pg.BandAntenna.over((3e9, 9e9), horn, tol=1e-3)
    assert 9 <= len(antenna.freqs) <= 33 and antenna.freqs[0] == 3e9 and antenna.freqs[-1] == 9e9
    assert antenna.n_elements == 1 and antenna.with_fc(5e9).fc == 5e9
    f = 6.21e9
    assert np.allclose(antenna.with_fc(f).e_theta, horn(f).e_theta, atol=3e-3)
    d = np.array([[0.9, 0.3, 0.1], [0.5, -0.7, 0.4]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    got = antenna.fields(d, (10, 5, 0), [f, 4e9])
    want = [horn(x).field_gcs(d, (10, 5, 0)) for x in (f, 4e9)]
    for i in range(2):
        assert np.allclose(got[i], np.stack([w[i] for w in want]), atol=3e-3)
    # in a response, and in every other part of Propagon at one carrier
    rt = pg.RayTracer(_city(), max_depth=1)
    tx, rx = [0, 5, 8.0], [[5.0, -14.0, 1.5]]
    p = rt.trace_band(tx, rx, (4e9, 8e9))
    H = p.response([f], tx_array=antenna, tx_orientation=(-80, 10, 0))[0, 0]
    h = rt.trace(tx, rx, f).to_channel(horn(f), tx_orientation=(-80, 10, 0))[0].coeff.sum(-1)[0]
    assert np.allclose(H, h, rtol=0.02)
    assert np.isfinite(p.to_channel(antenna, taps=3)[0].coeff).all()
    with pytest.raises(ValueError):
        pg.BandAntenna([horn(5e9), horn(5e9)])


def test_received_waveforms():
    s = pg.Scene()
    p = pg.RayTracer(s, max_depth=1).trace_band([0, 0, 10.0], [[50.0, 0, 1.5]], (3e9, 9e9))
    assert p.valid.sum() == 2                                                # direct and ground
    fs, n = 5e9, 64
    x = np.hanning(33)[1:-1] * np.exp(2j * np.pi * 0.05 * np.arange(31))
    t, y = p.receive(np.r_[x, np.zeros(n)], fs)
    H = p.response(p.fc + np.linspace(-1.2e9, 1.2e9, 2401))[0, :, 0, 0]
    # the energy that arrives is that of the pulse times the response over its band
    X = np.exp(-2j * np.pi * np.outer(np.linspace(-1.2e9, 1.2e9, 2401) / fs, np.arange(31))) @ x
    assert np.isclose(np.sum(np.abs(y) ** 2), np.sum(np.abs(X * H) ** 2) * 1e6 / fs, rtol=0.02)
    first = t[np.nonzero(np.abs(y[0, :, 0]) > 0.02 * np.abs(y).max())[0][0]]
    assert 0 < first - p.delay[0, 0] < 5 / fs
    two = p.receive(np.stack([x, 0 * x], 1), fs, tx_array=pg.AntennaArray(rows=1, cols=2, polarization="V", element="omni"))[1]
    assert two.shape[2] == 1


def test_trees_over_a_band():
    m = V.get_medium("conifer")
    lo, hi = 26e9, 30e9
    f = 27.1e9
    a, b = m.optics(f, (lo, hi)), m.optics(f)
    assert np.allclose(a.loss, b.loss, rtol=1e-3) and np.allclose(a.phase_function, b.phase_function, rtol=0.02) and abs(a.albedo - b.albedo) < 1e-3
    s = pg.Scene()
    s.add_tree((12, 0.4), height=9, width=5, medium="conifer")
    s.add_volume(V.Volume.everywhere(V.rain(20)))
    rt = pg.RayTracer(s, volume_rays=32, volume_walks=1500)
    tx, rx = [0, 0, 5.0], np.c_[np.full(10, 24.0), np.linspace(-3, 3, 10), np.full(10, 2.0)]
    p = rt.trace_band(tx, rx, (lo, hi))
    P = np.sum(np.abs(p.a_at([lo, hi])[..., 0]) ** 2, -1) * p.valid
    for i, x in enumerate((lo, hi)):
        q = rt.trace(tx, rx, x)
        Q = np.sum(np.abs(q.a[..., 0]) ** 2, -1) * q.valid
        for kind, tol in ((0, 0.01), (10, 0.5)):                             # direct waves; scattered ones drawn anew
            assert abs(10 * np.log10((P[i] * (p.kind == kind)).sum() / (Q * (q.kind == kind)).sum())) < tol


def test_extra_directions_of_walls_over_a_band():
    from propagon import fullwave as fw
    brick = fw.Cell((0.12, None), 0.1, 4.0 - 0.1j).box((0.015, 0.105), None, (0.015, 0.085), 1.0)
    s = _sheet(fw.wall_material("bricks", brick, base="itu-brick", register=False, detail=0.6), 9.0)
    rt = pg.RayTracer(s, wall_model="slab", refraction=True, max_depth=1, diffraction=False)
    tx, rx = [1, 0, 1.5], [[-3, 0, 1.5], [2, 9, 1.5]]
    p = rt.trace_band(tx, rx, (3.45e9, 3.55e9), tol=0.03)
    f = 3.471e9
    q = rt.trace(tx, rx, f)
    h, size = _fields(q, f)
    assert (p.kind == 8).sum() == (q.kind == 8).sum() >= 4
    assert np.all(np.abs(p.response([f])[:, 0, 0, 0] - h) < 0.01 * size)


def test_one_frequency_and_nothing_to_see():
    rt = pg.RayTracer(_city(), max_depth=1, diffraction=False)
    p = rt.trace_band([0, 5, 8.0], [[5.0, -14.0, 1.5]], (7e9, 7e9), tx_velocity=(3, 0, 0))
    q = rt.trace([0, 5, 8.0], [[5.0, -14.0, 1.5]], 7e9, tx_velocity=(3, 0, 0))
    assert len(p.nodes) == 1 and np.allclose(p.a, q.a) and np.allclose(p.doppler, q.doppler)
    assert np.allclose(p.to_channel(taps=None)[0].coeff, q.to_channel()[0].coeff)
    with pytest.raises(ValueError):
        p.impulse_response()
    s = _city()
    s.ground_plane = False
    none = pg.RayTracer(s, max_depth=0, diffraction=False).trace_band([0, 5, 8.0], [[90.0, 0.0, 1.5]], (6e9, 7e9))
    assert not none.valid.any() and not none.response([6.5e9]).any() and none.to_channel(taps=None)[0].coeff.shape[-1] == 0
    with pytest.raises(ValueError):
        rt.trace_band([0, 5, 8.0], [[5.0, -14.0, 1.5]], (9e9, 7e9))


def test_warning_when_the_paths_change_too_fast():
    s = _sheet(pg.Material("lossless", 4.0, 0.0, 0.0, 0.0, (0.1, 1000.0), thickness=0.5))
    rt = pg.RayTracer(s, wall_model="slab", max_depth=1, diffraction=False)
    with pytest.warns(UserWarning, match="frequency"):
        p = rt.trace_band([0, 0, 0], [[3.0, 0, 0]], (20e9, 40e9), max_nodes=33)
    assert len(p.nodes) == 33 and p.error > 0.01


def test_interpolation():
    x = wb.chebyshev(1.0, 3.0, 17)
    assert np.allclose(x[::2], wb.chebyshev(1.0, 3.0, 9)) and x[0] == 1.0 and x[-1] == 3.0
    f = np.linspace(1, 3, 57)
    assert np.allclose(wb.interpolation(x, f) @ np.exp(3j * x), np.exp(3j * f), atol=1e-9)
    assert np.allclose(wb._between(np.linspace(1, 3, 9), f) @ np.linspace(1, 3, 9) ** 3, f ** 3)
