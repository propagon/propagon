"""Moving bodies and the chirp radar (7.4)."""
import numpy as np
import pytest

import propagon as pg
from propagon import fullwave, movers, radarscene
from propagon.radarscene import Radar, RadarData


def ball(position, velocity=(0, 0, 0), radius=0.1):
    return movers.mover(movers.Ellipsoid((2 * radius,) * 3), position=position, velocity=velocity)


def cross_section(shape, direction, fc, polarization=0, R=1e5):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    B = pg.radar._basis(d[None])[0, polarization]
    x, F = shape.glints(R * d[None], R * d[None], B[None].astype(complex), fc, 10.0)
    k = 2 * np.pi * fc / pg.SPEED_OF_LIGHT
    a = (F[0] @ B) * np.exp(-2j * k * (np.linalg.norm(R * d - x[0], axis=1) - R))
    return np.abs(a.sum()) ** 2


# --------------------------------------------------------------------------- #
# shapes
# --------------------------------------------------------------------------- #
def test_highlight_of_an_ellipsoid():
    a, b, c = 0.15, 0.1, 0.2
    e = movers.Ellipsoid((2 * a, 2 * b, 2 * c))
    for d in ([1, 0, 0], [0, 0, 1], [0.3, 0.5, 0.81], [-0.6, 0.7, -0.2]):
        n = np.array(d) / np.linalg.norm(d)
        want = np.pi * (a * b * c) ** 2 / ((a * n[0]) ** 2 + (b * n[1]) ** 2 + (c * n[2]) ** 2) ** 2       # geometric optics
        assert cross_section(e, d, 10e9) == pytest.approx(want, rel=1e-3)
    # the same body of skin and of a rough metal
    skin = movers.Ellipsoid((2 * a, 2 * b, 2 * c), material="skin")
    eps = movers.skin_permittivity(77e9)
    r = abs((1 - np.sqrt(eps)) / (1 + np.sqrt(eps))) ** 2
    assert 0.3 < r < 0.4
    assert cross_section(skin, [1, 0, 0], 77e9) / cross_section(e, [1, 0, 0], 77e9) == pytest.approx(r, rel=1e-3)


def test_skin_follows_the_published_values():
    for ghz, want in ((28, 16.6 - 16.6j), (60, 8.0 - 10.9j), (73, 6.8 - 9.3j)):
        assert abs(movers.skin_permittivity(ghz * 1e9) - want) < 0.12


@pytest.mark.parametrize("radius", [0.02, 0.05, 0.3, 4.0])
def test_rod_is_a_piece_of_the_exact_infinite_cylinder(radius):
    from scipy import special as sp
    fc, length = 3e9, 0.7
    x = 2 * np.pi * radius
    n = np.arange(0, int(x + 6 * x ** (1 / 3) + 12))
    e = np.where(n == 0, 1, 2) * (-1.0) ** n
    along, across = np.sum(e * sp.jv(n, x) / sp.hankel2(n, x)), np.sum(e * sp.jvp(n, x) / sp.h2vp(n, x))
    rod = movers.Rod(length, radius * pg.wavelength(fc))
    for pol, a in ((0, along), (1, across)):
        assert cross_section(rod, [1, 0, 0], fc, pol) == pytest.approx(4 * length ** 2 / np.pi * abs(a) ** 2, rel=2e-3)


def test_rod_against_the_exact_solver():
    from propagon import fullwave as fw
    fc, d = 3e9, np.array([[1.0, 0, 0]])
    lam = pg.wavelength(fc)
    s = fw.Model(fw.cylinder(0.3 * lam, 5 * lam, 0.125 * lam)).solve(fc, incident=-d).scattering(d)[0, 0]
    for pol in (0, 1):                                                       # field along and across the rod
        want = 20 * np.log10(abs(s[pol, pol]))
        assert 10 * np.log10(cross_section(movers.Rod(5 * lam, 0.3 * lam), d[0], fc, pol)) == pytest.approx(want, abs=0.5)


def test_rods_on_both_sides_of_a_piece_add_up():
    fc = 24e9
    whole = movers.Rods([[0, 0, -0.1]], [[0, 0, 0.1]], 0.004)
    halves = movers.Rods([[0, 0, -0.1], [0, 0, 0.02]], [[0, 0, 0.02], [0, 0, 0.1]], 0.004)
    for d in ([1, 0, 0], [1, 0, 0.02]):
        assert cross_section(whole, d, fc) == pytest.approx(cross_section(halves, d, fc), rel=1e-3)


def test_rough_body_has_lamberts_echo():
    # rough metal ball: sigma = 4 integral of cos^2 over the lit side = 8/3 pi a^2, less 1/11 in the other polarization
    s = radarscene.radar_cross_section(movers.mover(movers.Ellipsoid((0.4,) * 3, roughness=1.0), spin=(0, 0, 3.7)), 77e9, looks=600)
    assert s.mean() == pytest.approx(8 / 3 * np.pi * 0.2 ** 2 / 1.1, rel=0.15)
    assert np.median(s) / s.mean() == pytest.approx(np.log(2), abs=0.12)                        # speckle


# --------------------------------------------------------------------------- #
# people
# --------------------------------------------------------------------------- #
def test_a_person_walks_without_sliding():
    v, h = 1.4, 1.75
    m = movers.pedestrian(v, h)
    T = 1 / m.info["strides_per_second"]
    assert m.info["style"] == "walk" and 1.6 < 2 / T < 2.1                                       # steps per second
    t = np.linspace(0, T, 241)
    P = {p.name: c for p, (_, c) in zip(m.parts, m.poses(t))}
    foot = P["left foot"]
    down = foot[:, 2] < np.percentile(foot[:, 2], 40)                                          # the foot stands
    speed = np.gradient(foot[:, 0], t)
    assert abs(np.median(speed[down])) < 0.25 * v
    assert 2.4 * v < speed.max() < 3.8 * v                                                     # and swings
    assert foot[:, 2].min() > 0 and foot[:, 2].max() < 0.35
    assert np.gradient(P["chest"][:, 0], t).mean() == pytest.approx(v, rel=0.01)
    assert P["head"][:, 2].max() < h and P["head"][:, 2].min() > 0.88 * h
    # left and right take turns
    assert np.corrcoef(P["left foot"][:, 0] - v * t, P["right foot"][:, 0] - v * t)[0, 1] < -0.5


def test_running_standing_and_a_track():
    assert movers.pedestrian(3.0).info["style"] == "run"
    assert movers.pedestrian(1.8, style="run").info["strides_per_second"] > 0.95
    t = np.linspace(0, 1, 9)
    still = movers.pedestrian(0.0, position=(3, 1, 0))
    assert all(np.allclose(c, c[0]) for _, c in still.poses(t))
    tt = np.linspace(0, 4, 41)
    w = movers.pedestrian(track=(tt, np.c_[2 * np.cos(tt / 2), 2 * np.sin(tt / 2), 0 * tt]))    # around a circle at 1 m/s
    c = w.centre(np.linspace(0.5, 3.5, 50))
    assert np.allclose(np.hypot(c[:, 0], c[:, 1]), 2, atol=0.12)
    assert w.info["speed"] == pytest.approx(1.0, abs=0.02)


# --------------------------------------------------------------------------- #
# radar
# --------------------------------------------------------------------------- #
def test_radar_equation_and_detection():
    r = Radar.automotive()
    p, v = np.array([12.34, 3.0, 0.2]), np.array([-3.21, 0.5, 0])
    m = ball(p, v)
    d = r.record(m, frames=2, seed=1)
    x = p + d.times[1].mean() * v
    R = np.linalg.norm(x)
    q = d.detections(1)[0]
    assert q["range_m"] == pytest.approx(R - 0.1, abs=0.05)
    assert q["speed"] == pytest.approx(-(x @ v) / R, abs=0.03)
    assert q["azimuth_deg"] == pytest.approx(np.degrees(np.arctan2(x[1], x[0])), abs=1.0)
    s = r.record(m, frames=1, noise=False).samples
    x = p + r.times(1).mean() * v
    R = np.linalg.norm(x)
    want = 10 ** (-1.8) * 10 ** 2 * r.wavelength ** 2 * np.pi * 0.1 ** 2 / ((4 * np.pi) ** 3 * (R - 0.1) ** 4)
    assert np.mean(np.abs(s) ** 2) == pytest.approx(want, rel=2e-3)
    # noise alone
    n = r.record([], frames=1).samples
    assert np.mean(np.abs(n) ** 2) == pytest.approx(r.noise_power, rel=0.02)
    assert r.record([], frames=1).range_doppler().power.mean() == pytest.approx(r.noise_power, rel=0.03)


def test_moving_radar_and_separate_receiver():
    r = Radar.automotive(position=(0, 0, 1.0), velocity=(5.0, 0, 0))
    d = r.record(ball((15, 4, 1)), frames=1)
    q, t = d.detections()[0], d.times.mean()
    R = np.hypot(15 - 5 * t, 4)
    assert q["speed"] == pytest.approx(5 * (15 - 5 * t) / R, abs=0.03) and q["range_m"] == pytest.approx(R - 0.1, abs=0.05)
    r = Radar.automotive(position=(0, 0, 1.0), receiver=(0, 6, 1.0))
    d = r.record(ball((10, 2, 1), (-3, 1, 0)), frames=1)
    q, x, v = d.detections()[0], np.array([10, 2, 0]) + d.times.mean() * np.array([-3, 1, 0]), np.array([-3, 1, 0])
    a, b = np.linalg.norm(x), np.linalg.norm(x - [0, 6, 0])
    assert q["range_m"] == pytest.approx((a + b) / 2 - 0.1, abs=0.06)
    assert q["speed"] == pytest.approx(-(v @ x / a + v @ (x - [0, 6, 0]) / b) / 2, abs=0.03)


def test_floor_gives_the_four_echoes_of_radar_echoes():
    fc, half, pos = 24e9, np.array([0.25, 0.2, 0.3]), (6, 0.5, 1.0)
    rt = pg.RayTracer(pg.Scene(ground_material="concrete"))
    s = pg.fullwave.shapes.sphere(1.0, 0.05)
    for pol in "VH":
        r = Radar(fc=fc, bandwidth=1e6, n_samples=4, n_chirps=1, position=(0, 0, 0.9), polarization=pol, power_dbm=30.0)
        a = r.record(movers.mover(movers.Ellipsoid(2 * half), position=pos), frames=1, tracer=rt, noise=False).samples
        e = pg.radar.radar_echoes(rt, r.position, [r.position], pg.objects.mesh_object(s.vertices * half, s.faces, position=pos), fc, near_field=True)
        j = "VH".index(pol)
        want = np.abs(np.sum(e.a[0, :, j, j] * np.exp(-2j * np.pi * fc * e.delay[0]))) ** 2
        assert e.valid.sum() == 4
        assert 10 * np.log10(np.mean(np.abs(a) ** 2)) == pytest.approx(10 * np.log10(want), abs=0.5)


def test_compiled_and_plain_code_agree(monkeypatch):
    if not radarscene.HAVE_NUMBA:
        pytest.skip("numba is not installed")
    half = pg.wavelength(77e9) / 2
    r = Radar(fc=77e9, bandwidth=670e6, n_samples=64, chirp_period=25e-6, n_chirps=16, tx=np.outer(4 * half * np.arange(2), [0, 1.0, 0]),
              rx=np.outer(half * np.arange(2), [0, 1.0, 0]), position=(0, 0, 0.7), velocity=(3.0, 0, 0), heading=5)
    rt = pg.RayTracer(pg.Scene(ground_material="concrete"))
    m = [movers.pedestrian(1.4, position=(7, 1, 0), heading=170), movers.multirotor(position=(9, -1, 3), velocity=(2, 0, 0), rpm=(5000, 5200, 5400, 5600))]
    a = r.record(m, frames=2, tracer=rt, noise=False).samples
    monkeypatch.setattr(radarscene, "HAVE_NUMBA", False)
    b = r.record(m, frames=2, tracer=rt, noise=False).samples
    assert np.linalg.norm(a - b) < 2e-5 * np.linalg.norm(b)


def test_wheels_and_rotors_show_their_speeds():
    v = 6.0
    r = Radar(fc=77e9, bandwidth=500e6, n_samples=128, chirp_period=25e-6, n_chirps=512, position=(0, 0, 0.34))
    c = movers.cyclist(v, position=(12, 0, 0), heading=180)
    c.parts = [p for p in c.parts if "spokes" in p.name]
    s = r.record(c, frames=8, noise=False).spectrogram(oversample=2)
    P = s.power.mean(0)
    edge = s.speed[P > 1e-2 * P.max()]
    assert edge[0] == pytest.approx(v * (1 - 0.31 / 0.34), abs=0.35) and edge[-1] == pytest.approx(v * (1 + 0.31 / 0.34), abs=0.35)
    d = movers.multirotor(rotors=1, span=0.02, radius=0.11, rpm=4800, blade_material=None, roughness=0.0)
    d.parts = [p for p in d.parts if "blade" in p.name]
    s = Radar(fc=24e9, bandwidth=200e6, n_samples=32, chirp_period=20e-6, n_chirps=4096, position=(-8, 0, -1.7)).record(
        d, frames=1, noise=False).spectrogram(window=64, hop=8, oversample=4)
    m = s.power.max(0)
    assert np.abs(s.speed[m > 1e-2 * m.max()]).max() == pytest.approx(d.info["tip_speed"], rel=0.12)
    fast = s.power[:, np.abs(s.speed) > 0.5 * d.info["tip_speed"]].sum(1)
    f = np.fft.rfftfreq(8 * len(fast), s.time[1] - s.time[0])
    A = np.abs(np.fft.rfft((fast - fast.mean()) * np.hanning(len(fast)), 8 * len(fast))) * ((f > 100) & (f < 250))
    assert f[A.argmax()] == pytest.approx(160, abs=3)                                          # two blades, 80 turns per second


def test_steps_of_a_walker():
    r = Radar(fc=60e9, bandwidth=2e9, n_samples=128, chirp_period=60e-6, n_chirps=128, frame_period=0.04, position=(0, 0, 1.0),
              beamwidth_deg=(78, 28), gain_dbi=7.0)
    m = movers.pedestrian(1.3, position=(6, 0, 0), heading=180)
    d = r.record(m, duration=1.6)
    s = d.spectrogram(remove_static=True, range_m=(0.5, 8))
    assert np.median(s.mean_speed()) == pytest.approx(1.3, abs=0.2)
    top = np.percentile(s.edges(0.01)[:, 1], 90)
    assert 1.9 * 1.3 < top < 3.1 * 1.3
    P, t, x = d.range_time(remove_static=True)
    peak = x[P.argmax(1)]
    assert np.polyfit(t, peak, 1)[0] == pytest.approx(-1.3, abs=0.2)


def test_beam_heading_and_downtilt():
    kw = dict(bandwidth=1e6, n_samples=4, n_chirps=1, power_dbm=30.0)
    p = np.array([3.0, 8.0, 1.0])
    full = np.abs(Radar(position=(0, 0, 3.0), **kw).record(ball(p), frames=1, noise=False).samples).mean()
    d = p - [0, 0, 3.0]
    az, el = np.degrees(np.arctan2(d[1], d[0])), np.degrees(np.arctan2(d[2], np.hypot(*d[:2])))
    r = Radar(position=(0, 0, 3.0), beamwidth_deg=(40, 20), heading=az, downtilt=-el, **kw)
    assert np.abs(r.record(ball(p), frames=1, noise=False).samples).mean() == pytest.approx(full, rel=1e-3)
    off = r.copy(heading=az - 20)                                                              # half the width: 3 dB on each way
    assert 20 * np.log10(np.abs(off.record(ball(p), frames=1, noise=False).samples).mean() / full) == pytest.approx(-6, abs=0.3)


def test_scene_echoes_stand_still_unless_the_radar_moves():
    sc = pg.Scene(ground_material="concrete")
    sc.add_building([[8, 3], [20, 3], [20, 9], [8, 9]], 8.0, material="concrete")
    rt = pg.RayTracer(sc, max_depth=1)
    for v in (0.0, 4.0):
        r = Radar.automotive(position=(0, 0, 1.0), velocity=(v, 0, 0))
        q = [x for x in r.record([], frames=1, tracer=rt, clutter=True).detections() if 7 < x["range_m"] < 10]
        assert q and q[0]["speed"] == pytest.approx(v * np.cos(np.arctan2(3, 8)), abs=0.1)


def test_measured_samples_fit_in():
    r = Radar.automotive()
    d = r.record(ball((10, 0, 0), (-2, 0, 0)), frames=1, noise=False)
    e = RadarData.from_samples(np.conj(d.samples), r, conjugate=True)
    assert np.allclose(e.range_doppler().power, d.range_doppler().power, atol=0)
    with pytest.raises(ValueError):
        RadarData.from_samples(d.samples[..., :-1], r)


def test_stronger_echo_on_request():
    m = movers.mover(movers.Ellipsoid((0.2, 0.2, 0.2)))
    a, b = (radarscene.radar_cross_section(x, looks=2).mean() for x in (m, m.scale_echo(6.0)))
    assert 10 * np.log10(b / a) == pytest.approx(6, abs=1e-3)
    d = movers.multirotor().scale_echo(3, "blade")
    assert {p.shape.loss_db for p in d.parts if "blade" in p.name} == {-3} and {p.shape.loss_db for p in d.parts if "blade" not in p.name} == {0}


def test_lines_that_draw_a_body():
    """The outline of a box has the size of the box; points of a rolling wheel move at up to twice its speed."""
    box = movers.mover(movers.RoundBox((2.0, 1.0, 0.5), 8.0), position=(3, 0, 1), velocity=(4, 0, 0))
    (name, x, v, closed), = box.lines([0.0, 1.0], look=(0, 1, 0))
    assert closed and x.shape == (2, 24, 3)
    assert np.allclose(np.ptp(x[0], axis=0)[[0, 2]], (2.0, 0.5), atol=0.02)
    assert np.allclose(x[1].mean(0) - x[0].mean(0), (4, 0, 0), atol=0.01) and np.allclose(v, (4, 0, 0), atol=1e-4)
    car = movers.car(8.0)
    v = np.concatenate([v[0, :, 0] for n, _, v, _ in car.lines(0.1) if "rim" in n or "spokes" in n])
    assert v.min() < 4 and 12 < v.max() < 16
    assert len(movers.pedestrian().lines(0.0)) == 15
    cube = fullwave.box((1, 1, 1), 2.0)
    solid = movers.mover(movers.Mesh(cube.vertices, cube.faces, two_sided=False))
    assert len(solid.lines(0.0)) == 12                              # the edges of a cube
