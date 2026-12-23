"""People in links, antennas that they wear and hold (7.7)."""
import json
from pathlib import Path

import numpy as np
import pytest

import propagon as pg
from propagon import bodies, movers, onbody
from propagon import fullwave as fw
from propagon.fullwave.mie import sphere_dipole, sphere_rcs
from propagon.geometry import SPEED_OF_LIGHT
from propagon.raytrace import RayTracer
from propagon.scene import Scene

EXACT = np.load(Path(__file__).parent / "data" / "person_exact.npz")
UP = np.array([0, 0, 5.0])


def dB(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


def open_air():
    s = Scene()
    s.ground_plane = False
    return s


def field(paths, moment):
    """Electric field (M, 3) at every receiver from a small dipole along ``moment``, 1 at a distance of 1 m."""
    E, k = np.zeros((paths.n_rx, 3), complex), 2 * np.pi * paths.fc / SPEED_OF_LIGHT
    for i in range(paths.n_rx):
        on = paths.valid[i]
        sent = np.einsum("nji,j->ni", bodies._basis(paths.dod[i, on]), moment)
        E[i] = np.einsum("nij,njk,nk,n->i", bodies._basis(paths.doa[i, on]), paths.a[i, on], sent,
                         np.exp(-1j * k * SPEED_OF_LIGHT * paths.delay[i, on]))
    return E * 4 * np.pi * paths.fc / SPEED_OF_LIGHT


def gain_db(paths):
    return 10 * np.log10(np.array([np.sum(np.abs(c.coeff.sum(-1)) ** 2) for c in paths.to_channel()]))


def metal_person(position, turn=0.0, names=None):
    m = movers.pedestrian(speed=0, height=1.8, roughness=0, position=position, heading=turn)
    if names:
        m.parts = [p for p in m.parts if p.name in names]
    for p in m.parts:
        p.shape.material = None
    return m


# --------------------------------------------------------------------------- #
# the exact sphere
# --------------------------------------------------------------------------- #
def test_exact_dipole_next_to_a_sphere():
    a, fc = 0.15, 2.45e9
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    for eps in (None, 38 - 11j):
        # from far away the sphere sends back its radar cross section
        far = 2e4
        E = sphere_dipole(a, fc, (0, 0, far), (0, 0, far * 1.0001), (1, 0, 0), eps, free=False)[0, 0]
        assert 4 * np.pi * abs(E * far * far * 1.0001) ** 2 == pytest.approx(sphere_rcs(a, fc, eps_r=eps), rel=1e-3)
        # the ends change places
        p, q = np.array([0.3, -0.5, 0.8]), np.array([0.9, 0.2, -0.4])
        A, B = np.array([0.05, 0.03, 0.17]), np.array([-0.12, 0.1, -0.09])
        assert q @ sphere_dipole(a, fc, A, B, p, eps)[0] == pytest.approx(p @ sphere_dipole(a, fc, B, A, q, eps)[0], rel=1e-9)
    # on metal the field stands on the surface
    t = np.radians([30, 80, 150])
    n = np.stack([np.sin(t), 0 * t, np.cos(t)], 1)
    E = sphere_dipole(a, fc, (0, 0, 0.2), (a + 1e-7) * n, (0.4, 0.2, 1))
    along = E - np.sum(E * n, 1)[:, None] * n
    assert np.all(np.linalg.norm(along, axis=1) < 1e-4 * np.linalg.norm(E, axis=1))
    assert np.abs(sphere_dipole(a, fc, (0, 0, 3), (0, 0, 2.99), (1, 0, 0))[0, 0]) == pytest.approx(
        np.abs(1 + 1 / (1j * k * 0.01) + 1 / (1j * k * 0.01) ** 2) / 0.01, rel=0.01)
    with pytest.raises(ValueError):
        sphere_dipole(a, fc, (0, 0, 0.1), (0, 0, 1))


# --------------------------------------------------------------------------- #
# around the outline
# --------------------------------------------------------------------------- #
def test_outline_of_a_ball_is_the_circle_of_its_shadow():
    ball = [(movers.Ellipsoid((0.4,) * 3), np.eye(3), np.array([3.0, 0, 0]))]
    o = bodies.outline(ball, np.zeros(3), 50.0)
    assert len(o.loops) == 1 and len(o.a) == len(o.x)
    np.testing.assert_allclose(np.linalg.norm(o.x - [3, 0, 0], axis=1), 0.2, atol=1e-9)
    np.testing.assert_allclose(o.x[:, 0], 3 - 0.2 ** 2 / 3, atol=1e-9)
    np.testing.assert_allclose(np.sum(o.n * o.x, 1), 0, atol=1e-9)
    np.testing.assert_allclose(o.rho, 0.2, rtol=0.02)


def test_two_balls_share_one_outline():
    ball = movers.Ellipsoid((0.4,) * 3)
    parts = [(ball, np.eye(3), np.array([3.0, y, 0])) for y in (-0.12, 0.12)]
    o = bodies.outline(parts, np.zeros(3), 50.0)
    assert len(o.loops) == 1 and set(o.part) == {0, 1}
    # no element lies in the picture of the other ball
    y, z = (0.5 * (o.x[o.a] + o.x[o.b])[:, i] / (0.5 * (o.x[o.a] + o.x[o.b])[:, 0]) for i in (1, 2))
    edge = np.tan(np.arcsin(0.2 / np.hypot(3, 0.12)))
    for s in (-1, 1):
        assert np.all(np.hypot(y - s * 0.04, z) > 0.985 * edge)


@pytest.mark.parametrize("fc, eps, limit", [(2.45e9, 38 - 11j, 0.09), (5.8e9, 35 - 11j, 0.06), (5.8e9, None, 0.06)])
def test_field_behind_a_ball_is_the_exact_one(fc, eps, limit):
    a, S = 0.15, np.array([0, 0, 1.2])
    ball = movers.mover(movers.Ellipsoid((2 * a,) * 3, material=eps))
    t = np.radians([100, 120, 140, 160, 175, 180])
    P = 0.8 * np.stack([np.sin(t), 0 * t, np.cos(t)], 1)
    for p in ((1.0, 0, 0), (0, 1.0, 0)):
        exact = sphere_dipole(a, fc, S, P, p, eps)
        free = exact - sphere_dipole(a, fc, S, P, p, eps, free=False)
        got = bodies.factor(ball, S, P, fc, p)
        want = np.sum(exact * free.conj(), 1) / np.sum(np.abs(free) ** 2, 1)
        assert np.abs(got - want).max() < limit


def test_flat_sides_have_the_radius_that_the_wave_feels():
    k = 2 * np.pi * 28e9 / SPEED_OF_LIGHT
    # the middle of a flat side: no curvature in the point itself, but next to it
    for p in (4.0, 6.0):
        box = movers.RoundBox((0.27, 0.3, 0.36), power=(p, p), material="skin")
        rho = bodies.felt_radius(box, np.array([[0, 0.15, 0.0]]), np.array([[1.0, 0, 0]]), k)[0]
        s = rho / np.cbrt(k * rho / 2)
        h = 2 * 0.15 * ((1 + (s / 0.135) ** p) ** (1 / p) - 1)               # heights of the tangent over the surface on both sides
        assert rho == pytest.approx(s ** 2 / h - h / 4, rel=0.01), (p, rho)
    ball = movers.Ellipsoid((0.3, 0.3, 0.3))
    assert np.allclose(bodies.felt_radius(ball, np.eye(3) * 0.15, np.roll(np.eye(3), 1, 1), k), 0.15, rtol=0.02)


def test_no_place_near_a_person_gets_too_much():
    # base stations straight in front, beside and behind see the flat sides of the body edge on
    rng, fc = np.random.default_rng(5), 28e9
    scene = open_air()
    ben = scene.add_person("ben", position=(0, 0, 1.0))
    ben.hold("browse")
    rt = RayTracer(scene, max_depth=0)
    P = rng.uniform((-0.7, -0.7, 1.0), (0.7, 0.7, 2.9), (250, 3))
    P = P[np.all([(shape.gauge((P - c) @ R) - 1) * shape.semi.min() > 0.005 for shape, R, c in ben.parts()], 0)]
    for tx in ((-40, 0, 1.9), (0, 30, 2.6), (20, 0, 2.3), (0, -25, 1.5)):
        paths, tx = rt.trace(tx, P, fc), np.array(tx, float)
        R0 = np.linalg.norm(P - tx, axis=1)
        E = np.linalg.norm(field(paths, np.array([0, 0, 1.0])), axis=1) * R0
        free = np.sqrt(1 - ((P - tx)[:, 2] / R0) ** 2)
        assert np.all(np.isfinite(E)) and E.max() < 2.3, (tx, E.max())
        assert np.median(E / free) == pytest.approx(1, abs=0.2)


@pytest.mark.parametrize("case, fc, turn, limits", [("front_1200", 1.2e9, 0, (2.4, 1.6)), ("front_2450", 2.45e9, 0, (2.8, 2.0)),
                                                    ("side_2450", 2.45e9, 90, (1.6, 1.5))])
def test_metal_person_against_the_exact_solver(case, fc, turn, limits):
    y, z = np.meshgrid(np.linspace(-0.6, 0.6, 25), np.linspace(-1.0, 1.0, 21))
    P = np.c_[np.full(y.size, 4.0), y.ravel(), z.ravel()]
    for j, limit in enumerate(limits):
        d = dB(bodies.factor(metal_person((2.0, 0, -0.99), turn), np.zeros(3), P[::3], fc, "VH"[j])) - dB(EXACT[case][j, ::3])
        assert np.sqrt(np.mean(d ** 2)) < limit
        assert np.median(np.abs(d)) < 1.6


# --------------------------------------------------------------------------- #
# over the skin
# --------------------------------------------------------------------------- #
def test_straight_lines_past_a_person():
    parts = bodies.Body(movers.pedestrian(speed=1.4, height=1.8)).parts(0.4)
    rng = np.random.default_rng(3)
    S = np.array([-0.8, 0.1, 1.1])
    P = np.array([0.8, 0, 1.0]) + rng.uniform(-1, 1, (300, 3)) * [0.4, 0.6, 0.9]
    t = np.linspace(0, 1, 4001)[:, None]
    want = [np.array([np.any(s.gauge((S + t * (p - S) - c) @ R) < 1 - 1e-6) for s, R, c in parts]) for p in P]
    got = bodies._blocked(parts, S, P)
    assert np.mean(got != np.array(want)) < 2e-3                              # sampled lines miss a few that graze
    np.testing.assert_array_equal(bodies._in_front(parts, S, P), ~got.any(1))


def test_ways_around_a_ball():
    a, h1, h2 = 0.15, 0.02, 0.4
    ball = [(movers.Ellipsoid((2 * a,) * 3), np.eye(3), np.zeros(3))]
    t = np.radians([120, 150, 170])
    P = (a + h2) * np.stack([np.sin(t), 0 * t, np.cos(t)], 1)
    w = onbody.find_ways(ball, (0, 0, a + h1), P, 50.0)
    c1, c2 = np.arccos(a / (a + h1)), np.arccos(a / (a + h2))
    for i in range(3):
        L = np.sort(w.length[w.observer == i])
        ends = np.sqrt((a + h1) ** 2 - a ** 2) + np.sqrt((a + h2) ** 2 - a ** 2)
        np.testing.assert_allclose(L, ends + a * np.array([t[i] - c1 - c2, 2 * np.pi - t[i] - c1 - c2]), rtol=1e-4)
    # rays that leave the pole at the angle 1 apart
    first = w.length < np.pi * a + 0.7
    along = w.free[:, 0] + 0 * w.length
    assert first.any() and np.all(along > 0)
    np.testing.assert_allclose(w.free, np.tile([np.sqrt((a + h1) ** 2 - a ** 2), np.sqrt((a + h2) ** 2 - a ** 2)], (len(w.length), 1)), rtol=1e-3)


@pytest.mark.parametrize("fc", [2.45e9, 28e9])
def test_antennas_on_a_ball_of_skin(fc):
    a = 0.15
    scene = open_air()
    scene.add_body(movers.mover(movers.Ellipsoid((2 * a,) * 3, material="skin"), position=UP))
    rt, eps, t = RayTracer(scene), movers.skin_permittivity(fc), np.radians([60, 80, 100, 120, 140])
    for h1, h2 in ((0.01, 0.01), (0.02, 0.02), (0.01, 1.0)):
        S, P = np.array([0, 0, a + h1]), (a + h2) * np.stack([np.sin(t), 0 * t, np.cos(t)], 1)
        exact = dB(np.linalg.norm(sphere_dipole(a, fc, S, P, (0, 0, 1), eps), axis=1))
        model = dB(np.linalg.norm(field(rt.trace(S + UP, P + UP, fc), np.array([0, 0, 1.0])), axis=1))
        assert np.sqrt(np.mean((model - exact) ** 2)) < 1.0
        assert np.abs(model - exact).max() < 1.8


@pytest.mark.parametrize("name, parts, median, rms", [("chest", ("chest",), 1.3, 2.2), ("trunk", ("pelvis", "waist", "chest"), 2.3, 2.9)])
def test_antennas_on_a_trunk_against_the_exact_solver(name, parts, median, rms):
    scene = open_air()
    scene.add_body(metal_person(UP, names=parts))
    S, P, E, poles = (EXACT[f"{name}_{q}"] for q in ("S", "P", "E", "poles"))
    use = np.linalg.norm(P - S, axis=1) > 0.04
    paths = RayTracer(scene).trace(S + UP, P[use] + UP, 2.45e9)
    d = dB(np.linalg.norm(field(paths, poles[0].astype(float)), axis=1)) - dB(np.linalg.norm(E[use][..., 0], axis=1))
    assert np.median(np.abs(d)) < median and np.sqrt(np.mean(d ** 2)) < rms


@pytest.mark.parametrize("name, view, behind", [("forearm_2450", 1.9, 3.7), ("forearm_5800", 1.1, 2.9), ("forearm_shank", 2.1, 8.0)])
def test_antennas_on_arms_and_legs_against_the_exact_solver(name, view, behind):
    fc = 5.8e9 if name.endswith("5800") else 2.45e9
    limbs, S, P, E, poles = (EXACT[f"{name}_{q}"] for q in ("limbs", "S", "P", "E", "poles"))
    still = [movers.Part(f"limb {i}", movers.Ellipsoid(2 * half.astype(float), material=None),
                         lambda t, c=c: (np.repeat(np.eye(3)[None], len(t), 0), np.repeat(c[None], len(t), 0))) for i, (half, c) in enumerate(limbs)]
    scene = open_air()
    scene.add_body(movers.Mover("limbs", still, position=UP))
    sees = bodies._in_front(bodies.Body(movers.Mover("limbs", still, position=0 * UP)).parts(), S.astype(float), P.astype(float))
    d = dB(np.linalg.norm(field(RayTracer(scene).trace(S + UP, P + UP, fc), poles[0].astype(float)), axis=1)) - dB(np.linalg.norm(E[..., 0], axis=1))
    assert 20 < sees.sum() < len(P) - 20
    for on, limit in ((sees, view), (~sees, behind)):
        assert np.sqrt(np.mean(d[on] ** 2)) < limit


def test_metal_next_to_an_antenna_is_a_mirror():
    # a ball of 40 m is as good as flat: the field is that of the dipole and its image
    fc, h, top = 2.45e9, 0.01, np.array([0, 0, 45.0])
    k, scene = 2 * np.pi * fc / SPEED_OF_LIGHT, open_air()
    scene.add_body(movers.mover(movers.Ellipsoid((80.0,) * 3, material=None), position=UP))
    a = np.radians([20, 45, 70])
    P = np.stack([np.sin(a), 0 * a, np.cos(a)], 1) * 1.5
    paths = RayTracer(scene).trace(top + [0, 0, h], top + P, fc)
    for p, sign in ((np.array([0, 0, 1.0]), 1), (np.array([0, 1.0, 0]), -1)):
        exact = 0
        for z, much in ((h, 1), (-h, sign)):
            r = P - [0, 0, z]
            R = np.linalg.norm(r, axis=1)[:, None]
            exact = exact + much * (p - np.sum(r * p, 1)[:, None] * r / R ** 2) * np.exp(-1j * k * R) / R
        model = field(paths, p)
        assert np.abs(model - exact).max() < 0.06 * np.abs(exact).max(), sign
    assert set(np.unique(paths.kind[paths.valid])) == {0, 1}                  # the straight wave and the mirrored one


def test_no_step_at_the_horizon_of_the_skin():
    a, t = 0.15, np.radians(np.arange(20, 130, 0.5))
    scene = open_air()
    scene.add_body(movers.mover(movers.Ellipsoid((2 * a,) * 3, material="skin"), position=UP))
    for h1, h2 in ((0.01, 0.01), (0.02, 0.3)):
        P = (a + h2) * np.stack([np.sin(t), 0 * t, np.cos(t)], 1)
        level = dB(np.linalg.norm(field(RayTracer(scene).trace(UP + [0, 0, a + h1], P + UP, 5.8e9), np.array([0, 0, 1.0])), axis=1))
        assert np.abs(np.diff(level)).max() < 0.7


# --------------------------------------------------------------------------- #
# antennas that people wear and hold
# --------------------------------------------------------------------------- #
def height_over(body, x):
    gaps = []
    for s, R, c in body.parts():
        g, dg, _ = s.gauge(((x - c) @ R)[None], True)
        gaps.append((g[0] - 1) / np.linalg.norm(dg[0]))
    return min(gaps)


PLACES = ["chest", "back", "belly", "lower back", "forehead", "top of the head"] + [
    f"{side} {q}" for side in ("left", "right") for q in ("ear", "shoulder", "upper arm", "wrist", "hip", "pocket", "thigh", "knee", "ankle", "foot")]


def test_every_place_on_a_walking_body():
    scene = Scene()
    anna = scene.add_person("anna", position=(3, 1), heading=40, speed=1.4, height=1.7)
    scene.step(0.37)
    ahead = np.array([np.cos(np.radians(40)), np.sin(np.radians(40)), 0])
    for place in PLACES:
        for axis in ("up", "out", "across"):
            w = anna.wear(place, height=0.015, axis=axis)
            Q = w.orientation
            np.testing.assert_allclose(Q @ Q.T, np.eye(3), atol=1e-9)
            assert np.linalg.det(Q) == pytest.approx(1)
            out = Q[:, 2] if axis == "out" else Q[:, 0]
            if "wrist" not in place and "shoulder" not in place and "arm" not in place:     # there the trunk can be closer
                assert height_over(anna, w.position) == pytest.approx(0.015, abs=2e-3)
                assert height_over(anna, w.position + 0.01 * out) > 0.02
        # it moves with the person
        x = [w.at(anna.time + q) for q in (-1e-3, 1e-3)]
        np.testing.assert_allclose(w.velocity, (x[1] - x[0]) / 2e-3, atol=0.02)
        assert -1.5 < w.velocity @ ahead < 6
    left, right = (anna.wear(f"{s} hip").position for s in ("left", "right"))
    assert (left - right) @ np.cross([0, 0, 1], ahead) > 0.25
    assert np.asarray(anna.wear("belly")).shape == (3,)
    assert anna.wear("chest", toward=(0, 1, 0), along=0.5).position[2] > anna.wear("belly").position[2]
    for bad in (dict(place="tail"), dict(axis="sideways"), dict(height=0.0)):
        with pytest.raises(ValueError):
            anna.wear(**bad)


def test_two_places_on_the_trunk_keep_their_distance():
    anna = Scene().add_person("anna", speed=1.4)
    a, b = anna.wear("chest"), anna.wear("back")
    d = [np.linalg.norm(a.at(t) - b.at(t)) for t in np.linspace(0, 1, 12)]
    assert np.ptp(d) < 1e-9
    w = anna.wear("left wrist")
    assert np.ptp([np.linalg.norm(w.at(t) - a.at(t)) for t in np.linspace(0, 1, 12)]) > 0.05


@pytest.mark.parametrize("side, sign", [("left", 1), ("right", -1)])
def test_phone_in_the_hand(side, sign):
    ben = Scene().add_person("ben", speed=1.0, height=1.8)
    length = [tuple(p.shape.semi) for p in ben.mover.parts]
    phone = ben.hold("browse", side)
    x, Q = phone.position, phone.orientation
    head, chest = (next(c for (s, R, c), p in zip(ben.parts(), ben.mover.parts) if p.name == n) for n in ("head", "chest"))
    assert 0.2 < x[0] - chest[0] < 0.5 and 1.0 < x[2] < 1.5
    assert Q[:, 0] @ (x - head) > 0                                          # the back looks away from the eyes
    fore = ben.mover.parts[[p.name for p in ben.mover.parts].index(f"{side} forearm")]
    R, c = (q[0] for q in fore.pose(np.array([0.0])))
    tip = c + R @ [0, 0, -fore.shape.semi[2]], c + R @ [0, 0, fore.shape.semi[2]]
    assert min(np.linalg.norm(q - x) for q in tip) < 0.2                      # the hand is at the phone
    assert [tuple(p.shape.semi) for p in ben.mover.parts] == length
    other = Scene().add_person("eva", speed=1.0, height=1.8)
    call = other.hold("call", side)
    ear = other.wear(f"{side} ear").position
    assert np.linalg.norm(call.position - ear) < 0.1 and sign * call.position[1] > 0.05
    t = np.linspace(0, 1, 9)
    assert np.ptp(call.pose(t)[1][:, 0]) == pytest.approx(1.0, abs=0.05)      # walks along
    with pytest.raises(ValueError):
        ben.hold("juggle")
    with pytest.raises(ValueError):
        Scene().add_body(movers.car()).hold()


# --------------------------------------------------------------------------- #
# in the ray tracer
# --------------------------------------------------------------------------- #
def test_a_person_between_two_antennas():
    fc, tx, rx = 28e9, np.array([0, 0, 1.2]), np.array([[4.0, 0, 1.2], [4.0, 3.5, 1.2]])
    alone = RayTracer(open_air()).trace(tx, rx, fc)
    scene = open_air()
    anna = scene.add_person("anna", position=(2, 0.05), heading=90)
    rt = RayTracer(scene)
    p = rt.trace(tx, rx, fc)
    loss = gain_db(alone) - gain_db(p)
    assert 15 < loss[0] < 45
    assert abs(loss[1]) < 0.7
    assert np.all(p.kind[0, p.valid[0]] == 9)                                # bent around her, no straight path
    off = (p.kind[1] == 1) & p.valid[1]
    assert off.sum() >= 2                                                    # reflected off chest, arms and legs
    assert np.all(anna.holds(p.points[1, off, 0]))
    scene.remove("anna")
    np.testing.assert_allclose(gain_db(rt.trace(tx, rx, fc)), gain_db(alone))
    # aside she only adds a few weak echoes
    scene.add_person("far away", position=(2, 9))
    assert np.abs(gain_db(rt.trace(tx, rx, fc)) - gain_db(alone)).max() < 0.3


def test_single_rays_sum_up_to_the_whole_field():
    tx, rx = np.array([0, 0, 1.3]), np.array([[4, y, z] for y in (0, 0.3, 0.9) for z in (0.9, 1.5)])
    scene = open_air()
    b = scene.add_person("anna", position=(2, 0.1), heading=30, roughness_m=0.0)
    fc = 5.8e9
    whole = bodies.factor(b, tx, rx, fc, "V")
    u = (rx - tx) / np.linalg.norm(rx - tx, axis=1)[:, None]
    for n in (2, 6, 20):
        p = RayTracer(scene, body_rays=n).trace(tx, rx, fc)
        k, got = 2 * np.pi * fc / SPEED_OF_LIGHT, []
        for i in range(len(rx)):
            e0 = bodies._basis(u[i:i + 1])[0, :, 0]
            R, E = np.linalg.norm(rx[i] - tx), 0
            for j in np.nonzero(p.valid[i])[0]:
                sent = bodies._turn(u[i:i + 1], p.dod[i, j][None])[0] @ e0
                a = p.a[i, j] @ (bodies._basis(p.dod[i, j][None])[0].T @ sent)
                E = E + bodies._basis(p.doa[i, j][None])[0] @ a * np.exp(-1j * k * (p.delay[i, j] * SPEED_OF_LIGHT - R))
            got.append(e0 @ E * 4 * np.pi * R * fc / SPEED_OF_LIGHT)
        np.testing.assert_allclose(got, whole, atol=0.02)


def room():
    s = Scene()
    for x0, y0, x1, y1 in ((0, -0.2, 8, 0), (0, 6, 8, 6.2), (-0.2, 0, 0, 6), (8, 0, 8.2, 6)):
        s.add_building([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 3, material="itu-plasterboard")
    return s


@pytest.mark.parametrize("fc", [3.5e9, 28e9])
def test_both_directions_of_a_link_are_equal(fc):
    s = room()
    s.add_person("a", (3, 2.8), heading=20)
    s.add_person("b", (5, 3.4), heading=130)
    rt = RayTracer(s, max_depth=1)
    a, b = np.array([1, 3, 2.2]), np.array([7, 3, 1.2])
    p, q = rt.trace(a, b, fc), rt.trace(b, a, fc)

    def whole(p):
        j = p.valid[0]
        return np.einsum("nij,njk,nlk,n->il", bodies._basis(p.doa[0, j]), p.a[0, j], bodies._basis(p.dod[0, j]),
                         np.exp(-2j * np.pi * fc * p.delay[0, j]))
    X, Y = whole(p), whole(q).T
    assert np.abs(X - Y).max() < 0.06 * np.abs(X).max()


def test_doppler_shifts_of_a_walking_person():
    s = open_air()
    s.add_person("a", (4, 1.8), heading=80, speed=1.2)
    rt, fc, dt = RayTracer(s, max_depth=1), 28e9, 1e-4
    p, q = rt.trace_series((1, 0, 1.4), (7, 0, 1.2), fc, [0.5, 0.5 + dt])
    seen = 0
    for i in np.nonzero(p.valid[0] & (p.kind[0] == 1))[0]:
        far = np.linalg.norm(q.points[0, :, 0] - p.points[0, i, 0], axis=1)
        j = np.nanargmin(np.where(q.valid[0] & (q.kind[0] == 1), far, np.nan))
        assert p.doppler[0, i] == pytest.approx(-(q.delay[0, j] - p.delay[0, i]) / dt * fc, abs=2.0)
        seen += abs(p.doppler[0, i]) > 5
    assert seen >= 2


def test_worn_antennas_take_their_motion_and_turn_along():
    s = open_air()
    anna = s.add_person("anna", (0, 0), heading=90, speed=1.4)
    rt = RayTracer(s, max_depth=0)
    chest, belly = anna.wear("chest", axis="out"), anna.wear("belly", axis="out")
    for p in rt.trace_series(chest, belly, 2.45e9, [0.1, 0.4]):               # on the same trunk nothing moves, only the arms beside it
        k = np.argmax(np.where(p.valid[0], np.abs(p.a[0]).max((1, 2)), 0))
        assert abs(p.doppler[0, k]) < 0.05 and np.abs(p.doppler[p.valid]).max() < 2
    p = rt.trace(chest, (0, 50, 1.3), 2.45e9)                                 # she walks towards the receiver
    k = np.argmax(np.where(p.valid[0], np.abs(p.a[0]).max((1, 2)), 0))
    assert p.doppler[0, k] == pytest.approx(chest.velocity @ p.dod[0, k] / (SPEED_OF_LIGHT / 2.45e9), rel=1e-6)
    np.testing.assert_allclose(p.tx_axes, chest.orientation)
    assert p.rx_axes is None
    # a patch on the chest looks ahead, one on the back does not
    patch = pg.AntennaArray()
    front, back = (np.abs(rt.trace(anna.wear(q), (0, 50, 1.3), 28e9).to_channel(tx_array=patch)[0].coeff.sum()) for q in ("chest", "back"))
    assert front > 18 * back
    same = rt.trace(chest.position, (0, 50, 1.3), 2.45e9)
    np.testing.assert_allclose(same.to_channel(tx_array=patch, tx_orientation=chest.orientation)[0].coeff, p.to_channel(tx_array=patch)[0].coeff)
    # a list of worn and fixed antennas
    p = rt.trace((0, 5, 2), [chest, (1, 1, 1), belly], 2.45e9)
    np.testing.assert_allclose(p.rx, [chest.position, (1, 1, 1), belly.position])
    assert len(p.rx_axes) == 3
    assert len(rt.trace_many([(0, 5, 2), chest], belly, 2.45e9)) == 2


def test_no_jumps_between_worn_antennas():
    # from the chest and the belt to the ear, over the shoulder and past the neck: the body turns slowly, thus the field changes slowly
    scene, up = open_air(), pg.AntennaArray(element="dipole")
    anna = scene.add_person("anna", position=(0, 0), speed=1.3, height=1.75)
    ear, times = anna.wear("right ear", axis="out"), np.arange(0, 1.1, 0.03)
    for place, largest in (("chest", 2.0), ("belly", 3.5)):
        series = RayTracer(scene, max_depth=0).trace_series(anna.wear(place, axis="out"), ear, 2.45e9, times)
        level = dB(np.array([p.to_channel(up, up)[0].coeff.sum() for p in series]))
        assert np.abs(np.diff(level)).max() < largest and -80 < level.min() < level.max() < -40


def test_series_moves_worn_antennas():
    s = open_air()
    anna = s.add_person("anna", (0, 0), speed=1.4)
    watch, belt = anna.wear("left wrist", axis="out"), anna.wear("lower back", axis="out")
    times = np.arange(0, 1.0, 0.125)
    series = RayTracer(s, max_depth=0).trace_series(watch, belt, 2.45e9, times)
    np.testing.assert_allclose([p.tx for p in series], [watch.at(t) for t in times])
    level = np.array([gain_db(p)[0] for p in series])
    assert -75 < level.min() < level.max() < -25 and np.ptp(level) > 5        # the arm swings
    assert anna.time == 0


def test_whole_band_with_worn_antennas():
    s = open_air()
    anna = s.add_person("anna", (2, 0.1), heading=90)
    ends = [anna.hold("browse"), anna.wear("left wrist"), (4, 0, 1.2)]
    rt = RayTracer(s, max_depth=0)
    band = rt.trace_band((0, 0, 1.5), ends, (5.75e9, 5.85e9))
    f = 5.81e9
    want = np.array([c.coeff.sum() for c in rt.trace((0, 0, 1.5), ends, f).to_channel()])
    np.testing.assert_allclose(band.response([f])[:, 0, 0, 0], want, atol=0.02 * np.abs(want).max())
    assert band.rx_axes is not None


def test_an_arm_that_swings_over_an_antenna_does_not_hide_it():
    s = open_air()
    anna = s.add_person("anna", speed=1.4, height=1.7)
    hip, belly = anna.wear("right hip", height=0.015, axis="out"), anna.wear("belly", axis="out")
    times = np.linspace(0, 1.1, 45)
    inside = np.array([height_over(type(anna)(anna.mover, time=t), hip.at(t)) for t in times]) < 0
    assert 0 < inside.sum() < 8
    level = np.array([gain_db(p)[0] for p in RayTracer(s, max_depth=0).trace_series(hip, belly, 2.45e9, times)])
    assert np.abs(level[inside] - np.median(level)).max() < 4


def test_mirror_image_in_the_ground():
    # behind a person on the ground no wave comes from below the feet
    rx = np.c_[np.full(12, 4.0), np.zeros(12), np.linspace(0.3, 1.4, 12)]
    s = Scene(ground_material="itu-metal")
    empty = RayTracer(s).trace((0, 0, 0.8), rx, 2.45e9)
    s.add_person("anna", (2, 0), heading=0)
    p = RayTracer(s).trace((0, 0, 0.8), rx, 2.45e9)
    power = [10 * np.log10(np.mean(10 ** (gain_db(q) / 10))) for q in (empty, p)]
    assert 5 < power[0] - power[1] < 25
    assert np.nanmin(p.points[p.valid][..., 2]) > -0.02


def test_differentiable_tracer_warns():
    torch = pytest.importorskip("torch")
    assert torch
    s = Scene()
    s.add_person("anna")
    from propagon.difftrace import DiffTracer
    with pytest.warns(UserWarning, match="people"):
        DiffTracer(RayTracer(s), 3.5e9)


# --------------------------------------------------------------------------- #
# meshes and the viewer
# --------------------------------------------------------------------------- #
def test_one_closed_surface_around_a_person():
    m = movers.pedestrian(speed=1.4, height=1.8)
    parts = bodies.Body(m).parts(0.3)
    b = fw.fuse(m, 0.03, time=0.3)
    e = np.sort(np.concatenate([b.faces[:, [0, 1]], b.faces[:, [1, 2]], b.faces[:, [2, 0]]]), 1)
    assert np.all(np.unique(e, axis=0, return_counts=True)[1] == 2)
    T = b.triangles()
    volume = np.einsum("ti,ti->", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6
    lo, hi = b.vertices.min(0), b.vertices.max(0)
    x = np.random.default_rng(0).uniform(lo, hi, (200000, 3))
    inside = np.any([s.gauge((x - c) @ R) < 1 for s, R, c in parts], 0)
    assert volume == pytest.approx(inside.mean() * np.prod(hi - lo), rel=0.03)
    assert len(fw.fuse(m, 0.03, parts=["head"]).faces) < 0.2 * len(b.faces)
    with pytest.raises(ValueError):
        fw.fuse(m, 0.03, parts=["tail"])


def test_movers_draw_themselves():
    V, F = movers.pedestrian(speed=0).mesh(0.0)
    assert V[:, 2].min() == pytest.approx(0, abs=0.03) and 1.6 < V[:, 2].max() < 1.75 and F.max() == len(V) - 1
    for m in (movers.car(), movers.cyclist(), movers.multirotor()):
        V, F = m.mesh(0.1)
        assert len(F) > 100 and np.isfinite(V).all()


def test_viewer_shows_people():
    s = Scene()
    s.add_person("anna", (2, 1))
    s.add_body(movers.car(position=(8, 0, 0)), "car")
    shown = pg.viewer.scene_data(s)["meshes"]
    assert {"anna", "car"} <= {q["name"] for q in shown}


def test_benchmark_file_matches_the_texts():
    d = json.loads((Path(__file__).parent.parent / "docs" / "fullwave-people-benchmark.json").read_text())
    assert d["person"]["front_1200 V"]["rms_db"] < 2.6
    up = [v for k, v in d["person"].items() if k.endswith("dipole out of the skin")]
    assert len(up) == 6 and all(v["in view"]["rms_db"] < 2.8 and v["behind the body"]["rms_db"] < 7.4 for v in up)
    assert all(w["deepest_db"] < -28 and 180 < w["below_3_db_ms"] < 350 for w in d["walks"]["73 GHz"])
    assert d["walks"]["75 to 215 GHz, difference"]["1.75 m"]["rms_db"] < 5
