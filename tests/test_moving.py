"""2.6 moving scenes: scene objects, editing, Doppler and time series."""
import numpy as np
import pytest

import propagon as pg
from propagon import objects as O
from propagon.raytrace import RayTracer, path_doppler, wavelength

FC = 3.5e9
TX = np.array([-30.0, -8.0, 10.0])
RX = np.array([[30.0, 0.0, 1.5], [-30.0, 2.0, 1.5], [0.0, 6.0, 1.5], [5.0, -20.0, 1.5]])


def _match(a, b, i, k):
    """Path of ``b`` (receiver i) that continues path k of ``a``: same kind, nearest points."""
    same = (b.kind[i] == a.kind[i, k]) & b.valid[i]
    pa = np.nan_to_num(a.points[i, k], nan=0.0)
    pb = np.nan_to_num(b.points[i], nan=0.0)
    d = np.where(same, np.abs(b.delay[i] - a.delay[i, k]) * 3e8 + np.abs(pb - pa).sum((-1, -2)), np.inf)
    return int(np.argmin(d))


def _fd_check(sc, tx_v, rx_v, dt=1e-4, **kw):
    rt = RayTracer(sc, n_rays=4000, **kw)
    a, b = rt.trace_series(TX, RX, FC, [0.0, dt], tx_v, rx_v)
    objs = list(sc.objects.values())
    touch = path_doppler(a.tx, a.points, a.interactions, a.dod, a.doa, a.valid, a.fc, np.zeros(3),
                         np.zeros(3), objs)
    worst, n_obj = 0.0, 0
    for i in range(len(RX)):
        for k in np.nonzero(a.valid[i])[0]:
            j = _match(a, b, i, k)
            fd = -(b.delay[i, j] - a.delay[i, k]) / dt * FC
            worst = max(worst, abs(fd - a.doppler[i, k]))
            n_obj += abs(touch[i, k]) > 1e-9
    return worst, n_obj


def test_doppler_equals_retraced_delay_change():
    sc = pg.city_grid(2, 2, seed=1)
    sc.add_object(O.bus(position=(0, -3, 0), velocity=(10, 0, 0), angular_velocity=(0, 0, 0.3)))
    worst, n_obj = _fd_check(sc, np.array([1.0, 0, 0]), np.array([[0, -2, 0], [3, 0, 0], [0, 0, 0], [-1, 1, 0]]),
                             max_depth=2, mixed=True)
    assert n_obj >= 3                       # reflections and diffractions on the moving bus
    assert worst < 0.05                     # Hz, against max |f_D| of about 100 Hz


def test_doppler_tilted_rotating_mesh_and_scattering():
    sc = pg.city_grid(2, 2, seed=1)
    sc.add_object(O.box(6, 3, 2, position=(0, -3, 1), orientation=(20, 10, 5), velocity=(0, 5, 1),
                        angular_velocity=(0.2, 0, 0.1)))
    assert not sc.objects["box"].is_prism
    worst, n_obj = _fd_check(sc, np.zeros(3), np.zeros(3), max_depth=2)
    assert n_obj >= 1 and worst < 0.05
    worst, n_obj = _fd_check(pg.city_grid(2, 2, seed=1), np.zeros(3), np.zeros(3), max_depth=1)
    assert n_obj == 0 and worst < 1e-6      # nothing moves: no Doppler


def test_doppler_of_terminals_on_static_scene():
    sc = pg.city_grid(2, 2, seed=1)
    vt, vr = np.array([3.0, -1.0, 0.5]), np.array([-8.0, 2.0, 0.0])
    p = RayTracer(sc, max_depth=2, n_rays=4000).trace(TX, RX, FC, tx_velocity=vt, rx_velocity=vr)
    ref = (p.dod @ vt + p.doa @ vr) / wavelength(FC)
    assert np.allclose(np.where(p.valid, ref, 0), p.doppler)
    p0 = RayTracer(sc, max_depth=2, n_rays=4000).trace(TX, RX, FC)
    assert np.all(p0.doppler == 0)


def test_channel_over_time_matches_retracing():
    sc = pg.city_grid(2, 2, seed=1)
    sc.add_object(O.bus(position=(0, -3, 0), velocity=(10, 0, 0)))
    rt = RayTracer(sc, max_depth=2, n_rays=4000)
    ts = np.array([0, 2e-4, 1e-3, 3e-3])
    ser = rt.trace_series(TX, RX, FC, ts, None, np.array([5.0, 0, 0]))
    ch = ser[0].to_channel(times=ts)
    for i in range(len(RX)):
        ex = np.array([s.to_channel(rx_index=i)[0].coeff[0, 0, 0].sum() for s in ser])
        ap = ch[i].coeff[:, 0, 0].sum(-1)
        assert np.max(np.abs(ap - ex) / np.abs(ex)) < 2e-3
        assert ch[i].delays.shape == (len(ts), ch[i].coeff.shape[-1])
        assert np.allclose(ch[i].rx_positions[-1], RX[i] + ts[-1] * np.array([5.0, 0, 0]))
    # trace_series put the bus back
    assert np.allclose(sc.objects["bus"].position, [0, -3, 0])


def test_prism_object_equals_building():
    a = pg.city_grid(2, 2, seed=1)
    a.add_object(O.box(8, 4, 6, name="kiosk", position=(0, -3, 0), orientation=(30, 0, 0), material="concrete"))
    b = pg.city_grid(2, 2, seed=1)
    fp = a.objects["kiosk"].world_footprint()
    b.add_building(fp, height=6.0, material="concrete")
    kw = dict(max_depth=2, n_rays=4000, mixed=True)
    pa, pb = RayTracer(a, **kw).trace(TX, RX, FC), RayTracer(b, **kw).trace(TX, RX, FC)
    assert pa.valid.sum() == pb.valid.sum()
    assert np.allclose(np.sort(pa.delay[pa.valid]), np.sort(pb.delay[pb.valid]), atol=1e-15)
    assert np.allclose(pa.gain_db(), pb.gain_db(), atol=1e-9)


def test_editing_and_automatic_update():
    sc = pg.city_grid(2, 2, seed=1)
    rt = RayTracer(sc, max_depth=2, n_rays=4000)
    p0 = rt.trace(TX, RX, FC)
    v0 = sc.version
    car = sc.add_object(O.car(position=(0, -5, 0)))
    assert sc.version > v0 and sc.summary()["n_objects"] == 1
    p1 = rt.trace(TX, RX, FC)                     # the tracer picks up the edit
    assert p1.valid.sum() != p0.valid.sum() or not np.allclose(p1.gain_db(), p0.gain_db())
    car.position = (0, 30, 0)                     # moving it changes the scene too
    assert rt.trace(TX, RX, FC).valid.sum() >= 0 and rt._scene_version == sc.version
    sc.remove("car")
    p2 = rt.trace(TX, RX, FC)
    assert np.allclose(p2.gain_db(), p0.gain_db()) and p2.valid.sum() == p0.valid.sum()
    with pytest.raises(ValueError):
        sc.add_object(O.car(name="block 0,0"))     # names are unique
    # materials and buildings
    sc.set_material("block 0,0", "metal")
    ref = pg.city_grid(2, 2, seed=1)
    ref.set_material(0, "metal")
    assert np.allclose(rt.trace(TX, RX, FC).gain_db(), RayTracer(ref, max_depth=2, n_rays=4000).trace(TX, RX, FC).gain_db())
    sc.remove(3)
    assert sc.n_buildings == 3
    sc.edit(add=[O.van(position=(0, -5, 0))], remove=["block 0,0"])
    assert sc.n_buildings == 2 and "van" in sc.objects
    built = pg.Scene()
    for b in sc.buildings:
        built.add_building(b.footprint, b.height, material=b.material)
    built.add_object(O.van(position=(0, -5, 0)))
    assert np.allclose(rt.trace(TX, RX, FC).gain_db(), RayTracer(built, max_depth=2, n_rays=4000).trace(TX, RX, FC).gain_db())


def test_step_moves_and_turns_objects():
    sc = pg.Scene()
    c = sc.add_object(O.car(position=(0, 0, 0), velocity=(10, 0, 0), angular_velocity=(0, 0, np.pi / 2)))
    sc.step(1.0)
    assert np.allclose(c.orientation, [90, 0, 0])
    assert np.allclose(c.velocity, [0, 10, 0], atol=1e-12)     # the velocity turns with the car
    assert np.allclose(c.position, [20 / np.pi, 20 / np.pi, 0], atol=1e-12)   # quarter circle, radius 20/pi
    w = c.world_triangles()
    assert np.allclose(np.ptp(w[..., 0]), 1.8) and np.allclose(np.ptp(w[..., 1]), 4.5)
    v = c.point_velocity(c.position + [[1.0, 0.0, 0.0]])
    assert np.allclose(v, [[0, 10 + np.pi / 2, 0]])
    sc.step(1.0)
    assert np.allclose(c.position, [0, 40 / np.pi, 0], atol=1e-12) and np.allclose(c.orientation, [180, 0, 0])
