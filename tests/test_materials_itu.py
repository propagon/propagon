"""ITU-R P.2040-4 material library, slabs and layered walls."""
import numpy as np
import pytest

import propagon as pg
from propagon import materials as M
from propagon import raytrace as R


def test_itu_table_values_and_bands():
    lib = pg.itu_materials()
    assert {"itu-glass", "itu-ceiling-board", "itu-chipboard", "itu-plywood", "itu-marble",
            "itu-vinyl-tile", "itu-carpet-tile", "itu-asphalt-concrete", "itu-metal"} <= set(lib)
    g = pg.get_material("itu-glass")
    # P.2040-4 Table 3: Glass 6.31 / 0.0036 f^1.3394 (0.1-100 GHz), 5.79 / 0.0004 f^1.658 (220-450 GHz)
    assert g.relative_permittivity(28e9) == 6.31
    assert g.conductivity(28e9) == pytest.approx(0.0036 * 28 ** 1.3394)
    assert g.relative_permittivity(300e9) == 5.79                # 220-450 centred closer than 100-400
    assert g.relative_permittivity(150e9) == 6.5767              # only 100-400 contains 150 GHz
    c = pg.get_material("itu-concrete")
    assert (c.a, c.c, c.d) == (5.24, 0.0462, 0.7822) and c.relative_permittivity(200e9) == 5.17
    fb = pg.get_material("itu-floorboard")
    assert fb.conductivity(420e9) == pytest.approx(49.8726)
    with pytest.warns(UserWarning):
        pg.get_material("itu-marble").permittivity(500e9)
    # TR 38.901 classes unchanged
    assert pg.get_material("concrete").a == 5.31


def test_slab_limits_and_energy():
    fc = 28e9
    cos_i = np.array([1.0, 0.8, 0.5, 0.2])
    eps = pg.get_material("concrete").permittivity(fc)
    rte, rtm, _, _ = pg.slab_coefficients([(eps, 3.0)], fc, cos_i)     # thick lossy slab -> half space
    te, tm = R.fresnel_coefficients(eps, cos_i)
    assert np.allclose(rte, te, atol=1e-9) and np.allclose(rtm, tm, atol=1e-9)
    r1, r2, t1, t2 = pg.slab_coefficients([(4.0, 0.03)], 10e9, cos_i)   # lossless slab: |R|^2 + |T|^2 = 1
    assert np.allclose(np.abs(r1) ** 2 + np.abs(t1) ** 2, 1) and np.allclose(np.abs(r2) ** 2 + np.abs(t2) ** 2, 1)
    # half-wave slab is transparent at normal incidence
    f = 10e9
    d = 299792458.0 / f / 2 / 2.0                                         # eps = 4 -> n = 2
    r, _, t, _ = pg.slab_coefficients([(4.0, d)], f, np.array([1.0]))
    assert abs(r[0]) < 1e-9 and abs(t[0]) == pytest.approx(1.0)
    # metal is opaque without overflow
    assert pg.get_material("metal").transmission_loss_db(3e9) > 100


def test_layered_double_glazing():
    dg = pg.layered_material("double-glazing-test", [("itu-glass", 0.006), ("vacuum", 0.012), ("itu-glass", 0.006)])
    single = pg.get_material("itu-glass")
    L2 = dg.transmission_loss_db(5e9)
    L1 = single.transmission_loss_db(5e9, thickness=0.006)
    assert L2 > L1 > 0
    r, _, t, _ = pg.slab_coefficients(dg, 5e9, np.array([1.0]))
    assert abs(r[0]) ** 2 + abs(t[0]) ** 2 <= 1 + 1e-12


def test_ray_tracer_slab_walls():
    sc = pg.Scene(origin=(0, 0))
    m = pg.register_material(M.Material("thin-glass", 6.31, 0.0, 0.0036, 1.3394, (0.1, 100.0), thickness=0.01))
    sc.add_building(np.array([[-50, 30], [50, 30], [50, 30.5], [-50, 30.5]]), height=30, material=m)
    tx, rx = np.array([-10, 0, 10.0]), np.array([[10, 0, 10.0]])
    vals = []
    for f in (10e9, 12e9, 14e9, 16e9):
        hs = R.RayTracer(sc, max_depth=1, diffraction=False, ground=False).trace(tx, rx, f)
        sl = R.RayTracer(sc, max_depth=1, diffraction=False, ground=False, wall_model="slab").trace(tx, rx, f)
        i = np.nonzero(hs.kind[0] == R.KIND_REFLECTION)[0][0]
        vals.append(abs(sl.a[0, i, 0, 0]) / abs(hs.a[0, i, 0, 0]))
    vals = np.array(vals)
    assert vals.min() < 0.8 and vals.max() > 1.05        # thin wall: interference in the reflection
    with pytest.raises(ValueError):
        R.RayTracer(sc, wall_model="thin")
