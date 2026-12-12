"""v1.6: pattern-based arrays, generators, array operations and QDANT files."""
import numpy as np
import pytest

import propagon as pg
from propagon import arrayant as aa
from propagon.layout import Track


@pytest.mark.parametrize("kind,dbi", [("omni", 0.0), ("dipole", 1.76), ("half-wave-dipole", 2.15)])
def test_textbook_directivities(kind, dbi):
    assert abs(aa.generate(kind).directivity_dbi()[0] - dbi) < 0.02


def test_custom_and_macro_beamwidths():
    a = aa.generate("custom", hpbw_az_deg=60, hpbw_el_deg=30, rear_gain=0.01)
    bw = a.beamwidth()
    assert abs(bw["azimuth"] - 60) < 0.5 and abs(bw["elevation"] - 30) < 0.5
    assert abs(a.gain_dbi()[0] - a.directivity_dbi()[0]) < 0.05   # normalised
    m = aa.generate("3gpp-macro")
    bw = m.beamwidth()
    assert abs(bw["azimuth"] - 70) < 1 and abs(bw["elevation"] - 10) < 0.5
    assert abs(bw["pointing"][1] + 15) < 0.3      # 15 deg electrical downtilt


def test_pattern_array_matches_analytic_array_in_channel():
    rx = pg.Receiver(position=[150, 40, 1.5])
    for arr in (pg.AntennaArray(2, 2, "X", "3gpp", fc=3.5e9),
                pg.AntennaArray(4, 2, "X", "3gpp", fc=3.5e9, electrical_tilt=100)):
        pa = aa.from_array(arr, res_deg=0.5)
        c1 = pg.Simulation("UMa", fc=3.5e9, seed=1).run(pg.Transmitter([0, 0, 25], array=arr), rx).coeff
        c2 = pg.Simulation("UMa", fc=3.5e9, seed=1).run(pg.Transmitter([0, 0, 25], array=pa), rx).coeff
        assert c1.shape == c2.shape
        assert np.linalg.norm(c1 - c2) / np.linalg.norm(c1) < 1e-3


def test_3gpp_panels_and_tilt():
    a = aa.generate("3gpp-3d", M=8, N=1, fc=3.5e9, pol=4, tilt_deg=10)
    assert a.n_elements == 8 and a.n_ports == 1
    assert abs(a.combine().beamwidth()["pointing"][1] + 10) < 0.3
    x = aa.generate("3gpp-3d", M=2, N=2, fc=3.5e9, pol=6, tilt_deg=5)
    assert x.n_elements == 8 and x.n_ports == 4
    mp = aa.generate("3gpp-mmw", M=2, N=2, fc=28e9, pol=3, Mg=2, Ng=2, res_deg=5)
    assert mp.n_elements == 2 * 2 * 2 * 4
    lam = pg.wavelength(28e9)
    ys = np.unique(np.round(mp.positions[:, 1] / lam, 6))
    assert np.allclose(np.diff(ys), [0.5, 0.5, 0.5])      # dgH = N * 0.5 lambda


def test_circular_polarization_link():
    a = aa.generate("lhcp-rhcp-dipole", fc=3.5e9)
    tx = pg.Transmitter([0, 0, 10], array=a)
    rx = pg.Receiver(track=Track(np.array([[100.0, 0, 10]]), np.zeros(1), np.array([[180.0, 0, 0]])), array=a)
    h = pg.Simulation("Freespace", fc=3.5e9, seed=1).run(tx, rx).coeff[0].sum(-1)
    p = np.abs(h) ** 2
    assert p[0, 0] > 1e6 * p[0, 1] and p[1, 1] > 1e6 * p[1, 0]


def test_rotation_and_array_operations():
    p = aa.generate("patch")
    assert np.allclose(p.rotate(z_deg=90).beamwidth()["pointing"], (90, 0), atol=0.3)
    assert np.allclose(p.rotate(y_deg=-30).beamwidth()["pointing"], (0, 30), atol=0.3)
    x = aa.generate("xpol").rotate(x_deg=45, usage="polarization")
    ft, fp = x.field_local(np.pi / 2, 0.0)
    assert np.allclose(np.abs(ft), np.abs(fp), atol=1e-6)          # +/-45 deg slants
    u = aa.generate("ula4", fc=3.5e9)
    both = u.append(aa.generate("xpol"))
    assert both.n_elements == 6
    assert both.sub_array([0, 4]).n_elements == 2
    assert u.copy_element(0, 5).n_elements == 6
    r = u.set_grid(res_deg=5)
    assert r.e_theta.shape[1:] == (37, 73)


def test_qdant_roundtrip(tmp_path):
    m = aa.generate("3gpp-3d", M=2, N=2, fc=3.5e9, pol=6, tilt_deg=8, res_deg=5)
    c = aa.generate("lhcp-rhcp-dipole", res_deg=5)
    f = tmp_path / "a.qdant"
    pg.write_qdant(f, [m, c])
    arrs, layout = pg.read_qdant(f)
    assert layout == "1 2" and len(arrs) == 2
    r = arrs[0]
    assert r.fc == 3.5e9 and r.n_elements == 8 and r.n_ports == 4
    assert np.allclose(r.per_element().e_theta, m.per_element().e_theta, atol=1e-5)
    assert np.allclose(r.coupling, m.coupling, atol=1e-8)
    assert np.allclose(r.positions, m.positions)
    assert np.allclose(arrs[1].coupling, c.coupling, atol=1e-8)


def test_import_pattern_and_interpolation():
    el, az = np.deg2rad(np.arange(-90, 91, 2.0)), np.deg2rad(np.arange(-180, 180, 2.0))
    E, A = np.meshgrid(el, az, indexing="ij")
    fv = np.cos(E) * np.exp(1j * A)                      # phase rotates with azimuth
    imp = aa.import_pattern(fv, None, az, el, fc=3.5e9)
    t, p = np.deg2rad(80.0), np.deg2rad(31.0)
    for mode in ("linear", "slerp"):
        imp.interpolation = mode
        imp._ext = None
        ft, _ = imp.field_local(t, p)
        assert abs(ft[0] - np.cos(np.pi / 2 - t) * np.exp(1j * p)) < 2e-3
    # parabolic aperture: peak gain = (pi D / lambda)^2
    par = aa.generate("parabolic", radius_m=0.15, fc=20e9)
    lam = pg.wavelength(20e9)
    assert abs(par.gain_dbi()[0] - 10 * np.log10((np.pi * 0.3 / lam) ** 2)) < 0.01
