"""Ray-tracing scenes and results from and to other tools (3.2)."""
import shutil
import subprocess
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon import atlas, interop
from propagon.interop import base

FC = 3.5e9
TX = np.array([[-42, -42, 10.0], [40, -42, 12]])


@pytest.fixture(scope="module")
def city():
    sc = pg.city_grid(3, 3, seed=2)
    rng = np.random.default_rng(0)
    rx = np.c_[rng.uniform(-100, 100, (30, 2)), np.full(30, 1.5)]
    rx = rx[sc.inside(rx) < 0]
    s = atlas.trace_scenario("city", sc, {"bs": TX}, {"ue": rx}, FC, max_depth=2, mixed=True, wall_model="slab")
    return s, sc, [s.paths("bs", "ue", FC, j) for j in range(2)]


def links(q):
    l = q.links[0]
    return [q.paths(l["tx_set"], l["rx_set"], l["fc"], j) for j in range(len(q.device_set(l["tx_set"])))]


def same(old, new, tol=1e-4, polarization="vv"):
    r = interop.compare_paths(old, new, polarization=polarization)
    assert r["only_a"] == r["only_b"] == 0 and r["matched"] == sum(int(p.valid.sum()) for p in old)
    assert r["field_error"] < tol
    return r


def test_compare_paths(city):
    _, _, old = city
    same(old, old, 1e-12, "full")
    import copy
    new = copy.deepcopy(old)
    new[0].a = new[0].a * 2
    new[0].valid = new[0].valid.copy()
    i, j = np.argwhere(new[0].valid)[0]
    new[0].valid[i, j] = False
    r = interop.compare_paths(old, new)
    assert r["only_a"] == 1 and r["only_b"] == 0 and r["path_gain_diff_db"]["max"] == pytest.approx(6.0206, abs=1e-3)
    with pytest.raises(ValueError):
        interop.compare_paths(old, new[:1])


def test_split_transmissions():
    T = base.INTER_TRANSMISSION
    codes = np.array([[T, 1, T], [0, 0, 0], [2, 1, 0]])
    pts = np.arange(27.0).reshape(3, 3, 3)
    p, c, n = base.split_transmissions(pts, codes)
    assert c.tolist() == [[1, 0], [0, 0], [2, 1]] and n.tolist() == [2, 0, 0]
    assert np.array_equal(p[0, 0], pts[0, 1]) and np.isnan(p[0, 1]).all()


def test_carrier_phase_sign():
    d = np.linspace(1e-7, 9e-7, 7) * 1.0137
    los = np.ones(7, bool)
    for sign in (-1, 0, 1):
        g = -1e-4 * np.exp(sign * 2j * np.pi * FC * d)
        assert base.carrier_phase_sign(g, d, los, FC) == sign
    assert base.carrier_phase_sign(g[:2], d[:2], los[:2], FC) is None


def test_sionna_arrays_round_trip(city, tmp_path):
    s, sc, old = city
    arrays = interop.to_sionna(s)
    assert arrays["a"].shape[1:4] == (2, 2, 2) and set(np.unique(arrays["interactions"])) <= {0, 1, 2, 8}
    np.savez(tmp_path / "p.npz", **arrays)
    q = interop.load_sionna(tmp_path / "p.npz", scene=sc)
    same(old, links(q), 1e-12, "full")
    r = interop.regenerate(q, polarization="full")
    assert r["only_a"] == r["only_b"] == 0 and r["field_error"] < 1e-6


def test_sionna_two_polarizations_are_solved_and_one_warns(city):
    s, _, old = city
    d = interop.to_sionna(s)
    J = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    slanted = dict(d, a=np.einsum("ij,rjtkp,lk->ritlp", J, d["a"], J), jones_tx=J, jones_rx=J)
    same(old, links(interop.load_sionna(slanted)), 1e-12, "full")
    one = dict(d, a=d["a"][:, :1, :, :1], jones_tx=np.array([[1, 0]]), jones_rx=np.array([[1, 0]]))
    with pytest.warns(interop.InteropWarning, match="one polarization"):
        same(old, links(interop.load_sionna(one)), 1e-12)


def test_insite_round_trip_and_trace_again(city, tmp_path):
    s, _, old = city
    interop.save_insite(s, tmp_path, power_dbm=20.0)
    q = interop.load_insite(tmp_path, fc=FC)
    assert set(q.meta["import_report"]["phase"].values()) == {"total"}
    same(old, links(q))
    r = interop.regenerate(q)
    assert r["only_a"] == r["only_b"] == 0 and r["field_error"] < 1e-4


INSITE = """# one
# two
2
1 2
-60.0 1.0E-07 1.0E-08
1 0 -61.5 0.33356410E-07 90.0 180.0 90.0 0.0
Tx-Rx
0.0 0.0 10.0
10.0 0.0 10.0
2 2 -80.0 0.47172092E-07 90.0 135.0 90.0 45.0
Tx-T-R-Rx
0.0 0.0 10.0
2.5 2.5 10.0
5.0 5.0 10.0
10.0 0.0 10.0
2 0
"""


def test_insite_file_without_phases(tmp_path):
    (tmp_path / "p.paths.t001_01.r002.p2m").write_text(INSITE)
    with pytest.warns(interop.InteropWarning, match="no known position"):
        q = interop.load_insite(tmp_path, fc=1e9, scene=False, tx_power_dbm=0.0)
    p = links(q)[0]
    assert p.n_rx == 1 and p.valid.sum() == 2
    assert np.allclose(20 * np.log10(np.abs(p.a[0, :, 0, 0])), [-61.5, -80.0])
    assert p.transmissions.tolist() == [[0, 1]] and p.interactions[0, 1].tolist() == [1]
    assert np.allclose(p.dod[0, 1], [np.sqrt(0.5), np.sqrt(0.5), 0])
    with pytest.raises(FileNotFoundError):
        interop.load_insite(tmp_path / "nothing", fc=1e9)


def test_usd_round_trip(city, tmp_path):
    pytest.importorskip("pxr")
    _, sc, old = city
    f = interop.save_usd(sc, tmp_path / "s.usd")
    q = interop.load_usd(f)
    assert not q.import_report["unmatched"]
    rx = old[0].rx
    a, b = (pg.RayTracer(x, max_depth=2, wall_model="slab").trace(TX[0], rx, FC) for x in (sc, q))
    same([a], [b], 1e-6, "full")


def test_aodt_round_trip_and_trace_again(city, tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("pxr")
    s, _, old = city
    interop.save_aodt(s, tmp_path, power_w=20.0)
    q = interop.load_aodt(tmp_path, scene=tmp_path / "scene.usd")
    rep = q.meta["import_report"]
    assert (rep["polarization"], rep["radiated_power"], rep["meters_per_unit"]) == ("full", "removed", 0.01)
    same(old, links(q), 2e-4, "full")
    r = interop.regenerate(q, polarization="full")
    assert r["only_a"] == r["only_b"] == 0 and r["field_error"] < 2e-4


def aodt_tables(**over):
    """A line-of-sight path and one with a wall crossing and a reflection, in metres."""
    ray = dict(time_idx=0, ru_id=1, ue_id=7, ru_ant_el={"1": 0, "2": 0}, ue_ant_el={"1": 0, "2": 0})
    k = 2 * np.pi * 1e9 / 299792458.0
    r1, r2 = 10.0, 2 * np.hypot(5.0, 5.0)
    g = np.array([0.0238567, 0, 0, 0]) / r1 * np.exp(-1j * k * r1) * np.sqrt(2.0)
    h = np.array([0.01, 0, 0, 0]) / r2 * np.exp(-1j * k * r2) * np.sqrt(2.0)
    t = dict(raypaths=[
        dict(ray, interaction_types=["emission", "reception"], points=[(0, 0, 10), (10, 0, 10)], ampl_re=g.real, ampl_im=g.imag),
        dict(ray, interaction_types=[0, 5, 1, 4], points=[dict(x=0, y=0, z=10), dict(x=2.5, y=2.5, z=10), (5, 5, 10), (10, 0, 10)],
             ampl_re=h.real, ampl_im=h.imag)],
        cirs=[dict(time_idx=0, cir_delay=[r1 / 299792458.0, r2 / 299792458.0])],
        rus=[dict(ID=1, radiated_power=2.0, panel=[0])], ues=[dict(ID=7, panel=[0]), dict(ID=8, panel=[0])],
        panels=[dict(panel_id=0, antenna_pattern_indices=[0], reference_freq=1e9, dual_polarized=0,
                     antenna_roll_angle_first_polz=0.0, antenna_roll_angle_second_polz=0.0)],
        patterns=[dict(pattern_id=0, pattern_type=0)])
    return dict(t, **over)


def test_aodt_tables_of_the_catalog():
    with pytest.warns(interop.InteropWarning, match="1 moving terminals"):
        q = interop.load_aodt(aodt_tables())
    rep = q.meta["import_report"]
    assert rep["meters_per_unit"] == 1.0 and rep["radiated_power"] == "removed" and rep["polarization"] == "vertical only"
    p = links(q)[0]
    assert np.allclose(p.a[0, :, 0, 0], [0.00238567, 0.01 / np.hypot(10, 10)], rtol=1e-6)
    assert p.transmissions.tolist() == [[0, 1]] and p.interactions[0].tolist() == [[0], [1]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="time_idx 3"):
            interop.load_aodt(aodt_tables(), time=3)
        kept = interop.load_aodt(aodt_tables(), remove_power=False)
    assert np.abs(links(kept)[0].a[0, 0, 0, 0]) == pytest.approx(0.00238567 * np.sqrt(2), rel=1e-6)
    with pytest.warns(interop.InteropWarning, match="not isotropic"):
        interop.load_aodt(aodt_tables(patterns=[dict(pattern_id=0, pattern_type=4)]))


def test_matlab_round_trip_and_trace_again(city, tmp_path):
    pytest.importorskip("scipy")
    s, sc, old = city
    f = interop.save_matlab(s, tmp_path / "rays.mat")
    q = interop.load_matlab(f, scene=sc)
    assert q.meta["import_report"]["phase"] == {"3.5 GHz": "matlab"}
    same(old, links(q), 1e-6)
    r = interop.regenerate(q)
    assert r["only_a"] == r["only_b"] == 0 and r["field_error"] < 1e-6


def test_matlab_geographic_rays_with_free_space_phase():
    """Rays between sites given by latitude and longitude; the phase of a
    free-space ray is +2 pi d / lambda in MATLAB's convention."""
    from propagon.network import enu_to_geodetic
    ref = (41.88, -87.63, 0.0)
    tx, rx = np.array([[0, 0, 30.0]]), np.array([[100, 0, 2.0], [0, 80, 2], [-60, 5, 2]])
    d = np.linalg.norm(rx - tx, axis=1)
    v = rx - tx
    az, el = np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arcsin(v[:, 2] / d))

    def geo(p):
        return np.stack(enu_to_geodetic(p, ref), -1) if isinstance(enu_to_geodetic(p, ref), tuple) else enu_to_geodetic(p, ref)
    lam = 299792458.0 / FC
    q = interop.load_matlab(dict(
        format="propagon-matlab-rays-1", coordinates="geographic", tx=geo(tx).T, rx=geo(rx).T, frequency=np.full(3, FC),
        path_loss=20 * np.log10(4 * np.pi * d / lam), phase_shift=np.mod(2 * np.pi * d / lam, 2 * np.pi),
        delay=d / 299792458.0, aod=np.stack([az, el]), aoa=np.stack([az + 180, -el]), path_tx=[1, 1, 1], path_rx=[1, 2, 3],
        types=np.zeros((1, 3)), points=np.full((3, 1, 3), np.nan)), origin=ref)
    p = links(q)[0]
    assert np.allclose(p.rx, rx, atol=1e-3)
    assert np.allclose(p.a[:, 0, 0, 0], lam / (4 * np.pi * d), rtol=1e-3, atol=0)
    assert np.allclose(p.doa[:, 0], -v / d[:, None], atol=1e-6)


FAKE_RAY = """function r = Ray(varargin)
r = struct('CoordinateSystem', 'Cartesian', 'LineOfSight', true, 'Interactions', []);
for i = 1:2:numel(varargin), r.(varargin{i}) = varargin{i+1}; end
if strcmp(r.PathSpecification, 'Locations')
  p = r.TransmitterLocation;
  if ~r.LineOfSight, p = [p, [r.Interactions.Location]]; end
  v = diff([p, r.ReceiverLocation], 1, 2);
  a = v(:, 1);  b = -v(:, end);
  r.PropagationDelay = sum(sqrt(sum(v.^2, 1))) / 299792458;
  r.AngleOfDeparture = [atan2(a(2), a(1)); asin(a(3) / norm(a))] * 180 / pi;
  r.AngleOfArrival = [atan2(b(2), b(1)); asin(b(3) / norm(b))] * 180 / pi;
end
end
"""


@pytest.mark.skipif(shutil.which("octave") is None, reason="needs GNU Octave")
def test_matlab_functions_run_in_octave(city, tmp_path):
    """Both .m functions, with a stand-in for comm.Ray."""
    pytest.importorskip("scipy")
    s, sc, old = city
    interop.save_matlab(s, tmp_path / "a.mat")
    assert len(interop.matlab_tools(tmp_path)) == 6
    (tmp_path / "+comm").mkdir()
    (tmp_path / "+comm" / "Ray.m").write_text(FAKE_RAY)
    (tmp_path / "go.m").write_text("[r, d] = propagon_import_rays('a.mat');\npropagon_export_rays('b.mat', r, d.tx, d.rx);\n")
    subprocess.run(["octave", "--no-gui", "--quiet", "go.m"], cwd=tmp_path, check=True, timeout=120)
    same(old, links(interop.load_matlab(tmp_path / "b.mat", scene=sc)), 1e-6)


def test_load_finds_the_ray_tracer(city, tmp_path):
    s, sc, old = city
    s.save(tmp_path / "s.pgs")
    np.savez(tmp_path / "sionna.npz", **interop.to_sionna(s))
    interop.save_insite(s, tmp_path / "insite")
    files = [("propagon", tmp_path / "s.pgs", {}), ("sionna", tmp_path / "sionna.npz", dict(scene=sc)),
             ("sionna", interop.to_sionna(s), {}), ("insite", tmp_path / "insite", dict(fc=FC)),
             ("insite", next((tmp_path / "insite").glob("*.paths.*.p2m")), dict(fc=FC))]
    try:
        import scipy  # noqa: F401
        files.append(("matlab", interop.save_matlab(s, tmp_path / "rays.mat"), {}))
    except ImportError:
        pass
    try:
        import pyarrow  # noqa: F401
        interop.save_aodt(s, tmp_path / "aodt")
        files += [("aodt", tmp_path / "aodt", {}), ("aodt", tmp_path / "aodt" / "raypaths.parquet", {})]
    except ImportError:
        pass
    for tool, source, kw in files:
        assert interop.detect(source) == tool
        same(old, links(interop.load(source, **kw)), 2e-4)
    (tmp_path / "empty").mkdir()
    for unknown in (tmp_path / "empty", {}, 3):
        with pytest.raises(ValueError, match="cannot tell"):
            interop.load(unknown)
    with pytest.raises(FileNotFoundError):
        interop.load(tmp_path / "missing")


def test_matlab_rays_carry_the_wall_materials(tmp_path):
    sio = pytest.importorskip("scipy.io")
    scene = pg.city_grid(3, 3, seed=2, material="itu-glass")
    sc = atlas.trace_scenario("glass", scene, {"bs": np.array([[-42, -42, 10.0]])}, {"ue": np.array([[40, -40, 1.5]])}, 3.5e9,
                              max_depth=1, diffraction=False)
    d = sio.loadmat(interop.save_matlab(sc, tmp_path / "r.mat"))
    names = [str(np.ravel(n)[0]) for n in d["material_names"].ravel()]
    ground = np.abs(d["points"][2, 0]) < 1e-9
    assert {names[int(k) - 1] for k in d["materials"][0, ground]} == {"loam"}
    assert {names[int(k) - 1] for k in d["materials"][0, ~ground & (d["types"][0] == 1)]} == {"glass"}
