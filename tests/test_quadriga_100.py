"""2.19: MATLAB channel files, plots, probe antenna, embedded antennas, multi-carrier
simulations, building-loss options and the remaining QuaDRiGa-parity helpers."""
import csv

import numpy as np
import pytest

import propagon as pg
from propagon import analysis, matfile, metrics, plotting


def _channel(T=5, **kw):
    rx = pg.Receiver(track=pg.Track.linear(start=[60.0, 30.0, 1.5], heading=0.0, distance=0.1 * (T - 1), spacing=0.1),
                     array=pg.AntennaArray(2, 1, "X"))
    return pg.Simulation("UMa", seed=1, **kw).run(pg.Transmitter([0, 0, 25.0], array=pg.AntennaArray(1, 3, "V")), rx)


# --- MAT files ------------------------------------------------------------------------------
@pytest.mark.parametrize("compress", [False, True])
def test_mat_round_trip(tmp_path, compress):
    p = tmp_path / "a.mat"
    data = dict(a=np.arange(6).reshape(2, 3), z=np.random.randn(2, 3, 4) * 1j, f=np.float32([1, 2]),
                b=np.array([True, False]), s="grüße", e="", st=dict(x=1.5, c=[1, "q"]))
    matfile.savemat(p, data, compress)
    r = matfile.loadmat(p)
    assert np.array_equal(r["a"], data["a"]) and np.array_equal(r["z"], data["z"])
    assert r["f"].dtype == np.float32 and r["b"].dtype == bool and r["s"] == "grüße" and r["e"] == ""
    assert r["st"]["x"].item() == 1.5 and r["st"]["c"][1] == "q"
    assert list(matfile.loadmat(p, "a")) == ["a"]
    with pytest.raises(ValueError):
        matfile.savemat(p, {"1x": 1})


@pytest.mark.parametrize("compress", [False, True])
def test_mat_files_agree_with_scipy(tmp_path, compress):
    sio = pytest.importorskip("scipy.io")
    p = tmp_path / "a.mat"
    z = np.random.randn(3, 2) + 1j
    matfile.savemat(p, dict(z=z, s="abc", st=dict(x=2)), compress)
    r = sio.loadmat(p)
    assert np.array_equal(r["z"], z) and r["s"][0] == "abc" and r["st"]["x"][0, 0].item() == 2
    sio.savemat(p, dict(z=z, s="abc", st=dict(x=2)), do_compression=compress)
    r = matfile.loadmat(p)
    assert np.array_equal(r["z"], z) and r["s"] == "abc" and r["st"]["x"].item() == 2


@pytest.mark.parametrize("element_delays", [False, True])
def test_channel_files_partial_load(tmp_path, element_delays):
    ch = _channel(element_delays=element_delays)
    p = tmp_path / "c.mat"
    pg.save_channels(p, [[ch, ch], [None, ch]])
    assert matfile.channel_dims(p) == {k: (4, 3, ch.n_paths, 5) for k in ((1, 1), (1, 2), (2, 2))}
    full = pg.load_channels(p)[(2, 2)]
    assert np.array_equal(full.coeff, ch.coeff) and np.array_equal(full.delays, ch.delays)
    assert full.lsp == pytest.approx(ch.lsp) and full.state == ch.state
    assert np.array_equal(full.rx_positions, ch.rx_positions) and np.array_equal(full.tx_position, ch.tx_position)
    part = pg.load_channels(p, rows=1, columns=2, rx=[1, 3], tx=0, snapshots=slice(1, 3))
    assert list(part) == [(1, 2)]
    c = part[(1, 2)]
    assert np.array_equal(c.coeff, ch.coeff[1:3][:, [1, 3]][:, :, [0]]) and c.times.shape == (2,)
    if element_delays:
        assert np.array_equal(c.element_delays, ch.element_delays[1:3][:, [1, 3]][:, :, [0]])
    par = pg.load_channels(p, rows=2, params_only=True)[(2, 2)]
    assert "coeff" not in par and par["fc"] == ch.fc and par["lsp"]["DS"] == pytest.approx(ch.lsp["DS"])


def test_single_snapshot_channel_file(tmp_path):
    ch = pg.Simulation("UMa", seed=1).run(pg.Transmitter([0, 0, 25.0]), pg.Receiver(position=[60, 30, 1.5]))
    pg.save_channels(tmp_path / "c.mat", ch)
    r = pg.load_channels(tmp_path / "c.mat")[(1, 1)]
    assert np.array_equal(r.coeff, ch.coeff) and np.array_equal(r.delays, ch.delays)


# --- carriers, buildings, layouts --------------------------------------------------------------
def test_several_carriers_in_one_simulation():
    tx, rx = pg.Transmitter([0, 0, 25.0]), pg.Receiver(position=[100, 50, 1.5])
    a = pg.Simulation("UMa", fc=[2e9, 3.5e9], seed=1).run(tx, rx)
    b = pg.Simulation("UMa", fc=2e9, seed=1).run_multifrequency(tx, rx, [2e9, 3.5e9])
    assert [c.fc for c in a] == [2e9, 3.5e9]
    assert all(np.array_equal(x.coeff, y.coeff) for x, y in zip(a, b))
    lay = pg.Layout(tx=[tx], rx=[rx], fc=[2e9, 3.5e9])
    assert np.array_equal(lay.get_channels(seed=1)[(rx.name, tx.name)][1].coeff, a[1].coeff)


def test_building_type_is_spatially_consistent_and_shared():
    def loss(sim, x, bs, **kw):
        ls = sim.large_scale(pg.Transmitter([bs, 0, 25.0], name=f"b{bs}"),
                             pg.Receiver(position=[x, 40.0, 1.5], indoor=True, d2d_in=0.0, name=f"u{x}", **kw))
        return float(ls["loss_db"][0] - (ls["pathloss_db"][0] - ls["lsp"]["SF"]))
    s = pg.Simulation("UMa", fc=30e9, seed=2, o2i_low_loss=0.5, o2i_shared=True)
    assert loss(s, 100.0, 0.0) == pytest.approx(loss(s, 100.0, 300.0))           # same for both sites
    x = np.arange(150) * 400.0
    v = np.array([loss(s, a, 0.0) for a in x])
    near = np.array([loss(s, a + 1.0, 0.0) for a in x])
    high = 26.5                          # between the two wall models at 30 GHz
    assert 0.25 < np.mean(v > high) < 0.75
    assert np.mean((v > high) == (near > high)) > 0.85
    with pytest.raises(ValueError):
        pg.Simulation("UMa", o2i_low_loss=2.0)


def test_set_scenario_and_states():
    lay = pg.Layout.generate("hexagonal", n_sites=1, sectors=1)
    lay.randomize_rx(60, radius=200, rng=1)
    ind = lay.set_scenario("UMi", rx=range(30), indoor_fraction=0.5, rng=1)
    assert lay.link_scenario(3, 0) == "UMi" and lay.link_scenario(40, 0) == "UMa"
    assert 5 < ind[:30].sum() < 25 and not ind[30:].any()
    st = lay.los_states(seed=4)
    assert np.array_equal(st[:, 0] == "O2I", ind)
    ch = lay.get_channels(seed=4)
    assert [c.state for c in ch.values()] == list(st[:, 0])


def test_phase_map_matches_the_quick_map():
    lay = pg.Layout.generate("hexagonal", n_sites=1, sectors=2, array=pg.AntennaArray(1, 1, "V", "3gpp"))
    x = np.arange(30.0, 200.0, 7.0)
    q, a = lay.power_map(x, x, tx_power_dbm=30.0), lay.power_map(x, x, kind="phase", tx_power_dbm=30.0)
    assert np.iscomplexobj(a) and np.allclose(20 * np.log10(np.abs(a)), q, atol=1e-6)
    r = np.sqrt(30.0 ** 2 * 2 + 23.5 ** 2)
    assert np.angle(a[0, 0, 0] * np.exp(2j * np.pi * lay.fc / pg.SPEED_OF_LIGHT * r)) == pytest.approx(0, abs=1e-6)


def test_kml_with_embedded_antennas(tmp_path):
    lay = pg.Layout.generate("hexagonal", n_sites=2, sectors=1, array=pg.AntennaArray(2, 2, "V", "3gpp"), fc=[2e9, 4e9])
    lay.randomize_rx(2, rng=1)
    lay.pairing[0, 1] = False
    lay.to_kml(tmp_path / "a.kml", antennas=True, res_deg=5.0)
    r = pg.Layout.from_kml(tmp_path / "a.kml")
    assert np.array_equal(r.pairing, lay.pairing) and r.fc == [2e9, 4e9]
    assert r.tx[0].array is r.tx[1].array and r.tx[0].array.n_elements == 4
    ph = np.arange(-60, 61, 10.0)
    assert np.allclose(pg.array_gain_db(r.tx[0].array, 95.0, ph), pg.array_gain_db(lay.tx[0].array.with_fc(2e9), 95.0, ph),
                       atol=1e-3)
    pg.write_qdant(tmp_path / "x.qdant", [pg.arrayant.gen_omni(10.0), pg.arrayant.gen_patch(10.0)])
    t = (tmp_path / "a.kml").read_text().replace(">:1<", ">x.qdant:2<")
    (tmp_path / "b.kml").write_text(t)
    assert pg.Layout.from_kml(tmp_path / "b.kml").tx[0].array.n_elements == 1


# --- analysis -------------------------------------------------------------------------------------
def test_probe_antenna_finds_direction_and_polarization():
    probe = analysis.sphere_test_array(3.5e9)
    assert probe.n_elements == 56
    for slant, expect in ((0.0, 60.0), (45.0, 0.0), (90.0, -60.0)):
        tx = pg.Transmitter([0, 0, 1.5], orientation=(np.rad2deg(np.arctan2(80, 60)), -np.rad2deg(np.arctan2(40, 100)), slant))
        ch = pg.Simulation("Freespace", fc=3.5e9, seed=1).run(tx, pg.Receiver(position=[60.0, 80.0, 41.5], array=probe))
        a = analysis.estimate_angles(ch, probe)
        i = int(np.argmax(np.abs(ch.coeff[0, :, 0]).sum(0)))
        assert a["azimuth"][i] == pytest.approx(np.rad2deg(np.arctan2(-80, -60)), abs=0.5)
        assert a["elevation"][i] == pytest.approx(-np.rad2deg(np.arctan2(40, 100)), abs=0.5)
        x = analysis.estimate_xpr(ch, probe, a)["linear"][i]
        assert x > 15 if expect > 0 else (x < -15 if expect < 0 else abs(x) < 3)


def test_phase_difference():
    one = pg.arrayant.gen_omni(5.0)
    assert analysis.phase_difference(one) == pytest.approx([0.0])
    a = one.copy()
    a.e_theta = a.e_theta * np.exp(2j * a.azimuth)          # 2 degrees of phase per degree of azimuth
    assert analysis.phase_difference(a) == pytest.approx([10.0], abs=0.1)


def test_spread_options():
    d, p = np.array([0.0, 10.0, 100.0]), np.array([1.0, 1.0, 1e-3])
    assert metrics.rms_delay_spread(d, p, threshold_db=20) == pytest.approx(5.0)
    assert metrics.rms_delay_spread(d, p, granularity=50, threshold_db=20) == pytest.approx(0.0)
    assert metrics.rms_delay_spread(d, p) > 5.0
    a = np.array([[10.0, 10.3, 50.0]])
    q = metrics.circular_angle_spread(a, np.array([[0.5, 0.5, 1.0]]), quantize_deg=3.0)
    assert q == pytest.approx(metrics.circular_angle_spread(np.array([[10.15, 50.0]]), np.ones((1, 2))), abs=1e-6)


def test_sos_image_and_error():
    few, many = (pg.SoS(20.0, "exp", n_sinusoids=n, dims=2, rng=1) for n in (30, 2000))
    d, target, approx = many.acf_2d(60.0, 31)
    assert target[15, 15] == approx[15, 15] == pytest.approx(1.0) and np.abs(target - approx).max() < 0.1
    assert target[15, 20] == pytest.approx(np.exp(-1.0))
    assert many.calc_mse()["core"] < few.calc_mse()["core"] < 0


def test_paths_csv_round_trip(tmp_path):
    tr = pg.RayTracer(pg.city_grid(2, 2))
    paths = tr.trace([0.0, -60.0, 10.0], np.array([[0.0, 60.0, 1.5], [60.0, 0.0, 1.5]]), 3.5e9)
    f = tmp_path / "p.csv"
    pg.export_paths_csv(paths, f)
    chans = pg.read_paths_csv(f, 3.5e9, tx=[0.0, -60.0, 10.0])
    for i, c in chans.items():
        g = paths.path_gain()[i, paths.valid[i]]
        assert np.sum(np.abs(c.coeff) ** 2) == pytest.approx(g.sum(), rel=1e-6)
        assert np.allclose(c.rx_positions[0], paths.rx[i])
    with open(f, "w", newline="") as h:                       # another tool: fewer columns, two time steps
        w = csv.writer(h)
        w.writerows([["snapshot", "delay_s", "gain_db"], [0, 1e-7, -80], [0, 2e-7, -90], [1, 1.1e-7, -80]])
    c = pg.read_paths_csv(f, 3.5e9, snapshot_interval=0.1)[0]
    assert c.coeff.shape == (2, 1, 1, 2) and c.coeff[1, 0, 0, 1] == 0 and c.times[1] == pytest.approx(0.1)


# --- calibration and spec notes ---------------------------------------------------------------------
def test_o2i_zenith_spread_follows_the_outdoor_state():
    for name in ("UMa", "UMi", "3D-UMa", "3D-UMi"):
        sc = pg.get_scenario(name)
        o, los = (sc.link_params("O2I", 3.5, 200.0, 1.5, 25.0, outdoor_los=s) for s in (False, True))
        ref = sc.link_params("LOS", 3.5, 200.0, 1.5, 25.0)
        assert los.mu["ZSD"] == ref.mu["ZSD"] and los.zod_offset == ref.zod_offset
        assert o.mu["ZSD"] == sc.link_params("NLOS", 3.5, 200.0, 1.5, 25.0).mu["ZSD"]


def test_indoor_office_tables_of_release_14():
    a, b = (pg.get_scenario("InH", release=r).link_params("LOS", 6.0, 20.0, 1.0, 3.0) for r in (14, 18))
    assert a.mu["ASA"] != b.mu["ASA"]


def test_full_calibration_reference():
    from propagon.calibration import full_reference, run_full_calibration
    ref = full_reference("InH", 6, "sv_max", 2)
    r = run_full_calibration("InH", 6e9, config=2, n_ue=150, seed=1)
    assert abs(np.median(r.metrics["sv_max"]) - ref["median"][len(ref["median"]) // 2]) < 1.5


# --- plots ----------------------------------------------------------------------------------------------
def test_mrt_pattern_peaks_at_the_target():
    az, el = np.arange(-60, 61, 5.0), np.arange(-40, 41, 5.0)
    g = plotting.mrt_pattern(pg.AntennaArray(4, 4, "V"), 20.0, 10.0, az, el, fc=3.5e9)
    ie, ia = np.unravel_index(np.argmax(g), g.shape)
    assert (az[ia], el[ie]) == (20.0, 10.0) and g.max() == pytest.approx(16.0)
    with pytest.raises(ValueError):
        plotting.mrt_pattern(pg.AntennaArray(1, 1, "V"), 0, 0, fc=3.5e9, jones=(0, 1))


def test_plots_draw():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    arr = pg.AntennaArray(2, 2, "V", "3gpp")
    lay = pg.Layout.generate(n_sites=1)
    lay.randomize_rx(4, rng=1, track_length=5.0, indoor_fraction=0.5)
    ch = pg.Simulation("UMa", seed=1).run(lay.tx[0], pg.Receiver(position=[60, 30, 1.5]))
    leo = pg.Constellation.walker_delta(600e3, 53, 2, 4, 1)
    x = np.arange(5.0)
    axes = [plotting.beam_explorer(arr, 3.5e9), plotting.plot_track(lay.rx[0].track, orientation_every=10),
            plotting.plot_layout(lay, links=True), plotting.plot_scene(pg.city_grid(1, 1)), plotting.plot_clusters(ch),
            plotting.plot_clusters(ch, 1), plotting.plot_map(x, x, np.zeros((5, 5)), layout=lay),
            plotting.plot_acf(pg.SoS(10.0, dims=2, rng=1)), plotting.plot_orbit(leo),
            plotting.plot_orbit(leo, frame="earth"), plotting.plot_ground_track(leo, np.arange(0, 3000, 60.0), ue=(50, 10))]
    axes += [plotting.plot_pattern(arr, kind=k, fc=3.5e9, res_deg=10.0) for k in ("3d", "map", "cuts")]
    before = axes[0].images[0].get_array().copy()
    axes[0].steer(30.0, 0.0)
    assert not np.array_equal(before, axes[0].images[0].get_array())
    for ax in axes:
        ax.figure.canvas.draw()
    plt.close("all")
