"""ISAC channel model (TR 38.901 V19.5.0 Clause 7.9) and its calibration."""
import numpy as np
import pytest

from propagon.antenna import AntennaArray
from propagon.geometry import SPEED_OF_LIGHT as C
from propagon.isac import (ISACSimulation, SensingNode, SensingTarget, Wall, rcs_db,
                           sigma_m_dbsm, sigma_s_std_db, tables)
from propagon.isac_calibration import reference, run_isac_calibration, sheet_name


def test_tables_match_spec_cells():
    t = tables()
    assert t["rcs_model1"]["human"] == {"sigma_m_dbsm": -1.37, "sigma_s_db": 3.94}
    assert t["rcs_model1"]["uav-small"]["sigma_m_dbsm"] == -12.81
    v = t["rcs_model2"]["vehicle"]
    assert v["sigma_m_dbsm"] == 11.25 and v["sigma_s_db"] == 3.41
    front = [s for s in v["sets"] if s["name"] == "Front"][0]
    assert (front["phi_3db"], front["theta_center"], front["g_max"], front["sigma_max"]) == (40.54, 71.75, 15.52, 8.45)
    assert t["rcs_model2"]["agv-5"]["sets"][4]["sigma_max"] == 29.03
    assert t["xpr"]["agv"] == {"mu": 9.6, "sigma": 6.85}
    assert t["background_trp_mono"]["UMa"]["alpha_d"] == 10.337
    assert t["background_ut_mono"]["InF"]["c_h"] == -16.921515
    assert t["absolute_delay"]["UMa"] == {"mu_lg": -7.4, "sigma_lg": 0.2, "corr_dist": 50.0}


def test_rcs_model1():
    x = np.array([1.0, 0, 0])
    assert rcs_db("human", x, x) == pytest.approx(-1.37)
    y = np.array([0, 1.0, 0])
    assert rcs_db("human", x, y) == pytest.approx(-1.37 - 3 * np.sin(np.pi / 4))  # beta = 90 deg


def test_rcs_model2_vehicle_front_and_sets():
    x = np.array([1.0, 0, 0])
    # monostatic from the front, bisector (90, 0): Front set, theta term only
    exp = 15.52 - 12 * ((90 - 71.75) / 29.13) ** 2
    assert rcs_db("vehicle", x, x) == pytest.approx(exp)
    # from the left side (+y in the target's LCS) the Left set applies
    y = np.array([0, 1.0, 0])
    assert rcs_db("vehicle", y, y) == pytest.approx(20.75 - 12 * ((90 - 79.7) / 44.42) ** 2)
    # forward scattering (beta = 180 deg) falls to the floor G_max - sigma_max
    assert rcs_db("vehicle", x, -x) == pytest.approx(15.52 - 8.45)
    # human model 2: frontal monostatic = G_max
    assert rcs_db("human-2", x, x) == pytest.approx(2.14)


def test_sigma_s_has_unit_mean():
    s = sigma_s_std_db("human")
    mu = -np.log(10) / 20 * s ** 2
    x = 10 ** ((mu + s * np.random.default_rng(0).standard_normal(400000)) / 10)
    assert x.mean() == pytest.approx(1.0, abs=0.01)


def test_scattering_points():
    v = SensingTarget([10, 0, 0], "vehicle-5", orientation=(90, 0, 0))
    pos, sets = v.scattering_points()
    assert len(pos) == 5 and sets == [0, 1, 2, 3, 4]
    names = [s["name"].lower() for s in tables()["rcs_model2"]["vehicle-5"]["sets"]]
    front = pos[names.index("front")]
    assert np.allclose(front, [10, 2.5, 0.8])  # heading +y: front at +L/2 along y
    h, _ = SensingTarget([0, 0, 0], "human").scattering_points()
    assert h[0][2] == 1.5  # Sec. 7.9.3: single scattering point of a human at 1.5 m
    with pytest.raises(NotImplementedError):  # UAV targets: TRP-UAV links only (TR 36.777), no UE-UAV
        ISACSimulation("UMa", 6e9, seed=0).run(SensingNode([0, 0, 1.5], "ue"), None,
                                               [SensingTarget([50, 0, 100], "uav-small")],
                                               background=False)


def _mono_los(seed=1):
    sim = ISACSimulation("UMa", 6e9, seed=seed, release=18)
    trp = SensingNode([0, 0, 25.0], "trp")
    tg = SensingTarget([12.0, 0, 0], "human", velocity=(-3.0, 0, 0))  # d2d < 18 m: LOS
    return sim, trp, tg, sim.run(trp, None, [tg], times=np.arange(64) * 1e-3, background=False)


def test_monostatic_los_delay_doppler_and_reciprocity():
    sim, trp, tg, ch = _mono_los()
    sp = tg.scattering_points()[0][0]
    d = np.linalg.norm(sp - trp.position)
    i = np.argmin(ch.delays)
    assert ch.delays[i] == pytest.approx(2 * d / C)
    # radial speed towards the TRP: f_D = 2 v_r / lambda
    v_r = 3.0 * 12.0 / d
    assert ch.doppler[i] == pytest.approx(2 * v_r / sim.lam, rel=1e-9)
    # monostatic reciprocity (paths come in reverse pairs, CPMs transposed)
    H = ch.coeff[0].sum(-1)
    assert np.allclose(H, H.T, rtol=1e-9, atol=1e-12 * np.abs(H).max())
    # large-scale power: LOS-LOS path ~ pathloss^2 * 4 pi sigma_M / lambda^2
    ls = ch.info["links"][0]
    pred = -(ls["loss_tx"] + ls["loss_rx"]) + 10 * np.log10(4 * np.pi * 10 ** (-1.37 / 10) / sim.lam ** 2)
    assert abs(ch.power_db(0) - pred) < 12


def test_range_doppler_peak():
    sim, trp, tg, ch = _mono_los(2)
    rng, dop, rd = ch.range_doppler(400e6, 256)
    t, f = np.unravel_index(np.argmax(rd), rd.shape)
    i = np.argmax(ch.path_powers())
    assert abs(rng[f] - ch.delays[i] * C) <= 2 * C / 400e6
    assert abs(dop[t] - ch.doppler[i]) <= 2 / (ch.times[-1] - ch.times[0])


def test_bistatic_modes_and_background():
    sim = ISACSimulation("UMi", 30e9, seed=3, release=18)
    a = SensingNode([0, 0, 10.0], "trp")
    b = SensingNode([150, 20, 10.0], "trp")
    u = SensingNode([60, -40, 1.5], "ue", array=AntennaArray(1, 2, "X", "omni", fc=30e9))
    tg = SensingTarget([70, 10, 0], "human")
    for s, r, mode in ((a, b, "TRP-TRP"), (a, u, "TRP-UE"), (u, None, "UE-mono"), (a, None, "TRP-mono")):
        ch = sim.run(s, r, [tg])
        assert ch.mode == mode
        assert (ch.component == 0).any() and (ch.component == -1).any()
        assert np.isfinite(ch.coeff).all()
        assert ch.power_db(-1) > ch.power_db(0)  # the background dominates a person
    ch = sim.run(a, u, [tg])
    assert ch.coeff.shape[1:3] == (4, 2)


def test_monostatic_background_reference_points():
    sim = ISACSimulation("UMa", 6e9, seed=4, release=18)
    trp = SensingNode([0, 0, 25.0], "trp")
    ch = sim.run(trp, None, [], background=True)
    assert set(np.unique(ch.point)) <= {0, 1, 2}
    zen = np.rad2deg(np.arccos(ch.info["dep"][:, 2]))
    assert zen.min() >= 80.0  # rays above 10 deg elevation dropped in UMa (Step 4)
    assert np.allclose(ch.info["dep"], ch.info["arr"])  # AOA = AOD, ZOA = ZOD


def test_coupling_options():
    tg = SensingTarget([60, 10, 0], "human")
    trp = SensingNode([0, 0, 25.0], "trp")
    ue = SensingNode([100, -30, 1.5], "ue")
    n = {}
    for opt in ("option1", "option2"):
        sim = ISACSimulation("UMa", 6e9, seed=5, release=18, coupling=opt)
        n[opt] = sim.run(trp, ue, [tg], background=False).n_paths
    assert n["option1"] > n["option2"]


def test_wall_reflection_geometry_and_coefficients():
    w = Wall((-50, 0), (50, 0), z=(0, 20))
    r = w.reflect([0, -10, 1.5], [10, -10, 1.5], 6e9)
    assert np.allclose(r["point"], [5, 0, 1.5])
    assert r["d"] == pytest.approx(np.hypot(10, 20))
    assert np.all(np.abs(np.linalg.svd(r["cpm"], compute_uv=False)) <= 1 + 1e-9)
    # normal incidence: |R| = (sqrt(eps) - 1) / (sqrt(eps) + 1)
    r0 = w.reflect([0, -10, 1.5], [0, -20, 1.5], 6e9)
    e = w.permittivity(6e9)
    assert abs(r0["cpm"][1, 1]) == pytest.approx(abs((np.sqrt(e) - 1) / (np.sqrt(e) + 1)), rel=1e-6)
    assert w.reflect([0, -10, 1.5], [0, 10, 1.5], 6e9) is None  # opposite sides
    assert w.blocks(np.array([0, -10, 1.5]), np.array([0, 10, 1.5]))
    # the wall adds a ghost path at the mirror-image range and blocks the LOS
    sim = ISACSimulation("UMi", 6e9, seed=6, release=18, walls=[Wall((-100, 20), (100, 20))])
    trp = SensingNode([0, 0, 10.0], "trp")
    tg = SensingTarget([10, 5, 0], "human")
    ch = sim.run(trp, None, [tg], background=False)
    sp = tg.scattering_points()[0][0]
    d_los = np.linalg.norm(sp - trp.position)
    img = trp.position * [1, -1, 1] + [0, 40, 0]
    d_eo = np.linalg.norm(sp - img)
    assert np.isclose(ch.delays, 2 * d_los / C).any() or not ch.info["links"][0]["los_tx"]
    assert np.isclose(ch.delays, (d_los + d_eo) / C).any()
    assert np.isclose(ch.delays, 2 * d_eo / C).any()


def test_mobile_scatterers_spread_doppler():
    tg = SensingTarget([60, 10, 0], "human")
    trp = SensingNode([0, 0, 25.0], "trp")
    a = ISACSimulation("UMa", 6e9, seed=7, release=18).run(trp, None, [tg], background=False)
    b = ISACSimulation("UMa", 6e9, seed=7, release=18, mobile_scatterers=(0.5, 2.0)).run(
        trp, None, [tg], background=False)
    assert np.allclose(a.doppler, 0)
    assert np.abs(b.doppler).max() > 1.0


@pytest.mark.parametrize("case,mode,tol", [("Human-UMa", "TRPmo", 2.0), ("Human-UMa", "TRP-TRP", 2.0),
                                           ("Human-UMi", "TRPmo", 2.0), ("AGV-InF-SH", "TRP-UE", 2.0)])
def test_large_scale_calibration(case, mode, tol):
    r = run_isac_calibration(case, mode, 6e9, n_drops=120, seed=1)
    ref = reference(case, "LS", sheet_name(mode, "t", 6e9), "coupling_loss")
    assert abs(np.median(r["t/coupling_loss"]) - ref[9]) < tol


def test_full_calibration_trp_monostatic_uma():
    r = run_isac_calibration("Human-UMa", "TRPmo", 6e9, n_drops=80, full=True, seed=2)
    for part, met, tol in (("t", "asd", 0.25), ("t", "zsd", 0.25), ("b", "asd", 0.25),
                           ("b", "ds", 0.25), ("t", "coupling_loss", None), ("b", "coupling_loss", None)):
        ref = reference("Human-UMa", "Full", sheet_name("TRPmo", part, 6e9), met)
        sim = np.median(r[f"{part}/{met}"])
        if tol is None:
            assert abs(sim - ref[9]) < 6.0  # target median sits between LOS and NLOS modes
        else:
            assert abs(sim / ref[9] - 1) < tol


def test_sigma_m():
    assert sigma_m_dbsm("agv") == -4.25 and sigma_m_dbsm("vehicle-5") == 11.25
