"""Non-terrestrial networks, TR 38.811 V15.4.0."""
import dataclasses

import numpy as np
import pytest

import propagon as pg
from propagon.absorption import slant_path_loss_db, zenith_attenuation_db
from propagon.ntn import (
    NTN,
    bessel_j1,
    building_entry_loss_db,
    elevation_index,
    elevation_of,
    faraday_rotation_deg,
    free_space_loss_db,
    ntn_cdl,
    ntn_tdl,
    orbital_speed,
    satellite_antenna,
    satellite_doppler_hz,
    satellite_gain,
    satellite_pass,
    satellite_position,
    satellite_transmitter,
    scintillation_loss_db,
    slant_range,
    tables,
)

C = 299_792_458.0
UE = (0.0, 0.0, 1.5)


# ---- tables (spot checks against the cell text of the spec) ---------------- #

def test_extracted_tables_match_spec_cells():
    t = tables()
    assert t["elevations_deg"] == [10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert t["los_probability"]["dense_urban"][0] == pytest.approx(0.282)
    assert t["los_probability"]["urban"][4] == pytest.approx(0.726)
    assert t["los_probability"]["suburban_rural"][8] == pytest.approx(0.998)
    du = t["sf_cl"]["dense_urban"]
    assert du["S"]["sigma_sf_los"][0] == 3.5 and du["S"]["cl_nlos"][0] == 34.3
    assert du["Ka"]["sigma_sf_nlos"][8] == 12.3 and du["Ka"]["cl_nlos"][8] == 32.9
    assert t["sf_cl"]["suburban_rural"]["S"]["sigma_sf_nlos"][3] == 10.25
    ff = t["fast_fading"]["dense_urban"]["LOS"]["S"]
    assert ff["mu_DS"][0] == -7.12 and ff["sigma_DS"][8] == 0.08
    assert ff["mu_K"][1] == 9.0 and ff["sigma_K"][1] == 6.6
    assert ff["N"] == [3.0] * 9 and ff["c_ASA"][0] == 11 and ff["corr_ZSA_SF"][0] == -0.8
    assert ff["mu_XPR"][8] == 12.3 and ff["cd_SF"][0] == 37
    assert t["fast_fading"]["rural"]["LOS"]["S"]["mu_ASA"][0] == -9.45
    assert t["fast_fading"]["urban"]["LOS"]["S"]["mu_K"][0] == 31.83
    assert "mu_K" not in t["fast_fading"]["dense_urban"]["NLOS"]["S"]
    assert t["bel"]["traditional"] == dict(r=12.64, s=3.72, t=0.96, u=9.6, v=2.0, w=9.1, x=-3.0,
                                           y=4.5, z=-2.0)
    assert t["bel"]["thermally_efficient"]["r"] == 28.19
    assert t["tropospheric_scintillation_db"] == [1.08, 0.48, 0.30, 0.22, 0.17, 0.13, 0.12,
                                                  0.12, 0.12]
    assert t["c_phi"]["2"] == 0.501 and t["c_theta"]["3"] == 0.594
    assert t["tdl"]["C"]["k1_db"] == 10.224 and t["tdl"]["D"]["k1_db"] == 11.707
    assert t["cdl"]["B"]["clusters"][3]["delay"] == 5.7392


def test_nearest_reference_elevation():
    assert list(elevation_index([3, 10, 14.9, 15.1, 44, 46, 89, 95])) == [0, 0, 0, 1, 3, 4, 8, 8]


# ---- geometry and large-scale terms ---------------------------------------- #

def test_slant_range_against_law_of_cosines():
    R, h = 6371e3, 600e3
    for el in (10.0, 30.0, 90.0):
        d = slant_range(el, h)
        # angle at the user between the zenith and the satellite is 90 + el
        assert np.hypot(d * np.cos(np.deg2rad(el)), R + d * np.sin(np.deg2rad(el))) == \
            pytest.approx(R + h)
    assert slant_range(90, 35786e3) == pytest.approx(35786e3)
    p = satellite_position(35.0, 120.0, 600e3, UE)
    assert elevation_of(p, UE)[0] == pytest.approx(35.0)
    assert np.linalg.norm(p - UE) == pytest.approx(slant_range(35.0, 600e3))


def test_basic_pathloss_terms():
    sc = NTN("dense_urban", gas=False, scintillation=False)
    d2d, h = np.array([1000.0]), np.array([1000.0 * np.tan(np.deg2rad(30))])
    d3 = np.hypot(d2d, h - 1.5)
    pl, sf = sc.pathloss(d2d, d3, h, 1.5, 2.0, True)
    assert pl[0] == pytest.approx(32.45 + 20 * np.log10(2.0) + 20 * np.log10(d3[0]))
    assert sf[0] == 2.9
    pln, sfn = sc.pathloss(d2d, d3, h, 1.5, 20.0, False)
    assert pln[0] - free_space_loss_db(d3, 20.0)[0] == pytest.approx(37.5)  # Ka CL at 30 deg
    assert sfn[0] == 15.6


def test_zenith_attenuation_matches_p676():
    # ITU-R P.676 Annex 1 full method (values from the ITU-Rpy reference code)
    ref = {2: 0.03547, 12: 0.05993, 20: 0.2526, 30: 0.2319, 40: 0.3988, 60: 155.05}
    for f, v in ref.items():
        assert zenith_attenuation_db(f) == pytest.approx(v, rel=0.03)
    assert slant_path_loss_db(20, 30) == pytest.approx(2 * zenith_attenuation_db(20))


def test_scintillation_baseline():
    assert scintillation_loss_db(2.0, 50) == pytest.approx(2.2, abs=0.01)  # spec example
    assert scintillation_loss_db(2.0, 50, latitude_deg=45) == 0
    assert scintillation_loss_db(20.0, [10, 34, 36, 90]).tolist() == [1.08, 0.30, 0.22, 0.12]


def test_building_entry_loss():
    lf = np.log10(2.0)
    lh = 12.64 + 3.72 * lf + 0.96 * lf ** 2
    a, b = lh, 9.1 - 3.0 * lf  # median: F^-1(0.5) = 0
    med = 10 * np.log10(10 ** (0.1 * a) + 10 ** (0.1 * b) + 10 ** -0.3)
    assert building_entry_loss_db(2.0, 0.0, 0.5) == pytest.approx(med)
    assert building_entry_loss_db(2.0, 30.0, 0.5) > med  # elevation correction 0.212 |theta|
    assert building_entry_loss_db(2.0, 0, 0.5, True) > building_entry_loss_db(2.0, 0, 0.5) + 10
    p = building_entry_loss_db(2.0, 0, np.array([0.1, 0.5, 0.9]))
    assert np.all(np.diff(p) > 0)


def test_faraday_and_doppler_formulas():
    assert faraday_rotation_deg(2.0) == pytest.approx(27.0)
    assert orbital_speed(600e3) == pytest.approx(7562, abs=2)
    T = np.linspace(-120, 120, 2401)
    trk = satellite_pass(600e3, T, 90.0, ue_position=UE)
    r = np.linalg.norm(trk.positions - np.asarray(UE), axis=1)
    fd = -np.gradient(r, T) / C * 2e9
    el = elevation_of(trk.positions, UE)
    i = [300, 900, 1500, 2100]
    expect = satellite_doppler_hz(2e9, el[i], 600e3) * np.sign(-T[i])
    assert fd[i] == pytest.approx(expect, abs=2.0)  # Sec. 6.9.2 formula, overhead pass
    assert el.max() == pytest.approx(90.0, abs=0.01)
    assert satellite_pass(600e3, [0.0], 40.0, ue_position=UE).positions.shape == (1, 3)
    assert elevation_of(satellite_pass(600e3, [0.0], 40.0, ue_position=UE).positions,
                        UE)[0] == pytest.approx(40.0, abs=0.01)


# ---- satellite antenna ------------------------------------------------------ #

def test_bessel_and_satellite_pattern():
    assert bessel_j1([1.0, 10.0, 100.0]) == pytest.approx([0.4400505857, 0.0434727462,
                                                          -0.0771453520], abs=1e-9)
    ka = 2 * np.pi * 10
    assert satellite_gain(0.0) == 1.0
    assert 10 * np.log10(satellite_gain(np.rad2deg(np.arcsin(1.6163 / ka)))) == \
        pytest.approx(-3.0, abs=0.02)
    assert satellite_gain(np.rad2deg(np.arcsin(3.8317 / ka))) < 1e-8  # first null
    arr = satellite_antenna(10.0).with_fc(2e9)
    assert pg.array_gain_db(arr, 90.0, 0.0) == pytest.approx(10 * np.log10(ka ** 2), abs=1e-6)
    tx = satellite_transmitter(40.0, 70.0, 600e3, UE)
    d = np.asarray(UE) - tx.position
    th = np.rad2deg(np.arccos(d[2] / np.linalg.norm(d)))
    ph = np.rad2deg(np.arctan2(d[1], d[0]))
    g = pg.array_gain_db(tx.array.with_fc(2e9), th, ph, tx.orientation)
    assert g == pytest.approx(10 * np.log10(ka ** 2), abs=1e-6)  # boresight on the user


# ---- system-level model ----------------------------------------------------- #

def _sim(name="NTN-Urban", fc=2e9, **kw):
    return pg.Simulation(name, fc=fc, seed=3, **kw)


def test_satellite_has_no_departure_spread_but_haps_does():
    for name, zero in (("NTN-DenseUrban", True), ("NTN-HAPS-DenseUrban", False)):
        sim = _sim(name)
        tx = satellite_transmitter(50, 0, 20e3 if "HAPS" in name else 600e3, UE,
                                   array=pg.AntennaArray.omni())
        rx = pg.Receiver(pg.Track.static(UE))
        ch = sim.run(tx, rx)
        p = sim.scenario.params("NLOS", 2.0, 100.0, 1.5, 100.0 * np.tan(np.deg2rad(50)))
        assert p.n_clusters == 4
        if zero:
            assert ch.lsp["ASD"] == 0 and ch.lsp["ZSD"] == 0
            assert np.ptp(ch.clusters.aod) < 1e-9 and np.ptp(ch.clusters.zod) < 1e-9
        else:
            assert ch.lsp["ASD"] > 0


def test_los_probability_and_cluster_tables_drive_the_drop():
    sim = _sim("NTN-DenseUrban")
    tx = satellite_transmitter(30, 0, 600e3, UE, array=pg.AntennaArray.omni())
    los = []
    for k in range(400):
        rx = pg.Receiver(pg.Track.static((k * 60.0, 0, 1.5)), name=f"u{k}")
        ls = sim.large_scale(tx, rx)
        los.append(ls["los"])
        assert ls["params"].n_clusters == (3 if ls["los"] else 4)
    assert np.mean(los) == pytest.approx(0.398, abs=0.07)


def test_slant_path_absorption_replaces_per_metre_absorption():
    sim = _sim("NTN-Rural", fc=20e9)
    assert sim.gamma_db_per_m == 0.0
    tx = satellite_transmitter(30, 0, 35786e3, UE, array=pg.AntennaArray.omni())
    ls = sim.large_scale(tx, pg.Receiver(pg.Track.static(UE)))
    sc = sim.scenario
    el = 30.0
    expect = (free_space_loss_db(np.linalg.norm(tx.position - UE), 20.0)
              + slant_path_loss_db(20.0, el) + scintillation_loss_db(20.0, el)
              + (0 if ls["los"] else tables()["sf_cl"]["suburban_rural"]["Ka"]["cl_nlos"][2]))
    assert ls["pathloss_db"][0] == pytest.approx(expect, abs=0.05)
    assert sc.gas and sc.scintillation


def test_indoor_users_get_building_entry_loss():
    sim = _sim("NTN-HAPS-Urban", fc=2e9)
    tx = satellite_transmitter(60, 0, 20e3, UE, array=pg.AntennaArray.omni())
    out = pg.Receiver(pg.Track.static(UE))
    ind = pg.Receiver(pg.Track.static(UE), indoor=True)
    a, b = sim.large_scale(tx, out), sim.large_scale(tx, ind)
    assert b["state"] in ("LOS", "NLOS") and not b["o2i"]
    assert b["loss_db"][0] - a["loss_db"][0] > 5.0


def test_faraday_rotation_in_the_channel():
    sc = NTN("rural", gas=False, scintillation=False)
    sc.los_probability = lambda *a, **k: 1.0
    tx = satellite_transmitter(50, 0, 600e3, UE, array=pg.AntennaArray.omni("V"))
    rx = pg.Receiver(pg.Track.static(UE), pg.AntennaArray.omni("V"))
    p = {}
    for far in (False, True):
        ch = pg.Simulation(sc, fc=2e9, seed=1, faraday_rotation=far).run(tx, rx)
        p[far] = np.abs(ch.coeff[0, 0, 0, 0]) ** 2
    assert p[True] / p[False] == pytest.approx(np.cos(np.deg2rad(27.0)) ** 2, rel=1e-9)
    assert pg.Simulation("NTN-Urban", fc=2e9).faraday_rotation
    assert not pg.Simulation("NTN-HAPS-Urban", fc=2e9).faraday_rotation


def test_satellite_pass_is_continuous_across_segments():
    class Strong(NTN):  # LOS everywhere and a huge K: the LOS path carries the power
        def los_probability(self, *a, **k):
            return 1.0

        def params(self, *a, **k):
            p = super().params(*a, **k)
            return dataclasses.replace(p, mu={**p.mu, "K": 60.0}, sigma={**p.sigma, "K": 0.0})

    sc = Strong("rural", gas=False, scintillation=False)
    T = np.arange(-60.0, 60.0, 0.5)
    trk = satellite_pass(600e3, T, 90.0, ue_position=UE)
    tx = pg.Transmitter(track=trk, array=pg.AntennaArray.omni())
    rx = pg.Receiver(pg.Track(np.tile(UE, (T.size, 1)), T))
    ch = pg.Simulation(sc, fc=2e9, seed=2).run(tx, rx)
    assert len(ch.segments) > 3
    p = 10 * np.log10((np.abs(ch.coeff.sum(-1)) ** 2)[:, 0, 0])
    d = np.linalg.norm(trk.positions - np.asarray(UE), axis=1)
    expect = -(free_space_loss_db(d, 2.0))
    # only shadow fading (Table 6.6.2-3, LOS sigma <= 1.6 dB) is left
    assert np.abs(np.diff(p - expect)).max() < 0.5
    # the LOS path stays one path (column 0) through the cross-fades
    p_paths = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(-1)[:, 0, 0])
    assert np.abs(np.diff(p_paths - expect)).max() < 0.5
    assert ch.delays[:, 0] == pytest.approx(d / C, rel=1e-9)


# ---- link-level models ------------------------------------------------------ #

def test_ntn_tdl():
    tdl = ntn_tdl("NTN-TDL-A", 100e-9)
    assert tdl["delays"] == pytest.approx([0, 108.11e-9, 284.16e-9])
    assert tdl["powers"].sum() == pytest.approx(1.0)
    p = 10 ** (np.array([0, -4.675, -6.482]) / 10)
    assert tdl["powers"] == pytest.approx(p / p.sum())
    c = ntn_tdl("C", 50e-9, k_factor_db=15.0)
    assert c["fading"] == ["Ricean", "Rayleigh"]
    # K of the first tap is changed by 15 - K_model (38.901 eq. 7.7.6-1)
    t = np.arange(0, 1e-3, 1e-6)
    d = ntn_tdl("D", 30e-9, fc=2e9, times=t, elevation_deg=50.0, altitude_m=600e3, rng=1)
    f_sat = satellite_doppler_hz(2e9, 50.0, 600e3)
    assert d["doppler_sat"] == pytest.approx(f_sat)
    phase = np.unwrap(np.angle(d["coeff"][:, 0]))  # static UE: only the satellite shift
    assert np.polyfit(t, phase, 1)[0] / (2 * np.pi) == pytest.approx(f_sat, rel=1e-6)


def test_tdl_k_factor_scaling_renormalises_delay_spread():
    for k in (5.0, 15.0):
        c = ntn_tdl("C", 1.0, k_factor_db=k)
        pw = c["powers"]
        m = np.sum(pw * c["delays"])
        assert np.sqrt(np.sum(pw * c["delays"] ** 2) - m ** 2) == pytest.approx(1.0)


def test_ntn_cdl_elevation_and_zoa():
    a = ntn_cdl("NTN-CDL-C", 100e-9)
    assert list(a["zoa"]) == [40.0, 40.0, 87.1] and np.all(a["zod"] == 140.0)
    b = ntn_cdl("C", 100e-9, elevation_deg=70.0)
    assert b["zoa"][0] == pytest.approx(20.0) and np.all(b["zod"] == 160.0)
    s = ntn_cdl("A", 100e-9, zsa_deg=5.0)
    pw = s["powers"]
    mu = np.sum(pw * s["zoa"])
    assert np.sqrt(np.sum(pw * (s["zoa"] - mu) ** 2)) == pytest.approx(5.0)
    assert ntn_cdl("B", 1.0)["c_asa"] == 15 and ntn_cdl("D", 1.0)["xpr_db"] == 16
