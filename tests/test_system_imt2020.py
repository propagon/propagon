"""Propagon System module 5: IMT-2020 self-evaluation calibration (RP-180524, TR 37.910 Annex A)."""
import numpy as np
import pytest

from propagon.antenna import array_gain_db
from propagon.system import (bs_array_imt2020, calibrate_imt2020, network_imt2020,
                             reference_imt2020, ue_array_imt2020)
from propagon.system.budget import RMaLMLC, resolve_scenario


def test_reference_data():
    r = reference_imt2020("DenseUrban-A", "coupling_gain")
    assert len(r["mean"]) == 101 and len(r["companies"]) == 18
    assert r["mean"][0] == pytest.approx(-140.04, abs=0.006)       # sheet DenseUrban_4GHz_ModelB, row "0"
    assert np.all(r["min"] <= r["mean"] + 1e-9) and np.all(r["mean"] <= r["max"] + 1e-9)
    assert np.all(np.diff(r["mean"]) >= 0)
    g = reference_imt2020("Rural_700M_ModelA", "geometry")             # model A curves are bundled too
    assert g["n"].max() == 18
    with pytest.raises(ValueError):
        reference_imt2020("nope")


def test_arrays():
    arr, n_beams, n_txru = bs_array_imt2020("DenseUrban-A")
    assert (n_beams, n_txru) == (12, 4) and arr.n_elements == 128 and arr.n_ports == 48
    W = arr.port_weights()
    assert np.allclose(np.sum(np.abs(W) ** 2, 0), 1.0)                  # unit-norm TXRU weights
    assert np.all(np.count_nonzero(W, 0) == 32)                         # 4 x 8 elements per TXRU
    # electronic tilt: port 0 peaks at 99 degrees zenith (UMa-URLLC-A, 8 elements at 0.8 wavelength)
    a, nb, nq = bs_array_imt2020("UMa-URLLC-A")
    assert (nb, nq, a.n_ports) == (1, 8, 8)
    a.coupling = a.coupling[:, :1]
    z = np.arange(85.0, 115.0, 0.5)
    g = array_gain_db(a, z, np.zeros_like(z))
    assert z[np.argmax(g)] == pytest.approx(99.0, abs=0.6)
    assert g.max() == pytest.approx(8.0 + 10 * np.log10(8), abs=0.3)
    # the indoor element: 5 dBi, 90 degree beam width (M.2412 Table 10)
    inh, _, q = bs_array_imt2020("InH-A-12")
    P = np.abs(inh.port_weights())                                      # 1-to-1 mapping: a permutation
    assert q == 32 and np.allclose(P.sum(0), 1) and np.allclose(P.sum(1), 1) and P[0, 0] == pytest.approx(1)
    g = array_gain_db(inh, np.array([180.0, 135.0, 90.0]), np.zeros(3), orientation=(0.0, 90.0, 0.0))
    assert g == pytest.approx([5.0, 2.0, -7.0], abs=0.05)                # ceiling mount, pointing down
    assert ue_array_imt2020("UMa-mMTC-A").n_elements == 1
    assert ue_array_imt2020("Rural-A").n_elements == 2 and ue_array_imt2020("Rural-C").n_elements == 4


def test_lmlc_path_loss():
    rma, lmlc = resolve_scenario("RMa"), resolve_scenario("RMa-LMLC")
    assert isinstance(lmlc, RMaLMLC)
    d = np.array([50.0, 500.0, 3000.0, 15000.0])
    h = np.full(4, 1.5)
    los = np.zeros(4, bool)
    pl_r, _ = rma.pathloss(d, np.hypot(d, 33.5), 35.0, h, 0.7, los)
    pl_l, _ = lmlc.pathloss(d, np.hypot(d, 33.5), 35.0, h, 0.7, los)
    pl_los, _ = rma.pathloss(d, np.hypot(d, 33.5), 35.0, h, 0.7, ~los)
    assert np.allclose(pl_l, np.maximum(pl_los, pl_r - 12.0))
    assert np.all(pl_l <= pl_r) and np.any(pl_l < pl_r - 11.9)
    assert network_imt2020("Rural-C").cells[0].scenario == "RMa-LMLC"


def test_calibration_against_3gpp():
    # Indoor Hotspot, 36 TRxP: the 16 companies agree within 0.4 dB at the median
    r = calibrate_imt2020("InH-A-36", drops=1, seed=3)
    s = r.summary()
    assert r.n_ues == 360
    assert abs(s["coupling_gain"]["median_error_db"]) < 1.0
    assert abs(s["geometry"]["median_error_db"]) < 0.8
    assert s["geometry"]["max_error_5_95_db"] < 1.5 and s["coupling_gain"]["max_error_5_95_db"] < 1.5
    # a macro case with fewer users and explicit sites (fast)
    u = calibrate_imt2020("UMa-URLLC-B", drops=1, ues_per_trxp=4, n_sites=7, seed=2)
    su = u.summary()
    assert abs(su["coupling_gain"]["median_error_db"]) < 2.0
    assert abs(su["geometry"]["median_error_db"]) < 1.5
    assert "geometry" in u.table()
    with pytest.raises(ValueError):
        calibrate_imt2020("nope")


def test_dense_urban_beams():
    r = calibrate_imt2020("DenseUrban-A", drops=1, ues_per_trxp=2, n_sites=4, seed=1)
    assert r.info["n_beams"] == 12
    assert len(np.unique(r.beam)) >= 6                                   # users spread over the beam set
    assert np.all((r.beam >= 0) & (r.beam < 12))
    assert abs(r.summary()["coupling_gain"]["median_error_db"]) < 3.0
