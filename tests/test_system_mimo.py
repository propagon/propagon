"""Propagon System 2.0 module 2: SU/MU-MIMO with SRS reciprocity, IMT-2020 spectral efficiency (TR 37.910)."""
import json

import numpy as np
import pytest

from propagon.antenna import AntennaArray
from propagon.system import Network, link_budget
from propagon.system import imt2020_se as SE
from propagon.system.mimo import MUMIMOSimulation, frame_timing


@pytest.fixture(scope="module")
def lb():
    bs = AntennaArray(2, 4, "X", "3gpp", v_spacing=0.8, h_spacing=0.5, electrical_tilt=102.0)
    net = Network.hexagonal(isd=200, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=44, antenna=bs,
                            bandwidth=20e6)
    ues = net.drop_ues(per_cell=3, seed=3)
    return link_budget(net, ues, seed=3)


UE = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5)


@pytest.fixture(scope="module")
def runs(lb):
    kw = dict(n_slots=40, seed=2, ue_antenna=UE)
    return dict(mu=MUMIMOSimulation(lb, **kw).run(),
                ideal=MUMIMOSimulation(lb, csi="ideal", **kw).run(),
                su=MUMIMOSimulation(lb, max_users=1, **kw).run(),
                one=MUMIMOSimulation(lb, max_layers=1, **kw).run())


# --------------------------------------------------------------------------- #
# frame and HARQ timing
# --------------------------------------------------------------------------- #

def test_frame_timing_dddsu():
    dl, due = frame_timing("DDDSU", 12, k1=1)
    assert dl.tolist() == [True, True, True, True, False] * 2 + [True, True]
    # PDSCH in slots 0-3: ACK/NACK in the U slot 4, retransmission in the next D slot 5
    assert due[:4].tolist() == [5, 5, 5, 5]
    assert due[5:9].tolist() == [10, 10, 10, 10]
    dl2, due2 = frame_timing("DDDSU", 10, k1=4)        # k1 = 4 from slot 2 reaches past U 4: next U is 9
    assert due2[2] == 10
    dl3, due3 = frame_timing(None, 6, rtt=8)
    assert dl3.all() and due3.tolist() == [8, 9, 10, 11, 12, 13]
    with pytest.raises(ValueError):
        frame_timing("DDDD", 5)


# --------------------------------------------------------------------------- #
# MU-MIMO simulation
# --------------------------------------------------------------------------- #

def test_mu_runs_and_logs(runs):
    r = runs["mu"]
    assert r.config["frame"] == "DDDSU" and r.config["dl_slots"] == 32
    assert r.config["Nt"] == 8 and r.config["Nr"] == 4
    tb = r.tb
    for k in ("layers", "pred_db", "bits", "done"):
        assert len(tb[k]) == len(tb["ue"])
    assert (tb["done"] >= tb["slot"]).all()
    # the TBs acknowledged so far carry exactly the delivered bits
    ok = tb["ok"].astype(bool)
    np.testing.assert_allclose(np.bincount(tb["ue"][ok], weights=tb["bits"][ok], minlength=len(r.serving)),
                               r.delivered_bits)
    h = np.asarray(r.mimo["layers_hist"])
    assert h.size == r.config["max_layers"] + 1 and h[1:].sum() > 0
    assert 12.0 <= r.mimo["dmrs_re_per_prb"] <= 24.0
    assert r.mimo["srs_nmse_db"] is not None and r.mimo["srs_nmse_db"][1] < 0.0
    # U slots carry no PDSCH: no TB starts in slot 4, 9, ...
    assert not np.isin(tb["slot"] % 5, [4]).any()


def test_mu_beats_su_and_single_layer(runs):
    tp = {k: v.delivered_bits.sum() for k, v in runs.items()}
    assert tp["mu"] > tp["su"] > tp["one"]
    # the gNB pairs users: more than one user per RBG on average with MU-MIMO, one with max_users=1
    def mean_users(r):
        h = np.asarray(r.mimo["users_hist"], float)
        return (np.arange(h.size) * h).sum() / h[1:].sum()
    assert mean_users(runs["mu"]) > 1.2
    assert mean_users(runs["su"]) == pytest.approx(1.0)
    h1 = np.asarray(runs["one"].mimo["layers_hist"])
    assert h1[2:].sum() == 0


def test_ideal_csi_at_least_srs(runs):
    # estimation error costs throughput; a few % slack for the short run
    assert runs["ideal"].delivered_bits.sum() >= 0.97 * runs["mu"].delivered_bits.sum()
    assert runs["ideal"].mimo["srs_nmse_db"] is None


def test_link_adaptation_unbiased(runs):
    # BLER near the 10 % target thanks to the outer loop; the predicted SINR is not far off
    r = runs["mu"]
    assert 0.03 < r.initial_bler() < 0.25
    d = r.tb["sinr_db"] - r.tb["pred_db"]
    assert abs(np.nanmedian(d)) < 3.0


def test_finite_buffer_runs(lb):
    from propagon.system.traffic import FTPModel3
    r = MUMIMOSimulation(lb, n_slots=40, seed=3, ue_antenna=UE, traffic=FTPModel3(rate=20.0)).run()
    assert r.packets is not None and r.delivered_bits.sum() > 0
    # nothing is delivered that was not offered
    assert r.delivered_bits.sum() <= np.sum(r.packets["bits"]) + 1e-6


def test_parameter_checks(lb):
    with pytest.raises(ValueError):
        MUMIMOSimulation(lb, n_slots=5, direction="UL").run()
    with pytest.raises(ValueError):
        MUMIMOSimulation(lb, n_slots=5, csi="perfect").run()
    with pytest.raises(ValueError):
        MUMIMOSimulation(lb, n_slots=5, precoder="mrt").run()


# --------------------------------------------------------------------------- #
# IMT-2020 spectral efficiency: data and normalization
# --------------------------------------------------------------------------- #

def _data():
    return json.load(open(SE.DATA))


def test_overhead_method_reproduces_dl_oh_sheet():
    """Every 30 kHz, 20 MHz DDDSU row with S = (10D, 2G, 2U) of the three DL_OH
    sheets: nr_overhead with the row's parts gives its total REs and OH2."""
    n = 0
    for env in _data()["environments"].values():
        for r in env["dl_overhead"]:
            p = r.get("parts")
            fr = (r.get("frame") or "").replace(" ", "")
            if not p or "30kHz" not in (r.get("assumption") or "").replace(" ", "") or \
                    "20MHz" not in (r.get("assumption") or "").replace(" ", "") or \
                    not fr.startswith("DDDSU;S(10D,2G,2U)"):
                continue
            o = SE.nr_overhead(p["dmrs"] / (51 * 16), csirs_ports=p["csirs"] / (51 * 4),
                               csi_im_re=p["csi_im"] / (51 * 4), trs_re_per_prb=p["trs"] / 51, ssb_re=p["ssb"],
                               pdcch_symbols=p["pdcch"] / (612 * 16))
            assert o["total_re"] == pytest.approx(p["total_re"])
            assert 100 * o["overhead"] == pytest.approx(r["oh2_percent"], abs=1e-6)
            n += 1
    assert n >= 15


def test_overhead_defaults_are_huawei_du_row():
    o = SE.nr_overhead(14922 / 816)
    assert o["total_re"] == 129744 and 100 * o["overhead"] == pytest.approx(34.7484, abs=1e-3)
    # more layers need 24 DM-RS REs per PRB: more overhead
    assert SE.nr_overhead(24.0)["overhead"] > SE.nr_overhead(12.0)["overhead"]


def test_normalization():
    # 51 PRBs of 30 kHz in 20 MHz: 8.2 % guard band, 14 / 15 symbol-time factor
    assert SE._normalization(51, 30e3, 20e6) == pytest.approx(0.918 * 14 / 15)


# TR 37.910 V19.0.0 Tables 5.4.1.1.1-1 (b), 5.4.1.2.1-1 (b), 5.4.1.3.1-1 (b), 5.4.1.3.2-1 (b), 5.4.1.3.3-1 (b):
# channel model B, 20 MHz, number of companies, average and 5th percentile
TR_37910 = {"InH-A-12-32T": (4, 11.67, 0.41), "DenseUrban-A-32T": (4, 13.07, 0.45),
            "DenseUrban-A-64T": (2, 16.23, 0.52), "Rural-A-8T": (4, 6.47, 0.18),
            "Rural-B-32T": (4, 14.30, 0.44), "Rural-C-8T": (4, 7.66, 0.26)}


@pytest.mark.parametrize("case", sorted(SE.SE_CASES))
def test_reference_matches_tr37910(case):
    r = SE.reference_se(case)
    n, avg, p5 = TR_37910[case]
    assert r["avg"]["n"] == n and r["p5"]["n"] == n
    assert round(r["avg"]["mean"], 2) == pytest.approx(avg, abs=0.006)
    assert round(r["p5"]["mean"], 2) == pytest.approx(p5, abs=0.006)
    v = list(r["avg"]["companies"].values())
    assert r["avg"]["min"] == min(v) and r["avg"]["max"] == max(v)
    assert len(r["overhead"]["rows"]) == len(SE.SE_CASES[case]["oh_rows"])
    assert 25.0 < r["overhead"]["min"] <= r["overhead"]["max"] < 40.0
    assert r["frame"].startswith("DDDSU")


def test_case_layout():
    c = SE._layout("DenseUrban-A-32T")
    assert c["power_dbm"] == 44.0 and c["bandwidth"] == 20e6 and c["beams"] is None
    assert c["drop"]["speed_kmh"] == (3.0, 3.0, 30.0)
    from propagon.system.imt2020 import bs_array_imt2020
    arr, nb, q = bs_array_imt2020(c)
    assert nb == 1 and q == 32 and arr.coupling.shape == (128, 32)
    assert SE._layout("Rural-B-32T")["drop"]["speed_kmh"][2] == 120.0
    with pytest.raises(ValueError):
        SE._layout("UMa-A")


def test_evaluate_se_small():
    """A tiny Dense Urban run (2 users per TRxP, 12 slots): the bookkeeping
    of evaluate_se (not the calibration, which needs 10 users and hundreds of slots)."""
    r = SE.evaluate_se("Rural-A-8T", n_slots=8, warmup=4, ues_per_trxp=1, seed=1)
    assert r.n_ues == 57 and r.user_se.shape == (57,) and r.cell_se.shape == (1,)
    assert r.avg > 0 and np.isfinite(r.p5)
    # cell SE = sum of user SE / TRxPs
    assert r.avg == pytest.approx(r.user_se.sum() / 57)
    s = r.summary()
    assert s["companies"] == 4 and 25 < s["overhead_percent"] < 40
    assert "Rural-A-8T" in r.table()
