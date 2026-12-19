"""Propagon System 2.0 module 3, part 2: TDD, SBFD and dynamic TDD in one slot loop with CLI."""
import math

import numpy as np
import pytest

from propagon.antenna import AntennaArray
from propagon.system import NetworkChannel, link_budget
from propagon.system import duplex as DX
from propagon.system import duplex_sim as DS
from propagon.system.imt2020 import bs_array_imt2020
from propagon.system.traffic import Packets


# --------------------------------------------------------------------------- #
# bundled company results (TR 38.858 Annex B.2)
# --------------------------------------------------------------------------- #

def test_sbfd_reference_results():
    rows = DX.reference_sbfd("UMa-FR1")
    assert len(rows) == 390
    assert len({r["company"] for r in rows}) == 20
    assert len(DX.reference_sbfd("InH-FR1")) == 295
    # one workbook column checked by hand: CATT, Alt 2, packet option 2, low load
    catt = [r for r in DX.reference_sbfd("UMa-FR1", alt=2, load="low", packet=2)
            if r["company"] == "CATT" and r["tdd"]["dl_upt"]["mean"] == pytest.approx(240.5)]
    assert len(catt) == 1
    r = catt[0]
    assert r["gain"]["dl_upt"]["mean"] == pytest.approx(-0.2426, abs=1e-4)
    assert r["gain"]["ul_upt"]["mean"] == pytest.approx(0.3492, abs=1e-4)
    assert r["sbfd"]["dl_upt"]["mean"] == pytest.approx(182.17, rel=1e-3)      # the workbook's SBFD value
    assert r["ru"]["tdd_dl"] == pytest.approx(0.074)
    assert r["ratios"]["sbfd_ul"] == pytest.approx(0.3612)
    assert r["assumptions"]["scheme"] == "SU-MIMO"
    rg = DX.sbfd_range("UMa-FR1", "ul_upt", "mean", "gain", alt=2, load="low", packet=2)
    assert rg["n"] == 36 and rg["min"] < 0 < rg["median"] < rg["max"]
    assert DX.sbfd_range("UMa-FR1", alt=3, load="low", packet=6)["n"] == 0
    with pytest.raises(ValueError):
        DX.reference_sbfd("RMa")


# --------------------------------------------------------------------------- #
# frame structures and RF models
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("alt, ul, dl, legacy", [(1, 32.09, 62.86, (20.0, 77.14)),
                                                 (2, 36.12, 60.95, (20.0, 77.14)),
                                                 (3, 39.63, 57.44, (40.0, 57.14)),
                                                 (4, 20.15, 76.19, (20.0, 77.14))])
def test_resource_ratios_table_a7_1(alt, ul, dl, legacy):
    # TR 38.858 Table A.7-1 (FR1): the upper ends of the SBFD ranges (no SBFD guard symbols)
    r = DS.FrameConfig.sbfd(alt).ratios(273)
    assert 100 * r["ul"] == pytest.approx(ul, abs=0.005)
    assert 100 * r["dl"] == pytest.approx(dl, abs=0.005)
    lg = DS.FrameConfig.legacy(alt).ratios(273)
    assert (100 * lg["ul"], 100 * lg["dl"]) == pytest.approx(legacy, abs=0.005)


def test_frame_config_checks():
    with pytest.raises(ValueError):
        DS.FrameConfig("DDXSU")                       # X slots need subbands
    with pytest.raises(ValueError):
        DS.FrameConfig("DDQSU")
    with pytest.raises(ValueError):
        DS.FrameConfig.sbfd(5)
    f = DS.FrameConfig.dynamic("DFFFU")
    assert [f.kind(n) for n in range(6)] == list("DFFFUD")


def test_rbg_layout_follows_subbands():
    sizes, region = DS._rbg_layout(273, 16, (104, 55, 5))
    assert sizes.sum() == 273 and len(sizes) == 20
    assert "".join(region) == "D" * 7 + "G" + "U" * 4 + "G" + "D" * 7
    assert [int(sizes[region == g].sum()) for g in "DGU"] == [208, 10, 55]
    sizes, region = DS._rbg_layout(273, 16, None)
    assert sizes.sum() == 273 and len(sizes) == 18 and set(region) == {"D"}
    with pytest.raises(ValueError):
        DS._rbg_layout(100, 16, (60, 30, 5))


def test_in_band_emission():
    # TS 38.101-1 Table 6.4.2.3-1 general limit, QPSK (EVM 17.5 %), 10 of 273 RBs, 10 dBm per RB:
    # next to the allocation 20 log10(0.175) - 3 = -18.14 dB; far away the -30 dB floor
    v = DS.ibe_db(10.0, np.array([1.0, 2.0, 50.0]), 10, 273, qm=2)
    assert v[0] == pytest.approx(10 + 20 * math.log10(0.175) - 3, abs=1e-9)
    assert v[1] == pytest.approx(v[0] - 0.5, abs=1e-9)
    assert v[2] == pytest.approx(-20.0, abs=1e-9)
    assert np.all(np.diff(DS.ibe_db(10.0, np.arange(1, 80), 10, 273)) <= 1e-12)
    # 256QAM has the tighter EVM, so less emission next to the allocation
    assert DS.ibe_db(10.0, 1.0, 10, qm=8) < DS.ibe_db(10.0, 1.0, 10, qm=2)
    assert DS.EVM_UE == {1: 0.30, 2: 0.175, 4: 0.125, 6: 0.08, 8: 0.035}


def test_cli_config():
    cfg = DS.CLIConfig()
    # alpha_co-site (A-4): 100 + 10 dB isolation and 1 / (1/ACLR + 1/ACS) with 45 and 50 dB
    assert cfg.co_site_db() == pytest.approx(110 + 10 * math.log10(1 / (10 ** -4.5 + 10 ** -5)), abs=0.01)
    off = DS.CLIConfig.none()
    assert not (off.gnb_gnb or off.ue_ue or off.self_interference or off.co_site)


def test_ftp3_traffic_and_upt_metrics():
    pk = DS.ftp3_traffic(50, 2.0, rate_dl=2.0, rate_ul=1.0, seed=1)
    assert pk.direction == "mixed"
    dl, ul = pk.only("DL"), pk.only("UL")
    assert len(dl) > len(ul) > 0
    assert set(np.unique(dl.bits)) == {0.5e6 * 8} and set(np.unique(ul.bits)) == {0.125e6 * 8}
    # Annex A.4.1: done packets size / delay, unfinished served bits / (end - arrival), dropped 0
    p = dict(ue=np.array([0, 0, 1, 1]), t=np.array([0.0, 1.0, 0.0, 0.5]), bits=np.full(4, 8e6),
             done=np.array([0.1, np.inf, 0.2, np.inf]), dropped=np.array([False, False, False, True]),
             acked_bits=np.array([8e6, 2e6, 8e6, 1e6]))
    m = DS.upt_metrics(p, t_end=2.0)
    np.testing.assert_allclose(m["upt"], [80e6, 2e6, 40e6, 0.0])
    np.testing.assert_allclose(m["average"], [41e6, 20e6])


# --------------------------------------------------------------------------- #
# the simulation
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def small():
    net = DX.network_38858("UMa-FR1")
    ues = DX.drop_38858(net, "UMa-FR1", seed=1, per_cell=2)
    lb = link_budget(net, ues, association="coupling", seed=1)
    arr = bs_array_imt2020(dict(DX.CAL_CASES["UMa-FR1"], name="UMa-FR1"))[0]
    ue = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5, fc=4e9)
    ch = NetworkChannel(lb, n_sites=3, ue_antenna=ue, bs_antenna=arr, n_prb=273, seed=1)
    pk = DS.ftp3_traffic(len(ues), 0.1, rate_dl=6.0, rate_ul=6.0, seed=2)
    return lb, ch, ue, pk


def _sim(small, frame, **kw):
    lb, ch, ue, pk = small
    kw.setdefault("n_slots", 160)
    return DS.DuplexSimulation(lb, frame=frame, traffic=pk, channel=ch, ue_antenna=ue, seed=3, **kw)


def test_timing_tdd_and_sbfd(small):
    tdd = _sim(small, DS.FrameConfig.tdd())
    tdd._setup()
    sb = _sim(small, DS.FrameConfig.sbfd(2))
    sb._setup()
    # downlink HARQ: ACK in the first UL-capable slot >= n + k1, retransmission >= ACK + k3
    assert tdd._retx_slot("DL", 0, 0) == 5 and sb._retx_slot("DL", 0, 0) == 2
    # uplink: grant in the next DL-capable slot, PUSCH k2 later in an UL-capable slot
    assert tdd._retx_slot("UL", 0, 4) == 9 and sb._retx_slot("UL", 0, 1) == 3
    # a packet that arrives in slot 0: SR, grant, PUSCH
    one = Packets(np.array([0]), np.array([0.0]), np.array([1e6]), np.array([np.inf]), np.array([0]),
                  ["FTP3 UL"], "UL")
    assert tdd._ul_release(one)[0] == pytest.approx(9 * 0.5e-3)
    assert sb._ul_release(one)[0] == pytest.approx(3 * 0.5e-3)
    # the 1 dB self-interference desense of Table E.2.3-1 sets alpha_SI
    n_prb_mw = sb.kT_prb * 10 ** (sb.nf_bs / 10)
    np.testing.assert_allclose(sb.p_cell / sb.alpha_si / n_prb_mw, 10 ** 0.1 - 1, rtol=1e-9)
    assert tdd.Rdl == 4 and tdd.Rul == 2 and tdd.tx == 2


def test_tdd_run_has_no_cross_link_interference(small):
    r = _sim(small, DS.FrameConfig.tdd()).run()
    for k in ("si_dbm", "co_site_dbm", "inter_site_dbm", "ue_ue_dbm"):
        assert r.cli[k] is None
    assert "".join(r.kinds[:5, 0]) == "DDDSU"
    s = r.summary()
    for d in ("DL", "UL"):
        assert s[d]["packets"] > 0
        assert 0 < s[d]["ru_type2"] <= 1 and s[d]["ru_type1"] <= s[d]["ru_type2"]
        assert s[d]["average_upt_mbps"]["mean"] > 0
    ranks = np.asarray(r.dl.tb["rank"])
    assert ranks.max() > 1 and ranks.min() >= 1 and ranks.max() <= 4
    assert np.asarray(r.ul.tb["rank"]).max() <= 2


def test_sbfd_run_cli_levels(small):
    r = _sim(small, DS.FrameConfig.sbfd(2)).run()
    assert set(r.kinds[:, 0]) == {"X", "U"}
    cli = r.cli
    # self-interference is 5.9 dB below the noise at full DL use (1 dB desense); inter-site and
    # co-site CLI leak through ACLR / ACS, UE-UE CLI through in-band emission
    noise = 10 * math.log10(1.380649e-23 * 290 * 12 * 30e3 * 1e3) + 5.0
    assert cli["si_dbm"] < noise - 5.8
    assert cli["inter_site_dbm"] is not None and cli["co_site_dbm"] < cli["inter_site_dbm"]
    assert cli["ue_ue_dbm"] is not None
    assert cli["alpha_co_site_db"] == pytest.approx(153.81, abs=0.01)
    # no CLI at all with CLIConfig.none(): the UL interference can only fall
    q = _sim(small, DS.FrameConfig.sbfd(2), cli=DS.CLIConfig.none()).run()
    assert q.cli["si_dbm"] is None and q.cli["ue_ue_dbm"] is None


def test_rank_one_and_dynamic_tdd(small):
    r = _sim(small, DS.FrameConfig.tdd(), dl_max_rank=1, ul_max_rank=1).run()
    assert set(np.asarray(r.dl.tb["rank"]).tolist()) == {1}
    d = _sim(small, DS.FrameConfig.dynamic("DFFFU")).run()
    k = d.kinds
    assert set(k[1::5].ravel()) <= {"D", "U"} and set(k[0::5].ravel()) == {"D"}
    # cells pick their flexible slots from their own queues: some co-channel gNB-gNB CLI
    assert d.cli["inter_site_dbm"] is not None or d.cli["co_site_dbm"] is not None


def test_dynamic_tdd_coordination(small):
    d = _sim(small, DS.FrameConfig.dynamic("DFFFU"), flex_group="network").run()
    # one direction for the whole network in every flexible slot: no co-channel gNB-gNB CLI
    assert all(len(set(row)) == 1 for row in d.kinds)
    assert d.cli["inter_site_dbm"] is None and d.cli["co_site_dbm"] is None
    s = _sim(small, DS.FrameConfig.dynamic("DFFFU"), flex_group="site").run()
    site = small[0].network.site_of_cell
    for row in s.kinds:
        for g in np.unique(site):
            assert len(set(row[site == g])) == 1
    with pytest.raises(ValueError):
        _sim(small, DS.FrameConfig.dynamic("DFFFU"), flex_group="cluster").run()


def test_uplink_interference_per_slot_kind():
    # one running average per kind of uplink slot (U, X, F); an unmeasured kind borrows another
    est = np.zeros((3, 2, 4))
    seen = np.zeros((3, 2, 4), bool)
    est[0, 0], seen[0, 0] = 1.0, True                       # cell 0: U slots measured on every RBG
    est[1, 0, :2], seen[1, 0, :2] = 5.0, True               # cell 0: X slots, UL subband only
    est[2, 1, 3], seen[2, 1, 3] = 7.0, True                 # cell 1: one RBG of an F slot
    v = DS.DuplexSimulation._interference_now(est, seen, np.array([1, 0]))
    assert np.allclose(v[0], [5, 5, 1, 1])                  # X where measured, U elsewhere
    assert np.allclose(v[1], [0, 0, 0, 7])                  # nothing else measured in cell 1
    v = DS.DuplexSimulation._interference_now(est, seen, np.array([0, 2]))
    assert np.allclose(v[0], 1) and np.allclose(v[1], [0, 0, 0, 7])
