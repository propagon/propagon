"""Propagon System module 3: link abstraction, schedulers and the slot-level simulation."""
import gc
import math
import weakref

import numpy as np
import pytest

from propagon.system import Network, link_budget
from propagon.system.abstraction import (MIESMAbstraction, TableAbstraction, bicm_capacity, code_blocks, mcs_table,
                                         nr_tables, rbg_size, tbs)
from propagon.system.scheduler import OuterLoop, ProportionalFair, RoundRobin, make_scheduler
from propagon.system.simulation import SystemSimulation
from propagon.system.traffic import FTPModel3, XRTraffic


def test_tables_from_ts38214():
    t1, t2, t3 = mcs_table(1), mcs_table(2), mcs_table(3)
    assert (len(t1), len(t2), len(t3)) == (29, 28, 29)
    assert (t1[0].qm, t1[0].rate_x1024, t1[0].se) == (2, 120.0, 0.2344)
    assert (t2[-1].qm, t2[-1].rate_x1024, t2[-1].se) == (8, 948.0, 7.4063)
    tb = nr_tables()["tbs_table"]
    assert len(tb) == 93 and tb[0] == 24 and tb[-1] == 3824 and np.all(np.diff(tb) > 0)
    assert rbg_size(50) == 4 and rbg_size(273) == 16 and rbg_size(106, 2) == 16 and rbg_size(30) == 2


def test_tbs_procedure():
    # N_info <= 3824: MCS 0, 1 PRB: N_RE = 132, N_info = 30.9 -> N'_info = 24 -> TBS 24
    assert tbs(2, 120 / 1024, 1) == 24
    # R <= 1/4, 273 PRB: N_info = 8445.9, n = 8, N'_info = 8448, C = 3 -> TBS 8448
    assert tbs(2, 120 / 1024, 273) == 8448
    # 64QAM R = 948/1024, 273 PRB: N_info = 200168.7, n = 12, N'_info = 200704, C = 24 -> TBS 200808
    assert tbs(6, 948 / 1024, 273) == 200808
    table = set(nr_tables()["tbs_table"])
    for n_prb in (1, 2, 3, 5, 8):
        for m in mcs_table(1)[:12]:
            v = tbs(m.qm, m.rate, n_prb)
            if v <= 3824:
                assert v in table
    # TBS grows with PRBs and MCS
    assert tbs(4, 0.5, 20) > tbs(4, 0.5, 10) > tbs(2, 0.5, 10)
    c, k = code_blocks(200808, 948 / 1024)
    assert c == 24 and k == pytest.approx((200808 + 24 + 24 * 24) / 24)
    assert code_blocks(3000, 0.6) == (1, 3016)


def test_bicm_and_miesm():
    assert bicm_capacity(1.0, 2) == pytest.approx(0.4859, abs=2e-4)     # BPSK per axis at 0 dB
    assert [float(bicm_capacity(1e4, q)) for q in (2, 4, 6, 8)] == pytest.approx([1, 1, 1, 1], abs=1e-6)
    ab = MIESMAbstraction()
    for q in (2, 4, 6):
        assert ab.effective_sinr([10.0] * 5, q) == pytest.approx(10.0, rel=0.01)
        e = ab.effective_sinr([1.0, 100.0], q)
        assert 1.0 < e < 50.5                                           # below the arithmetic mean


def test_bler_thresholds_and_link_adaptation():
    ab = MIESMAbstraction()
    thr = ab.thresholds_db(10)
    assert thr[0] < -5 and 18 < thr[-1] < 22 and np.all(np.diff(np.maximum.accumulate(thr)) >= 0)
    for i in (0, 9, 16, 28):
        tb = ab.tbs(i, 10)
        assert float(ab.bler(10 ** (thr[i] / 10), i, tb, ab.n_re(10))) == pytest.approx(0.1, abs=0.01)
        assert thr[i] == pytest.approx(ab._bisect_threshold(i, 10, 0.1), abs=0.02)
    tab = TableAbstraction.from_abstraction(ab, n_prb=10)
    assert np.max(np.abs(tab.thresholds_db(10) - thr)) < 0.1
    s = np.full(8, 10 ** (12.0 / 10))
    m, tb, eff = ab.select_mcs(s, 10)
    assert thr[m] <= eff and (m == len(thr) - 1 or np.max(thr[m + 1:]) > 12.0 - 1e-9 or thr[m + 1] > eff)
    m2, tb2, _ = ab.select_mcs(s, 10, max_bits=500)
    assert m2 <= m and tb2 >= 500 and ab.select_mcs(s, 10, offset_db=-6)[0] < m


def test_schedulers_and_outer_loop():
    users = np.array([3, 7, 9])
    rate = np.array([[10.0, 1, 1, 1], [1, 10, 1, 1], [5, 5, 5, 5]])
    last = np.array([5, 2, 9])
    need = np.full(3, np.inf)
    free = np.ones(4, bool)
    rr = RoundRobin().allocate(users, rate, np.ones(3), last, need, free)
    assert np.all(rr == 1)                                       # longest wait gets the whole band
    pf = ProportionalFair().allocate(users, rate, np.array([1.0, 1.0, 0.5]), last, need, free)
    assert list(pf) == [0, 1, 2, 2]                              # rate / average per RBG (ties: first user)
    pf2 = ProportionalFair().allocate(users, rate, np.ones(3), last, np.array([5.0, 5.0, 5.0]), free)
    assert list(pf2) == [0, 1, 2, -1]                            # buffers covered: last RBG stays free
    rate0 = rate.copy()
    rate0[1] = 0.0                                               # user out of reach: never scheduled
    assert np.all(RoundRobin().allocate(users, rate0, np.ones(3), last, need, free) == 0)
    assert 1 not in ProportionalFair().allocate(users, rate0, np.array([1.0, 1e-9, 1.0]), last, need, free)
    assert make_scheduler("rr").name == "round robin" and make_scheduler("pf").name == "proportional fair"
    ol, x = OuterLoop(0.1, 0.5), 0.0
    rng = np.random.default_rng(1)
    for _ in range(4000):                                        # BLER grows with the offset
        x = ol.update(x, rng.random() >= 1 / (1 + math.exp(-2 * (x - 1.0))) * 0.5)
    assert 0.0 < x < 2.0


@pytest.fixture(scope="module")
def small_net():
    net = Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=46)
    ues = net.drop_ues(per_cell=2, seed=2)
    return link_budget(net, ues, seed=2)


def test_downlink_full_buffer(small_net):
    pf = SystemSimulation(small_net, n_slots=120, seed=1).run()
    rr = SystemSimulation(small_net, n_slots=120, seed=1, scheduler="rr").run()
    s = pf.summary()
    assert pf.config["n_prb"] == 50 and pf.config["rbg"] == 4 and pf.config["n_rbg"] == 13
    assert 5 < s["cell_throughput_mbps"] < 80 and 0.0 < s["initial_bler"] < 0.3
    assert pf.delivered_bits.sum() > 0.95 * rr.delivered_bits.sum()
    assert len(pf.tb["mcs"]) + pf.config["tb_in_flight"] == pf.first_tx.sum()   # unfinished HARQ at the end
    assert np.all(pf.tb["n_tx"] >= 1) and np.all(pf.tb["n_tx"] <= 4)
    # serving cells from the port-0 RSRP of the fading channels (default) or from the link budget
    g = SystemSimulation(small_net, n_slots=20, seed=1, scheduler="rr", record_cells=(0, 5)).run()
    sim_b = SystemSimulation(small_net, n_slots=1, seed=1, attach="budget")
    sim_b._setup()
    assert np.array_equal(sim_b.serving, small_net.serving)
    assert all(g.serving[u] in pf_links for u, pf_links in enumerate(sim_b.ch.links))
    assert set(g.grid) == {0, 5} and g.grid[0].shape == (20, 13)
    on = g.grid[0][g.grid[0] >= 0]
    assert on.size and np.all(g.serving[on] == 0)                # cell 0's RBGs go to cell 0's users
    assert s["cells_without_users"] == int(21 - np.unique(pf.serving).size)


def test_traffic_bits_are_conserved(small_net):
    r = SystemSimulation(small_net, n_slots=300, seed=2, traffic=FTPModel3(rate=4.0)).run()
    pk = r.packets
    done = np.isfinite(pk["done"])
    assert done.any() and np.all(pk["done"][done] >= pk["t"][done])
    assert r.delivered_bits.sum() >= pk["bits"][done].sum() - 1e-6
    assert r.delivered_bits.sum() <= pk["bits"].sum() + 1e-6
    x = SystemSimulation(small_net, n_slots=200, seed=3, traffic=XRTraffic("CG", rate_mbps=8)).run()
    d = x.packets["done"] - x.packets["t"]
    ok = np.isfinite(d)
    # packets still queued are dropped at their delay budget; ones already in HARQ may finish late
    assert ok.mean() > 0.5 and np.mean(d[ok] <= x.packets["pdb"][ok] + x.slot_s + 1e-9) > 0.9
    late = ~ok & ~x.packets["dropped"]
    assert np.all(x.packets["t"][late] > x.duration - 0.05)       # unfinished only near the end of the run


def test_uplink_power_control(small_net):
    r = SystemSimulation(small_net, n_slots=100, seed=1, direction="UL").run()
    s = r.summary()
    assert s["direction"] == "UL" and s["cell_throughput_mbps"] > 0.5
    sim = SystemSimulation(small_net, n_slots=1, direction="UL")
    sim._setup()
    p1, p10 = sim.p_ue_prb_dbm(1.0), sim.p_ue_prb_dbm(10.0)
    assert np.all(p10 <= p1 + 1e-9) and np.all(p10 <= 23.0 - 10.0 + 1e-9)


@pytest.mark.parametrize("direction", ["DL", "UL"])
def test_finished_simulation_frees_its_channels(small_net, direction):
    """Several drops in a row need the memory of one: nothing in a finished simulation refers back to it, so that
    its channels (gigabytes with large antenna arrays) are freed with it and not at some later garbage collection."""
    was_on = gc.isenabled()
    gc.disable()
    try:
        sim = SystemSimulation(small_net, n_slots=2, seed=1, direction=direction)
        sim.run()
        pack, channel = weakref.ref(sim.pack), weakref.ref(sim.ch)
        del sim
        assert pack() is None and channel() is None
    finally:
        if was_on:
            gc.enable()
